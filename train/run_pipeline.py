"""Local operator workflow: evaluate, train a result snapshot, then publish that exact snapshot.

Uses JSON only (no pickle), never stores service keys or raw order datasets.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
from uuid import uuid4

import requests

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from ogi_ml.data import SupabaseRestClient, load_default_env_files, load_supabase_dataset
from ogi_ml.pipeline import publish_to_supabase, run_offline_pipeline
from ogi_ml.synthetic import generate_synthetic_dataset

SCHEMA_VERSION = 1
ARTIFACT_NAME = "artifact.json"


def project_origin(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("URL project Supabase tidak valid.")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def write_json(path: Path, data: dict) -> None:
    """Atomic replace: incomplete writes never become readable artifacts."""
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


@contextmanager
def operation_lock(path: Path):
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()}\n")
    except FileExistsError as exc:
        raise ValueError(f"Operasi lain atau lock lama ditemukan: {path}. Pastikan proses sebelumnya berhenti sebelum menghapus lock tersebut.") from exc
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def summarize(dataset: dict, result: dict, config: dict, source: str) -> dict:
    return {
        "source": source,
        "is_synthetic": result["is_synthetic"],
        "generated_at": result["generated_at"],
        "snapshot_at": dataset.get("snapshot_at"),
        "row_counts": {key: len(dataset.get(key, [])) for key in ("customers", "orders", "menus")},
        "config": config,
        "rfm_status": result["rfm"]["status"],
        "rfm_selected_k": result["rfm"]["selected_k"],
        "rfm_metrics": result["rfm"]["metrics"],
        "rfm_summaries": result["rfm"]["summaries"],
        "evaluation": result["evaluation"],
        "recommendation_customers": len(result["recommendations_by_customer"]),
    }


def save_artifact(output_dir: Path, dataset: dict, result: dict, config: dict,
                  source: str, target_project: str | None) -> Path:
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    run_dir = output_dir.resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    report = summarize(dataset, result, config, source)
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "target_project": target_project,
        "report": report,
        "result": result,
    }
    artifact = run_dir / ARTIFACT_NAME
    write_json(artifact, envelope)
    write_json(run_dir / "report.json", report)
    write_json(run_dir / "manifest.json", {
        "schema_version": SCHEMA_VERSION,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    })
    return artifact


def load_artifact(path: Path) -> dict:
    if path.name != ARTIFACT_NAME:
        raise ValueError("Pilih artifact.json dari folder hasil training, bukan report.json.")
    raw = path.read_bytes()
    manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("artifact_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Checksum artifact tidak cocok. Gunakan hasil training asli yang belum diubah.")
    envelope = json.loads(raw)
    if envelope.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Versi artifact tidak didukung.")
    result = envelope.get("result", {})
    required = {"is_synthetic", "generated_at", "rfm_version", "rec_version", "rfm", "evaluation",
                "global_popular", "recommendations_by_customer", "segment_menu_affinity"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise ValueError("Artifact hasil training tidak lengkap.")
    config = envelope.get("report", {}).get("config", {})
    if config.get("model") not in {"item_cf", "implicit_als"}:
        raise ValueError("Model pada artifact tidak dikenal.")
    return envelope


def publish_artifact(path: Path, client: SupabaseRestClient) -> dict:
    envelope = load_artifact(path)
    if envelope.get("source") != "supabase" or envelope["result"].get("is_synthetic") is not False:
        raise ValueError("Hasil sintetis tidak boleh dipublikasikan.")
    if envelope.get("target_project") != project_origin(client.rest_base):
        raise ValueError("Project Supabase berbeda dari project saat training. Periksa .env; artifact ini tidak diterbitkan.")
    receipt_path = path.with_name("published.json")
    if receipt_path.exists():
        raise ValueError("Artifact ini sudah dipublikasikan. Lihat published.json; gunakan run baru untuk pembaruan berikutnya.")
    # Lock is local to this artifact. Database running-run constraints still protect publication.
    with operation_lock(path.with_name("publish.lock")):
        if receipt_path.exists():
            raise ValueError("Artifact sudah dipublikasikan oleh proses lain.")
        published = publish_to_supabase(client, envelope["result"],
            rec_model_type=envelope["report"]["config"]["model"])
        receipt = {
            "published_at": datetime.now(timezone.utc).isoformat(),
            "target_project": envelope["target_project"],
            "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **published,
        }
        write_json(receipt_path, receipt)
        return receipt


def main(argv: list[str] | None = None) -> int:
    load_default_env_files()
    parser = argparse.ArgumentParser(description="Ogi Resto: training di PC dan publikasi snapshot ke Supabase")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate", "train"):
        command = sub.add_parser(name)
        command.add_argument("--source", choices=["supabase", "synthetic"], default="supabase")
        command.add_argument("--model", choices=["item_cf", "implicit_als"], default="item_cf")
        command.add_argument("--days", type=int, default=int(os.environ.get("ML_ANALYSIS_DAYS", "90")))
        command.add_argument("--k", type=int, default=5)
        command.add_argument("--top-k", type=int, default=int(os.environ.get("ML_TOP_K", "6")))
        command.add_argument("--output-dir", type=Path, default=ML_ROOT / "train" / "artifacts")
        if name == "train":
            command.add_argument("--skip-tests", action="store_true", help="Lewati unit test; default menjalankan test sebelum training")
    publish = sub.add_parser("publish")
    publish.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "publish":
            path = args.artifact.resolve()
            # Reject synthetic/corrupt artifacts before configuring any external client.
            envelope = load_artifact(path)
            if envelope.get("source") != "supabase" or envelope["result"].get("is_synthetic") is not False:
                raise ValueError("Hasil sintetis tidak boleh dipublikasikan.")
            receipt = publish_artifact(path, SupabaseRestClient.from_env())
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
            print("Publikasi selesai. Muat ulang aplikasi/Analitik ML; backend VPS membaca hasil dari Supabase tanpa restart.")
            return 0
        if min(args.days, args.k, args.top_k) < 1:
            raise ValueError("--days, --k, dan --top-k harus positif.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with operation_lock(args.output_dir / "training.lock"):
            if args.command == "train" and not args.skip_tests:
                print("[1/4] Menjalankan seluruh unit test ML...", flush=True)
                subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ML_ROOT, check=True)
            print("[2/4] Memuat dataset " + args.source + "...", flush=True)
            target_project = None
            if args.source == "supabase":
                client = SupabaseRestClient.from_env()
                target_project = project_origin(client.rest_base)
                dataset = load_supabase_dataset(client)
            else:
                dataset = generate_synthetic_dataset()
            print("[3/4] Evaluasi temporal, segmentasi RFM, dan training rekomendasi...", flush=True)
            config = {"model": args.model, "days": args.days, "k": args.k, "top_k": args.top_k}
            result = run_offline_pipeline(dataset, analysis_days=args.days, top_k=args.top_k,
                                          eval_k=args.k, model_choice=args.model)
            artifact = save_artifact(args.output_dir, dataset, result, config, args.source, target_project)
            print("[4/4] Hasil lokal tersimpan: " + str(artifact), flush=True)
            print(json.dumps(summarize(dataset, result, config, args.source), indent=2, ensure_ascii=False))
            print("Tidak ada hasil produksi yang diubah. Tinjau report.json; gunakan perintah publish dengan artifact.json yang dipilih.")
            return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError, subprocess.CalledProcessError, requests.RequestException) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
