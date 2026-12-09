"""CLI operasional pipeline batch ML Ogi Resto (train, evaluate, publish atomik)."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import os
import sys
from typing import Any

from .data import SupabaseRestClient, load_default_env_files, jakarta_today, load_supabase_dataset, parse_iso_date
from .evaluation import evaluate_temporal_models
from .recommender import (
    ImplicitALSRecommender,
    ItemBasedCFRecommender,
    compute_segment_menu_affinity,
)
from .rfm_segmentation import train_rfm_kmeans
from .synthetic import generate_synthetic_dataset


def run_offline_pipeline(
    dataset: dict[str, Any],
    analysis_days: int = 90,
    top_k: int = 6,
    eval_k: int = 5,
    model_choice: str = "item_cf",
) -> dict[str, Any]:
    ref_date = parse_iso_date(dataset.get("reference_date")) or jakarta_today()
    menus = dataset["menus"]
    customers = dataset["customers"]
    orders = dataset["orders"]

    rfm = train_rfm_kmeans(
        customers=customers,
        orders=orders,
        analysis_end_date=ref_date,
        analysis_days=analysis_days,
    )
    eval_report = evaluate_temporal_models(orders=orders, menus=menus, k=eval_k)

    recommender = (
        ImplicitALSRecommender().fit(orders, menus)
        if model_choice == "implicit_als"
        else ItemBasedCFRecommender().fit(orders, menus)
    )

    recommendations_by_customer: dict[str, list[dict[str, Any]]] = {}
    for c in customers:
        cid = str(c["id"])
        recommendations_by_customer[cid] = recommender.recommend(cid, top_k=top_k)

    global_popular = recommender.baseline.recommend(None, top_k=top_k)
    affinity = compute_segment_menu_affinity(
        orders=orders,
        menus=menus,
        customer_segments=rfm["customer_segments"],
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return {
        "is_synthetic": bool(dataset.get("is_synthetic", False)),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rfm_version": f"rfm_kmeans_{stamp}",
        "rec_version": f"{model_choice}_{stamp}",
        "rfm": rfm,
        "evaluation": eval_report,
        "global_popular": global_popular,
        "recommendations_by_customer": recommendations_by_customer,
        "segment_menu_affinity": affinity,
    }


def publish_to_supabase(
    client: SupabaseRestClient,
    result: dict[str, Any],
    rec_model_type: str = "item_cf",
) -> dict[str, str]:
    """Menerbitkan hasil RFM dan rekomendasi secara atomik via RPC publish_ml_model_run."""
    if result.get("is_synthetic"):
        raise ValueError("Synthetic results must not be published")
    rfm = result["rfm"]
    rfm_run = client.post(
        "ml_model_runs",
        {
            "model_type": "rfm_kmeans",
            "model_version": result["rfm_version"],
            "status": "running",
            "is_active": False,
            "is_synthetic": result["is_synthetic"],
            "analysis_start_date": rfm["analysis_start_date"],
            "analysis_end_date": rfm["analysis_end_date"],
            "metrics": rfm["metrics"],
            "config": {"selected_k": rfm["selected_k"]},
        },
    )[0]
    rfm_run_id = rfm_run["run_id"]
    try:
        if rfm["summaries"]:
            client.post(
                "ml_segment_summaries",
                [{**s, "run_id": rfm_run_id} for s in rfm["summaries"]],
                prefer="return=minimal",
            )
        if rfm["customer_segments"]:
            client.post(
                "ml_customer_segments",
                [{**row, "run_id": rfm_run_id} for row in rfm["customer_segments"]],
                prefer="return=minimal",
            )
        client.rpc("publish_ml_model_run", {"p_run_id": rfm_run_id})
    except Exception as exc:
        client.patch(
            "ml_model_runs",
            {"run_id": f"eq.{rfm_run_id}"},
            {"status": "failed", "error_message": str(exc)[:500]},
        )
        raise

    eval_data = result["evaluation"]
    rec_run = client.post(
        "ml_model_runs",
        {
            "model_type": rec_model_type,
            "model_version": result["rec_version"],
            "status": "running",
            "is_active": False,
            "is_synthetic": result["is_synthetic"],
            "cutoff_date": eval_data.get("cutoff_date"),
            "metrics": eval_data,
            "config": {"model_type": rec_model_type},
        },
    )[0]
    rec_run_id = rec_run["run_id"]
    try:
        rec_rows: list[dict[str, Any]] = [
            {**item, "run_id": rec_run_id, "customer_id": None}
            for item in result["global_popular"]
        ]
        for cid, items in result["recommendations_by_customer"].items():
            for item in items:
                rec_rows.append({**item, "run_id": rec_run_id, "customer_id": cid})
        if rec_rows:
            client.post("ml_menu_recommendations", rec_rows, prefer="return=minimal")
        if result["segment_menu_affinity"]:
            client.post(
                "ml_segment_menu_affinity",
                [{**row, "run_id": rec_run_id} for row in result["segment_menu_affinity"]],
                prefer="return=minimal",
            )
        client.rpc("publish_ml_model_run", {"p_run_id": rec_run_id})
    except Exception as exc:
        client.patch(
            "ml_model_runs",
            {"run_id": f"eq.{rec_run_id}"},
            {"status": "failed", "error_message": str(exc)[:500]},
        )
        raise

    return {"rfm_run_id": rfm_run_id, "rec_run_id": rec_run_id}


def main(argv: list[str] | None = None) -> int:
    load_default_env_files()
    parser = argparse.ArgumentParser(description="Ogi Resto ML Batch Pipeline")
    parser.add_argument("command", choices=["evaluate", "train"], help="Aksi pipeline")
    parser.add_argument("--source", choices=["synthetic", "supabase"], default="synthetic")
    parser.add_argument("--model", choices=["item_cf", "implicit_als"], default="item_cf")
    parser.add_argument("--days", type=int, default=int(os.environ.get("ML_ANALYSIS_DAYS", "90")))
    parser.add_argument("--k", type=int, default=5, help="K evaluasi offline")
    parser.add_argument("--top-k", type=int, default=int(os.environ.get("ML_TOP_K", "6")))
    parser.add_argument("--publish", action="store_true", help="Terbitkan hasil ke Supabase (khusus --source supabase)")
    args = parser.parse_args(argv)

    if args.days < 1 or args.top_k < 1 or args.k < 1:
        parser.error("--days, --top-k, dan --k harus positif")
    if args.publish and (args.command != "train" or args.source != "supabase"):
        parser.error("--publish hanya untuk train --source supabase")

    client: SupabaseRestClient | None = None
    if args.source == "supabase":
        client = SupabaseRestClient.from_env()
        dataset = load_supabase_dataset(client)
    else:
        dataset = generate_synthetic_dataset()

    result = run_offline_pipeline(
        dataset,
        analysis_days=args.days,
        top_k=args.top_k,
        model_choice=args.model,
        eval_k=args.k,
    )

    summary = {
        "command": args.command,
        "source": args.source,
        "dataset": {"snapshot_at": dataset.get("snapshot_at"), "row_counts": dataset.get("row_counts")},
        "is_synthetic": result["is_synthetic"],
        "rfm_status": result["rfm"]["status"],
        "rfm_selected_k": result["rfm"]["selected_k"],
        "rfm_silhouette": result["rfm"]["metrics"].get("silhouette_score"),
        "rfm_summaries": result["rfm"]["summaries"],
        "evaluation": result["evaluation"],
    }

    if args.command == "train" and args.publish:
        if client is None:
            print("ERROR: --publish hanya dapat dijalankan dengan --source supabase.", file=sys.stderr)
            return 2
        published = publish_to_supabase(client, result, rec_model_type=args.model)
        summary["published"] = published

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
