"""Ekstraksi & pembersihan dataset transaksi Ogi Resto (zona waktu Asia/Jakarta, tanpa PII)."""

from __future__ import annotations

from datetime import date, datetime, timezone, timedelta
import os
from pathlib import Path
from typing import Any
import requests

JAKARTA_TZ = timezone(timedelta(hours=7))
NON_FOOD_CATEGORIES = {"alat makan", "perlengkapan"}


def load_env_file(env_path: Path) -> None:
    """Memuat variabel dari file .env ke os.environ tanpa menimpa env yang sudah diset."""
    if not env_path.is_file():
        return
    raw = env_path.read_text(encoding="utf-8-sig")
    for line in raw.splitlines():
        trimmed = line.strip()
        if not trimmed or trimmed.startswith("#") or "=" not in trimmed:
            continue
        key, value = trimmed.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        os.environ[key] = value


def load_default_env_files() -> None:
    ml_dir = Path(__file__).resolve().parent.parent
    load_env_file(ml_dir / ".env")
    load_env_file(ml_dir.parent / "backend" / ".env")


def jakarta_today() -> date:
    return datetime.now(JAKARTA_TZ).date()


def parse_iso_date(value: Any) -> date | None:
    if not value:
        return None
    raw = str(value).strip()[:10]
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def is_food_menu(menu: dict[str, Any]) -> bool:
    if menu.get("is_active") is False:
        return False
    cat = str(menu.get("category") or "").strip().lower()
    return cat not in NON_FOOD_CATEGORIES


class SupabaseRestClient:
    """Klien REST ringan ke Supabase service_role untuk batch job ML."""

    def __init__(self, url: str, key: str, timeout: int = 30) -> None:
        clean = url.strip().rstrip("/")
        if clean.lower().endswith("/rest/v1"):
            clean = clean[:-8].rstrip("/")
        self.rest_base = f"{clean}/rest/v1"
        self.headers = {
            "apikey": key.strip(),
            "Authorization": f"Bearer {key.strip()}",
            "Content-Type": "application/json",
        }
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "SupabaseRestClient":
        load_default_env_files()
        url = os.environ.get("SUPABASE_URL", "").strip()
        key = os.environ.get("SUPABASE_KEY", "").strip()
        if not url or not key or "your_supabase" in url or "your-project" in url:
            raise RuntimeError("SUPABASE_URL dan SUPABASE_KEY (service_role) wajib diisi untuk mode supabase.")
        return cls(url, key)

    def get(self, table: str, params: dict[str, str] | None = None) -> list[dict[str, Any]]:
        query = dict(params or {})
        if not query.get("order"):
            raise ValueError("Pagination requires a stable order")
        query.pop("limit", None)
        rows = []
        offset = 0
        while True:
            res = requests.get(
                f"{self.rest_base}/{table}", headers=self.headers,
                params={**query, "limit": "500", "offset": str(offset)}, timeout=self.timeout,
            )
            res.raise_for_status()
            page = res.json()
            if not isinstance(page, list):
                raise ValueError("Invalid dataset page")
            if not page:
                return rows
            rows.extend(page)
            offset += len(page)

    def post(
        self,
        table: str,
        payload: Any,
        prefer: str = "return=representation",
    ) -> Any:
        headers = {**self.headers, "Prefer": prefer}
        res = requests.post(
            f"{self.rest_base}/{table}",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        res.raise_for_status()
        return res.json() if res.text.strip() else None

    def patch(
        self,
        table: str,
        params: dict[str, str],
        payload: dict[str, Any],
    ) -> Any:
        headers = {**self.headers, "Prefer": "return=representation"}
        res = requests.patch(
            f"{self.rest_base}/{table}",
            headers=headers,
            params=params,
            json=payload,
            timeout=self.timeout,
        )
        res.raise_for_status()
        return res.json() if res.text.strip() else None

    def rpc(self, fn_name: str, payload: dict[str, Any]) -> Any:
        res = requests.post(
            f"{self.rest_base}/rpc/{fn_name}",
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        res.raise_for_status()
        return res.json() if res.text.strip() else None


def load_supabase_dataset(client: SupabaseRestClient) -> dict[str, Any]:
    """Memuat data operasional tanpa PII (hanya customer_id, menu_id, items, total, tanggal)."""
    snapshot = datetime.now(timezone.utc).isoformat()
    menus = client.get("menus", {"select": "id,name,price,category,is_active", "order": "id.asc", "created_at": f"lte.{snapshot}"})
    customers = client.get("customers", {"select": "id,profile_completed", "order": "id.asc", "created_at": f"lte.{snapshot}"})
    # Hanya ambil tabel orders (Cash yang sudah lunas + Kasbon sah); waiting_payments tidak dihitung!
    orders = client.get(
        "orders",
        {
            "select": "order_number,customer_id,items,total_price,order_date,payment_method,created_at",
            "customer_id": "not.is.null",
            "order": "created_at.asc,order_number.asc",
            "created_at": f"lte.{snapshot}",
        },
    )
    numbers = [o["order_number"] for o in orders]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Duplicate orders in dataset; publication aborted")
    return {
        "snapshot_at": snapshot,
        "row_counts": {"orders": len(orders), "customers": len(customers), "menus": len(menus)},
        "is_synthetic": False,
        "reference_date": jakarta_today().isoformat(),
        "menus": menus,
        "customers": customers,
        "orders": orders,
    }
