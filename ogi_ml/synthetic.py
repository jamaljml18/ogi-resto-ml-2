"""Generator dataset sintetis terisolasi untuk pengujian & reproduksi eksperimen portofolio.

PENTING: Data ini 100% sintetis (is_synthetic=True), terpisah dari data produksi,
tidak mengandung PII nyata, dan metriknya TIDAK boleh diklaim sebagai performa
pelanggan produksi.
"""

from __future__ import annotations

from datetime import date, timedelta
import random
from typing import Any


SYNTHETIC_MENUS: list[dict[str, Any]] = [
    {"id": "m-1", "name": "Nasi 1 Porsi", "price": 5000, "category": "Karbohidrat", "is_active": True},
    {"id": "m-2", "name": "Nasi 1/2 Porsi", "price": 3000, "category": "Karbohidrat", "is_active": True},
    {"id": "m-14", "name": "Mie goreng", "price": 3000, "category": "Karbohidrat", "is_active": True},
    {"id": "m-5", "name": "Lodeh nangka", "price": 3000, "category": "Sayur", "is_active": True},
    {"id": "m-6", "name": "Capcay", "price": 3000, "category": "Sayur", "is_active": True},
    {"id": "m-12", "name": "Bening bayam", "price": 3000, "category": "Sayur", "is_active": True},
    {"id": "m-13", "name": "Sayur sop", "price": 3000, "category": "Sayur", "is_active": True},
    {"id": "m-15", "name": "Orek tempe", "price": 3000, "category": "Lauk", "is_active": True},
    {"id": "m-18", "name": "Telur balado", "price": 4000, "category": "Lauk", "is_active": True},
    {"id": "m-21", "name": "Ayam balado", "price": 8000, "category": "Lauk", "is_active": True},
    {"id": "m-24", "name": "Lele goreng", "price": 6000, "category": "Lauk", "is_active": True},
    {"id": "m-33", "name": "Tahu bacem", "price": 2000, "category": "Lauk", "is_active": True},
    {"id": "m-34", "name": "Tempe bacem", "price": 2000, "category": "Lauk", "is_active": True},
    {"id": "m-35", "name": "Ayam kecap", "price": 8000, "category": "Lauk", "is_active": True},
    {"id": "m-46", "name": "Opor Ayam", "price": 8000, "category": "Lauk", "is_active": True},
    {"id": "m-47", "name": "Ayam Goreng", "price": 8000, "category": "Lauk", "is_active": True},
    {"id": "m-48", "name": "Pepes Ikan Baru", "price": 7000, "category": "Lauk", "is_active": True},
    {"id": "m-45", "name": "Sendok", "price": 0, "category": "Alat Makan", "is_active": True},
    {"id": "m-99", "name": "Menu Nonaktif", "price": 9000, "category": "Lauk", "is_active": False},
]

# Pola selera makanan sintetis (untuk menguji bahwa CF & ALS menangkap pola nyata dibanding baseline populer)
TASTE_BUNDLES: list[list[str]] = [
    ["m-1", "m-47", "m-13", "m-15"],      # Paket Ayam Goreng + Sop
    ["m-1", "m-21", "m-5", "m-18"],       # Paket Pedas Balado + Lodeh
    ["m-14", "m-6", "m-35", "m-33"],      # Paket Mie + Capcay + Ayam Kecap
    ["m-2", "m-12", "m-24", "m-34"],      # Paket Ringan Bayam + Lele + Tempe
    ["m-1", "m-46", "m-5", "m-33"],       # Paket Opor Ayam + Lodeh
]


def generate_synthetic_dataset(
    seed: int = 42,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Menghasilkan dataset sintetis yang deterministik & aman dibagikan."""
    rng = random.Random(seed)
    ref = reference_date or date(2026, 12, 9)
    menu_by_id = {m["id"]: m for m in SYNTHETIC_MENUS}

    customers: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []

    # 36 pelanggan terbagi ke 4 profil perilaku RFM + 4 pelanggan baru tanpa transaksi
    profiles = (
        [("loyal", 14, 18, 1, 7, 2)] * 10
        + [("regular", 6, 11, 3, 18, 1)] * 12
        + [("occasional", 2, 5, 10, 42, 1)] * 8
        + [("at_risk", 1, 3, 45, 82, 1)] * 6
        + [("cold_start", 0, 0, 0, 0, 0)] * 4
    )

    order_seq = 1
    for idx, (tier, min_f, max_f, min_r, max_r, max_qty) in enumerate(profiles, start=1):
        cid = f"00000000-0000-4000-8000-{idx:012d}"
        customers.append({"id": cid, "profile_completed": True})
        if tier == "cold_start":
            continue

        bundle = TASTE_BUNDLES[idx % len(TASTE_BUNDLES)]
        n_orders = rng.randint(min_f, max_f)
        last_recency = rng.randint(min_r, max_r)
        order_days_ago = sorted(
            [last_recency] + [rng.randint(last_recency, 86) for _ in range(max(0, n_orders - 1))],
            reverse=True,
        )

        for days_ago in order_days_ago:
            odate = ref - timedelta(days=days_ago)
            chosen_ids = rng.sample(bundle, k=rng.randint(2, min(4, len(bundle))))
            if rng.random() < 0.25:
                chosen_ids.append("m-45")  # Sendok (Alat Makan) untuk memastikan terfilter
            items = []
            total = 0
            for mid in chosen_ids:
                m = menu_by_id[mid]
                qty = 1 if mid == "m-45" else rng.randint(1, max_qty)
                subtotal = m["price"] * qty
                total += subtotal
                items.append(
                    {
                        "id": mid,
                        "name": m["name"],
                        "price": m["price"],
                        "qty": qty,
                        "subtotal": subtotal,
                    }
                )
            orders.append(
                {
                    "order_number": f"SYN-{order_seq:05d}",
                    "customer_id": cid,
                    "items": items,
                    "total_price": total,
                    "order_date": odate.isoformat(),
                    "payment_method": "Kasbon" if idx % 3 == 0 else "Cash",
                }
            )
            order_seq += 1

    return {
        "is_synthetic": True,
        "reference_date": ref.isoformat(),
        "menus": list(SYNTHETIC_MENUS),
        "customers": customers,
        "orders": orders,
    }
