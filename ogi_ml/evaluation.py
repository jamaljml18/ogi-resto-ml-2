"""Evaluasi offline rekomendasi berbasis pembagian waktu (temporal split) tanpa kebocoran data masa depan."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from math import log2
from typing import Any

from .data import is_food_menu, parse_iso_date
from .recommender import (
    ImplicitALSRecommender,
    ItemBasedCFRecommender,
    PopularityBaseline,
)


def split_orders_by_cutoff(
    orders: list[dict[str, Any]],
    cutoff_date: date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Memisahkan transaksi: train (< cutoff_date) dan test (>= cutoff_date)."""
    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for ord_row in orders:
        odate = parse_iso_date(ord_row.get("order_date"))
        if odate is None:
            continue
        if odate < cutoff_date:
            train.append(ord_row)
        else:
            test.append(ord_row)
    return train, test


def _ground_truth_by_customer(
    test_orders: list[dict[str, Any]],
    menus: list[dict[str, Any]],
) -> dict[str, set[str]]:
    valid_food_ids = {str(m["id"]) for m in menus if m.get("id") and is_food_menu(m)}
    truth: dict[str, set[str]] = defaultdict(set)
    for ord_row in test_orders:
        cid = str(ord_row.get("customer_id") or "").strip()
        if not cid:
            continue
        for item in ord_row.get("items") or []:
            if not isinstance(item, dict) or item.get("_meta"):
                continue
            mid = str(item.get("id") or "").strip()
            if mid in valid_food_ids:
                truth[cid].add(mid)
    return dict(truth)


def ndcg_at_k(pred_ids: list[str], actual_items: set[str], k: int) -> float:
    """Binary NDCG; duplicates retain their position but earn credit only once."""
    if k < 1:
        raise ValueError("k must be positive")
    if not actual_items:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, mid in enumerate(pred_ids[:k], start=1):
        if mid in actual_items and mid not in seen:
            dcg += 1.0 / log2(rank + 1)
        seen.add(mid)
    ideal = sum(1.0 / log2(rank + 1) for rank in range(1, min(k, len(actual_items)) + 1))
    return dcg / ideal


def compare_top_k(model_a: Any, model_b: Any,
                  truth_by_customer: dict[str, set[str]], k: int) -> dict[str, int]:
    """Compare the same test customers without exposing customer IDs in reports."""
    customers = identical_sets = identical_rankings = 0
    for cid, actual_items in truth_by_customer.items():
        if not actual_items:
            continue
        a = [r["menu_id"] for r in model_a.recommend(cid, top_k=k)[:k]]
        b = [r["menu_id"] for r in model_b.recommend(cid, top_k=k)[:k]]
        customers += 1
        identical_sets += set(a) == set(b)
        identical_rankings += a == b
    return {"evaluated_customers": customers, "identical_sets": identical_sets,
            "identical_rankings": identical_rankings}


def _evaluate_recommender(
    model: Any,
    truth_by_customer: dict[str, set[str]],
    catalog_size: int,
    k: int,
) -> dict[str, Any]:
    if not truth_by_customer:
        return {
            "evaluated_customers": 0,
            f"recall_at_{k}": 0.0,
            f"precision_at_{k}": 0.0,
            f"coverage_at_{k}": 0.0,
            f"ndcg_at_{k}": 0.0,
        }

    recalls: list[float] = []
    precisions: list[float] = []
    ndcgs: list[float] = []
    recommended_unique: set[str] = set()

    for cid, actual_items in truth_by_customer.items():
        if not actual_items:
            continue
        recs = model.recommend(cid, top_k=k)
        pred_ids = [r["menu_id"] for r in recs[:k]]
        recommended_unique.update(pred_ids)
        ndcgs.append(ndcg_at_k(pred_ids, actual_items, k))
        hits = len(set(pred_ids) & actual_items)
        recalls.append(hits / len(actual_items))
        precisions.append(hits / max(1, min(k, len(pred_ids))))

    n = len(recalls)
    return {
        "evaluated_customers": n,
        f"recall_at_{k}": round(sum(recalls) / max(1, n), 4),
        f"precision_at_{k}": round(sum(precisions) / max(1, n), 4),
        f"coverage_at_{k}": round(len(recommended_unique) / max(1, catalog_size), 4),
        f"ndcg_at_{k}": round(sum(ndcgs) / max(1, n), 4),
    }


def evaluate_temporal_models(
    orders: list[dict[str, Any]],
    menus: list[dict[str, Any]],
    cutoff_date: date | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Membandingkan Popularity Baseline, Item-Based CF, dan Implicit ALS pada cutoff waktu identik."""
    if k < 1:
        raise ValueError("k must be positive")
    dates = sorted(
        d for d in (parse_iso_date(o.get("order_date")) for o in orders) if d is not None
    )
    if not dates:
        return {
            "status": "insufficient_data",
            "cutoff_date": None,
            "k": k,
            "models": {},
            "note": "Belum ada transaksi valid untuk evaluasi temporal.",
        }

    if cutoff_date is None:
        # Gunakan kuantil 80% tanggal transaksi sebagai cutoff alami
        cutoff_idx = max(1, int(len(dates) * 0.8))
        cutoff_date = dates[min(cutoff_idx, len(dates) - 1)]
        if cutoff_date == dates[0] and dates[-1] > dates[0]:
            cutoff_date = dates[-1] - timedelta(days=1)

    train_orders, test_orders = split_orders_by_cutoff(orders, cutoff_date)
    truth = _ground_truth_by_customer(test_orders, menus)
    catalog_size = sum(1 for m in menus if is_food_menu(m))

    baseline = PopularityBaseline().fit(train_orders, menus)
    item_cf = ItemBasedCFRecommender().fit(train_orders, menus)
    als = ImplicitALSRecommender().fit(train_orders, menus)

    base_metrics = _evaluate_recommender(baseline, truth, catalog_size, k)
    cf_metrics = _evaluate_recommender(item_cf, truth, catalog_size, k)
    als_metrics = _evaluate_recommender(als, truth, catalog_size, k)

    als_sufficient = len(als.customer_ids) >= 3 and len(als.menu_ids) >= 3
    return {
        "status": "evaluated" if truth else "insufficient_test_data",
        "cutoff_date": cutoff_date.isoformat(),
        "train_orders": len(train_orders),
        "test_orders": len(test_orders),
        "k": k,
        "models": {
            "popular_baseline": base_metrics,
            "item_cf": cf_metrics,
            "implicit_als": {
                **als_metrics,
                "sufficient_data": als_sufficient,
            },
        },
        "top_k_comparison": {
            "item_cf_vs_implicit_als": compare_top_k(item_cf, als, truth, k),
        },
        "availability_caveat": (
            "Evaluasi offline menggunakan status aktif menu saat ini karena histori jadwal "
            "ketersediaan harian masa lalu belum tersimpan secara terpisah."
        ),
    }
