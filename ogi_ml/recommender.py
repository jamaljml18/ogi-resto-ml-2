"""ML 2: Rekomendasi Menu Personal (Popularity Baseline, Item-Based CF, & Implicit ALS)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .data import is_food_menu


def build_interaction_matrix(
    orders: list[dict[str, Any]],
    menus: list[dict[str, Any]],
) -> tuple[list[str], list[str], np.ndarray]:
    """Membangun matriks interaksi customer_id x menu_id (hanya menu makanan aktif).

    Pembobotan sinyal pembelian: `log1p(total_qty)` agar pelanggan yang memesan
    berulang memiliki bobot kuat tanpa didominasi 1 pesanan borongan ekstrem.
    """
    valid_food_ids = {str(m["id"]) for m in menus if m.get("id") and is_food_menu(m)}
    raw_qty: dict[tuple[str, str], float] = defaultdict(float)
    customers_set: set[str] = set()
    menus_set: set[str] = set()

    for ord_row in orders:
        cid = str(ord_row.get("customer_id") or "").strip()
        if not cid:
            continue
        items = ord_row.get("items") or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("_meta"):
                continue
            mid = str(item.get("id") or "").strip()
            if mid not in valid_food_ids:
                continue
            qty = max(1, int(item.get("qty") or 1))
            raw_qty[(cid, mid)] += float(qty)
            customers_set.add(cid)
            menus_set.add(mid)

    customer_ids = sorted(customers_set)
    menu_ids = sorted(menus_set)
    c_idx = {c: i for i, c in enumerate(customer_ids)}
    m_idx = {m: i for i, m in enumerate(menu_ids)}

    mat = np.zeros((len(customer_ids), len(menu_ids)), dtype=np.float64)
    for (cid, mid), total_qty in raw_qty.items():
        mat[c_idx[cid], m_idx[mid]] = float(np.log1p(total_qty))
    return customer_ids, menu_ids, mat


class PopularityBaseline:
    """Baseline menu populer tersedia (selalu menjadi pembanding & fallback cold-start)."""

    def __init__(self) -> None:
        self.ranked_menus: list[tuple[str, float]] = []

    def fit(self, orders: list[dict[str, Any]], menus: list[dict[str, Any]]) -> "PopularityBaseline":
        valid_food_ids = {str(m["id"]) for m in menus if m.get("id") and is_food_menu(m)}
        counts: dict[str, float] = {mid: 0.0 for mid in valid_food_ids}
        for ord_row in orders:
            for item in ord_row.get("items") or []:
                if not isinstance(item, dict) or item.get("_meta"):
                    continue
                mid = str(item.get("id") or "").strip()
                if mid in counts:
                    counts[mid] += float(max(1, int(item.get("qty") or 1)))
        self.ranked_menus = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        return self

    def recommend(self, customer_id: str | None = None, top_k: int = 6) -> list[dict[str, Any]]:
        out = []
        for rank, (mid, score) in enumerate(self.ranked_menus[:top_k], start=1):
            out.append(
                {
                    "menu_id": mid,
                    "rank": rank,
                    "score": round(float(score), 4),
                    "source": "popular_baseline",
                    "reason_code": "popular_available",
                    "reason_text": "Menu populer yang tersedia pada jadwal pilihan Anda",
                }
            )
        return out


class ItemBasedCFRecommender:
    """Item-based Collaborative Filtering menggunakan Cosine Similarity.

    Menu yang pernah dibeli TETAP boleh direkomendasikan lagi karena makanan
    katering bersifat pembelian berulang (repeat consumption).
    """

    def __init__(self, repeat_boost: float = 0.35) -> None:
        self.repeat_boost = repeat_boost
        self.customer_ids: list[str] = []
        self.menu_ids: list[str] = []
        self.c_idx: dict[str, int] = {}
        self.mat: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.sim: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.baseline = PopularityBaseline()

    def fit(self, orders: list[dict[str, Any]], menus: list[dict[str, Any]]) -> "ItemBasedCFRecommender":
        self.baseline.fit(orders, menus)
        self.customer_ids, self.menu_ids, self.mat = build_interaction_matrix(orders, menus)
        self.c_idx = {c: i for i, c in enumerate(self.customer_ids)}
        if self.mat.shape[1] >= 2 and self.mat.shape[0] >= 1:
            sim = cosine_similarity(self.mat.T)
            np.fill_diagonal(sim, 0.0)
            self.sim = np.clip(sim, 0.0, 1.0)
        else:
            self.sim = np.zeros((len(self.menu_ids), len(self.menu_ids)), dtype=np.float64)
        return self

    def recommend(self, customer_id: str | None, top_k: int = 6) -> list[dict[str, Any]]:
        if not customer_id or customer_id not in self.c_idx or not self.menu_ids:
            return self.baseline.recommend(customer_id, top_k=top_k)

        user_vec = self.mat[self.c_idx[customer_id]]
        if float(user_vec.sum()) <= 0.0:
            return self.baseline.recommend(customer_id, top_k=top_k)

        # Skor CF = kombinasi kemiripan item-item + bobot preferensi ulang makanan favorit
        cf_scores = user_vec @ self.sim
        combined = cf_scores + (self.repeat_boost * user_vec)
        order_idx = np.argsort(-combined)

        recs: list[dict[str, Any]] = []
        used: set[str] = set()
        for idx in order_idx:
            score = float(combined[idx])
            if score <= 0.0:
                continue
            mid = self.menu_ids[int(idx)]
            used.add(mid)
            is_repeat = user_vec[int(idx)] > 0.0
            recs.append(
                {
                    "menu_id": mid,
                    "rank": len(recs) + 1,
                    "score": round(score, 4),
                    "source": "item_cf",
                    "reason_code": "repeat_favorite" if is_repeat else "similar_taste_pattern",
                    "reason_text": (
                        "Menu favorit yang sering Anda pesan sebelumnya"
                        if is_repeat
                        else "Sering dipesan bersama menu pilihan Anda"
                    ),
                }
            )
            if len(recs) >= top_k:
                break

        if len(recs) < top_k:
            for base_item in self.baseline.recommend(customer_id, top_k=top_k * 2):
                if base_item["menu_id"] not in used:
                    used.add(base_item["menu_id"])
                    recs.append({**base_item, "rank": len(recs) + 1})
                    if len(recs) >= top_k:
                        break
        return recs


class ImplicitALSRecommender:
    """Model pembanding Implicit ALS (Hu, Koren & Volinsky 2008).

    Confidence: c_ui = 1 + alpha * r_ui; preference: p_ui = 1 if r_ui > 0 else 0.
    Implementasi murni NumPy/SciPy (deterministik & tanpa ekstensi C++).
    """

    def __init__(
        self,
        factors: int = 8,
        alpha: float = 15.0,
        reg: float = 0.15,
        iterations: int = 12,
        seed: int = 42,
    ) -> None:
        self.factors = factors
        self.alpha = alpha
        self.reg = reg
        self.iterations = iterations
        self.seed = seed
        self.customer_ids: list[str] = []
        self.menu_ids: list[str] = []
        self.c_idx: dict[str, int] = {}
        self.user_factors: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.item_factors: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.mat: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.baseline = PopularityBaseline()

    def fit(self, orders: list[dict[str, Any]], menus: list[dict[str, Any]]) -> "ImplicitALSRecommender":
        self.baseline.fit(orders, menus)
        self.customer_ids, self.menu_ids, self.mat = build_interaction_matrix(orders, menus)
        self.c_idx = {c: i for i, c in enumerate(self.customer_ids)}
        n_users, n_items = self.mat.shape
        if n_users < 3 or n_items < 3:
            self.user_factors = np.zeros((0, 0), dtype=np.float64)
            self.item_factors = np.zeros((0, 0), dtype=np.float64)
            return self

        f = min(self.factors, n_users - 1, n_items - 1)
        rng = np.random.default_rng(self.seed)
        X = rng.normal(0.0, 0.1, size=(n_users, f))
        Y = rng.normal(0.0, 0.1, size=(n_items, f))
        P = (self.mat > 0).astype(np.float64)
        C = 1.0 + self.alpha * self.mat
        eye_f = self.reg * np.eye(f, dtype=np.float64)

        for _ in range(self.iterations):
            YtY = Y.T @ Y
            for u in range(n_users):
                cu_minus_1 = C[u] - 1.0
                A = YtY + (Y.T * cu_minus_1) @ Y + eye_f
                b = (Y.T * C[u]) @ P[u]
                X[u] = np.linalg.solve(A, b)

            XtX = X.T @ X
            for i in range(n_items):
                ci_minus_1 = C[:, i] - 1.0
                A = XtX + (X.T * ci_minus_1) @ X + eye_f
                b = (X.T * C[:, i]) @ P[:, i]
                Y[i] = np.linalg.solve(A, b)

        self.user_factors = X
        self.item_factors = Y
        return self

    def recommend(self, customer_id: str | None, top_k: int = 6) -> list[dict[str, Any]]:
        if (
            not customer_id
            or customer_id not in self.c_idx
            or self.user_factors.size == 0
            or self.item_factors.size == 0
        ):
            return self.baseline.recommend(customer_id, top_k=top_k)

        uid = self.c_idx[customer_id]
        scores = self.user_factors[uid] @ self.item_factors.T
        order_idx = np.argsort(-scores)
        recs: list[dict[str, Any]] = []
        used: set[str] = set()
        for idx in order_idx:
            mid = self.menu_ids[int(idx)]
            used.add(mid)
            recs.append(
                {
                    "menu_id": mid,
                    "rank": len(recs) + 1,
                    "score": round(float(scores[idx]), 4),
                    "source": "implicit_als",
                    "reason_code": "latent_preference",
                    "reason_text": "Direkomendasikan berdasarkan pola interaksi pesanan Anda",
                }
            )
            if len(recs) >= top_k:
                break
        if len(recs) < top_k:
            for base_item in self.baseline.recommend(customer_id, top_k=top_k * 2):
                if base_item["menu_id"] not in used:
                    used.add(base_item["menu_id"])
                    recs.append({**base_item, "rank": len(recs) + 1})
                    if len(recs) >= top_k:
                        break
        return recs


def compute_segment_menu_affinity(
    orders: list[dict[str, Any]],
    menus: list[dict[str, Any]],
    customer_segments: list[dict[str, Any]],
    top_per_segment: int = 5,
) -> list[dict[str, Any]]:
    """Menghitung ringkasan minat menu makanan terpopuler per segmen RFM untuk Dashboard Admin."""
    valid_food_ids = {str(m["id"]) for m in menus if m.get("id") and is_food_menu(m)}
    seg_by_customer = {
        str(s["customer_id"]): (s.get("cluster_id"), str(s.get("segment_label") or "Belum Cukup Data"))
        for s in customer_segments
        if s.get("customer_id")
    }

    seg_menu_counts: dict[tuple[Any, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    seg_totals: dict[tuple[Any, str], int] = defaultdict(int)

    for ord_row in orders:
        cid = str(ord_row.get("customer_id") or "").strip()
        if cid not in seg_by_customer:
            continue
        seg_key = seg_by_customer[cid]
        for item in ord_row.get("items") or []:
            if not isinstance(item, dict) or item.get("_meta"):
                continue
            mid = str(item.get("id") or "").strip()
            if mid not in valid_food_ids:
                continue
            qty = max(1, int(item.get("qty") or 1))
            seg_menu_counts[seg_key][mid][0] += 1
            seg_menu_counts[seg_key][mid][1] += qty
            seg_totals[seg_key] += qty

    rows: list[dict[str, Any]] = []
    for seg_key, menu_map in seg_menu_counts.items():
        cluster_id, segment_label = seg_key
        total_seg_qty = max(1, seg_totals[seg_key])
        ranked = sorted(menu_map.items(), key=lambda x: (-x[1][1], -x[1][0], x[0]))[:top_per_segment]
        for mid, (ord_cnt, tot_qty) in ranked:
            rows.append(
                {
                    "cluster_id": cluster_id,
                    "segment_label": segment_label,
                    "menu_id": mid,
                    "order_count": ord_cnt,
                    "total_qty": tot_qty,
                    "share_pct": round((tot_qty / total_seg_qty) * 100.0, 2),
                }
            )
    return rows
