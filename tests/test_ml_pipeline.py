"""Pengujian otomatis pipeline ML tradisional Ogi Resto (RFM K-Means, Item-CF, Implicit ALS)."""

from __future__ import annotations

from datetime import date
import unittest

from ogi_ml.evaluation import evaluate_temporal_models, split_orders_by_cutoff
from ogi_ml.pipeline import run_offline_pipeline
from ogi_ml.recommender import (
    ImplicitALSRecommender,
    ItemBasedCFRecommender,
    PopularityBaseline,
)
from ogi_ml.rfm_segmentation import compute_rfm_features, train_rfm_kmeans
from ogi_ml.synthetic import SYNTHETIC_MENUS, generate_synthetic_dataset


class TestOgiMLPipeline(unittest.TestCase):
    def test_rfm_counts_unique_orders_not_line_items_and_separates_cold_start(self) -> None:
        customers = [{"id": "c-1"}, {"id": "c-2"}]
        orders = [
            {
                "order_number": "ORD-1",
                "customer_id": "c-1",
                "order_date": "2026-12-07",
                "total_price": 15000,
                "items": [{"id": "m-1", "qty": 1}, {"id": "m-47", "qty": 1}, {"id": "m-45", "qty": 1}],
            },
            {
                "order_number": "ORD-1",  # duplikat order_number tidak dihitung 2x
                "customer_id": "c-1",
                "order_date": "2026-12-07",
                "total_price": 15000,
                "items": [{"id": "m-1", "qty": 1}],
            },
            {
                "order_number": "ORD-2",
                "customer_id": "c-1",
                "order_date": "2026-12-09",
                "total_price": 10000,
                "items": [{"id": "m-2", "qty": 1}],
            },
        ]
        active, insufficient = compute_rfm_features(
            customers, orders, analysis_end_date=date(2026, 12, 9), analysis_days=90
        )
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["recency_days"], 0)
        self.assertEqual(active[0]["frequency_orders"], 2)
        self.assertEqual(active[0]["monetary_total"], 25000)
        self.assertEqual(len(insufficient), 1)
        self.assertEqual(insufficient[0]["customer_id"], "c-2")
        self.assertEqual(insufficient[0]["status"], "insufficient_data")

    def test_rfm_does_not_force_clusters_when_data_is_too_small(self) -> None:
        customers = [{"id": f"c-{i}"} for i in range(3)]
        orders = [
            {"order_number": f"O-{i}", "customer_id": f"c-{i}", "order_date": "2026-12-08", "total_price": 10000}
            for i in range(3)
        ]
        res = train_rfm_kmeans(customers, orders, analysis_end_date=date(2026, 12, 9))
        self.assertEqual(res["status"], "insufficient_data")
        self.assertEqual(res["selected_k"], 0)

    def test_temporal_split_prevents_future_leakage(self) -> None:
        ds = generate_synthetic_dataset(seed=7)
        cutoff = date(2026, 11, 20)
        train, test = split_orders_by_cutoff(ds["orders"], cutoff)
        self.assertTrue(train and test)
        self.assertTrue(all(o["order_date"] < "2026-11-20" for o in train))
        self.assertTrue(all(o["order_date"] >= "2026-11-20" for o in test))

    def test_recommendations_exclude_non_food_and_inactive_and_allow_repeat_food(self) -> None:
        ds = generate_synthetic_dataset(seed=42)
        cf = ItemBasedCFRecommender().fit(ds["orders"], SYNTHETIC_MENUS)
        als = ImplicitALSRecommender().fit(ds["orders"], SYNTHETIC_MENUS)

        # Pelanggan aktif mendapatkan rekomendasi personal termasuk repeat makanan yang valid
        loyal_cid = ds["customers"][0]["id"]
        cf_recs = cf.recommend(loyal_cid, top_k=6)
        als_recs = als.recommend(loyal_cid, top_k=6)
        for recs in (cf_recs, als_recs):
            ids = [r["menu_id"] for r in recs]
            self.assertEqual(len(ids), 6)
            self.assertNotIn("m-45", ids)  # Alat Makan tidak direkomendasikan
            self.assertNotIn("m-99", ids)  # Menu nonaktif tidak direkomendasikan

        # Pelanggan baru (cold-start) jatuh ke popular_baseline dan tidak mengklaim personalisasi
        new_cid = ds["customers"][-1]["id"]
        cold_recs = cf.recommend(new_cid, top_k=5)
        self.assertTrue(all(r["source"] == "popular_baseline" for r in cold_recs))

    def test_full_offline_pipeline_and_temporal_evaluation_comparison(self) -> None:
        ds = generate_synthetic_dataset(seed=42)
        result = run_offline_pipeline(ds, analysis_days=90, top_k=6, eval_k=5, model_choice="item_cf")
        self.assertTrue(result["is_synthetic"])
        self.assertEqual(result["rfm"]["status"], "segmented")
        self.assertGreaterEqual(result["rfm"]["selected_k"], 2)
        self.assertIsNotNone(result["rfm"]["metrics"]["silhouette_score"])

        ev = result["evaluation"]
        self.assertEqual(ev["status"], "evaluated")
        for key in ("popular_baseline", "item_cf", "implicit_als"):
            self.assertIn(key, ev["models"])
            self.assertGreaterEqual(ev["models"][key]["recall_at_5"], 0.0)
            self.assertGreaterEqual(ev["models"][key]["precision_at_5"], 0.0)
        # Pastikan Item-CF & ALS menangkap pola selera pada dataset sintetis lebih baik atau setara baseline
        self.assertGreaterEqual(
            ev["models"]["item_cf"]["recall_at_5"],
            ev["models"]["popular_baseline"]["recall_at_5"],
        )


if __name__ == "__main__":
    unittest.main()
