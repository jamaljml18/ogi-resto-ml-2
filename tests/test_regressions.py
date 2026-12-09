import unittest
from datetime import date
from unittest.mock import patch, Mock
from ogi_ml.data import SupabaseRestClient, load_supabase_dataset
from ogi_ml.rfm_segmentation import train_rfm_kmeans
from ogi_ml.pipeline import main, publish_to_supabase

class RegressionTests(unittest.TestCase):
    def test_identical_active_customers_are_preserved(self):
        customers = [{"id": str(i)} for i in range(7)]
        orders = [{"customer_id": str(i), "order_number": str(i), "order_date": "2026-12-09", "total_price": 10000} for i in range(6)]
        result = train_rfm_kmeans(customers, orders, date(2026, 12, 10))
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(len(result["customer_segments"]), 7)
        self.assertEqual(result["summaries"][0]["customer_count"], 7)
        self.assertEqual(sum(r["frequency_orders"] for r in result["customer_segments"]), 6)

    def test_pagination_respects_server_cap_and_stable_order(self):
        client = SupabaseRestClient("https://example.invalid", "test")
        calls = []
        def get(url, **kw):
            calls.append(kw["params"])
            offset = int(kw["params"]["offset"])
            return Mock(json=lambda: list(range(offset, min(offset + 2, 5))), raise_for_status=lambda: None)
        with patch("ogi_ml.data.requests.get", side_effect=get):
            self.assertEqual(client.get("orders", {"order": "created_at.asc,order_number.asc"}), list(range(5)))
        self.assertEqual([int(c["offset"]) for c in calls], [0, 2, 4, 5])
        self.assertTrue(all(c["order"] == "created_at.asc,order_number.asc" for c in calls))

    def test_page_failure_does_not_return_partial_dataset(self):
        client = SupabaseRestClient("https://example.invalid", "test")
        response = Mock(json=lambda: [{"id": 1}], raise_for_status=lambda: None)
        with patch("ogi_ml.data.requests.get", side_effect=[response, RuntimeError("offline")]):
            with self.assertRaises(RuntimeError): client.get("customers", {"order": "id.asc"})

    def test_duplicate_orders_abort_dataset(self):
        client = Mock()
        client.get.side_effect = [[], [], [{"order_number": "x"}, {"order_number": "x"}]]
        with self.assertRaises(ValueError): load_supabase_dataset(client)

    def test_cli_uses_environment_then_explicit_overrides(self):
        result = {"is_synthetic": True, "rfm": {"status": "insufficient_data", "selected_k": 0, "metrics": {}, "summaries": []}, "evaluation": {}}
        with patch.dict("os.environ", {"ML_ANALYSIS_DAYS": "31", "ML_TOP_K": "7"}), patch("ogi_ml.pipeline.load_default_env_files"), patch("ogi_ml.pipeline.run_offline_pipeline", return_value=result) as run, patch("builtins.print"):
            self.assertEqual(main(["evaluate", "--source", "synthetic", "--days", "12", "--k", "3"]), 0)
            self.assertEqual(run.call_args.kwargs["analysis_days"], 12)
            self.assertEqual(run.call_args.kwargs["top_k"], 7)
            self.assertEqual(run.call_args.kwargs["eval_k"], 3)

    def test_synthetic_results_never_publish(self):
        client = Mock()
        with self.assertRaises(ValueError): publish_to_supabase(client, {"is_synthetic": True})
        client.post.assert_not_called()
