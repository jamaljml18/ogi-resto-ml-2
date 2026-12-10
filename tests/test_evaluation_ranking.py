import json
from math import log2
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from ogi_ml.evaluation import ndcg_at_k, _evaluate_recommender, compare_top_k, evaluate_temporal_models
from ogi_ml.synthetic import generate_synthetic_dataset
from train.run_pipeline import load_artifact, save_artifact


class RankingEvaluationTests(unittest.TestCase):
    def test_ideal_ranking(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "x"], {"a", "b"}, 3), 1.0)

    def test_rank_matters_while_recall_and_precision_do_not(self):
        def metrics(ids):
            model = Mock()
            model.recommend.return_value = [{"menu_id": mid} for mid in ids]
            return _evaluate_recommender(model, {"c": {"a", "b"}}, 4, 4)
        first = metrics(["a", "b", "x", "y"])
        last = metrics(["x", "y", "a", "b"])
        self.assertEqual(first["recall_at_4"], last["recall_at_4"])
        self.assertEqual(first["precision_at_4"], last["precision_at_4"])
        self.assertGreater(first["ndcg_at_4"], last["ndcg_at_4"])
        self.assertEqual(last["ndcg_at_4"], round((0.5 + 1/log2(5))/(1 + 1/log2(3)), 4))

    def test_no_hits_and_empty_inputs(self):
        for predictions, truth in [(["x"], {"a"}), ([], {"a"}), (["a"], set())]:
            self.assertEqual(ndcg_at_k(predictions, truth, 5), 0.0)
        self.assertEqual(_evaluate_recommender(Mock(), {}, 3, 5)["ndcg_at_5"], 0.0)
        self.assertEqual(_evaluate_recommender(Mock(), {"c": set()}, 3, 5)["ndcg_at_5"], 0.0)

    def test_ideal_denominator_and_dynamic_k(self):
        self.assertEqual(ndcg_at_k(["a"], {"a"}, 5), 1.0)
        self.assertEqual(ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["x", "a"], {"a"}, 2), 1/log2(3))
        with self.assertRaises(ValueError): ndcg_at_k([], set(), 0)

    def test_duplicates_keep_position_without_repeat_credit(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "a", "b"], {"a", "b"}, 3), 1.5/(1 + 1/log2(3)))
        self.assertEqual(ndcg_at_k(["a", "a", "a"], {"a"}, 3), 1.0)

    def test_diagnostics_distinguish_sets_and_rankings(self):
        a, b = Mock(), Mock()
        a.recommend.return_value = [{"menu_id": "a"}, {"menu_id": "b"}]
        b.recommend.return_value = [{"menu_id": "b"}, {"menu_id": "a"}]
        self.assertEqual(compare_top_k(a, b, {"c": {"a"}, "empty": set()}, 2),
                         {"evaluated_customers": 1, "identical_sets": 1, "identical_rankings": 0})
        self.assertEqual(compare_top_k(a, b, {}, 2)["evaluated_customers"], 0)

    def test_synthetic_metrics_and_artifact_roundtrip(self):
        dataset = generate_synthetic_dataset()
        report = evaluate_temporal_models(dataset["orders"], dataset["menus"])
        expected = {"popular_baseline": (0.4318, 0.3273, 0.2941),
                    "item_cf": (1.0, 0.7455, 0.9412), "implicit_als": (1.0, 0.7455, 0.9412)}
        for name, values in expected.items():
            metrics = report["models"][name]
            self.assertEqual(tuple(metrics[key] for key in ("recall_at_5", "precision_at_5", "coverage_at_5")), values)
            self.assertTrue(0 <= metrics["ndcg_at_5"] <= 1)
        self.assertEqual(report["top_k_comparison"]["item_cf_vs_implicit_als"],
                         {"evaluated_customers": 22, "identical_sets": 9, "identical_rankings": 0})
        from test_training_workflow import result
        payload = result(True)
        payload["evaluation"] = report
        with tempfile.TemporaryDirectory() as folder:
            artifact = save_artifact(Path(folder), dataset, payload,
                {"model": "item_cf", "days": 90, "k": 5, "top_k": 6}, "synthetic", None)
            self.assertEqual(load_artifact(artifact)["result"]["evaluation"], report)
            self.assertEqual(json.loads(artifact.with_name("report.json").read_text())["evaluation"], report)

    def test_dynamic_k_all_models(self):
        dataset = generate_synthetic_dataset()
        report = evaluate_temporal_models(dataset["orders"], dataset["menus"], k=3)
        for metrics in report["models"].values():
            self.assertIn("ndcg_at_3", metrics)
            self.assertNotIn("ndcg_at_5", metrics)

    def test_publication_accepts_old_and_new_evaluation_json(self):
        from ogi_ml.pipeline import publish_to_supabase
        for evaluation in ({"status": "insufficient_data"},
                           {"models": {"item_cf": {"ndcg_at_5": 0.8}}}):
            client = Mock()
            client.post.return_value = [{"run_id": "test-run"}]
            payload = {"is_synthetic": False, "rfm_version": "rfm-test", "rec_version": "cf-test",
                       "rfm": {"analysis_start_date": "2026-01-01", "analysis_end_date": "2026-02-01",
                               "metrics": {}, "selected_k": 0, "summaries": [], "customer_segments": []},
                       "evaluation": evaluation, "global_popular": [],
                       "recommendations_by_customer": {}, "segment_menu_affinity": []}
            publish_to_supabase(client, payload)
            runs = [call.args[1] for call in client.post.call_args_list if call.args[0] == "ml_model_runs"]
            self.assertEqual(runs[1]["metrics"], evaluation)
