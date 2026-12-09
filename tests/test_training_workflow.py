import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from train.run_pipeline import (load_artifact, main, operation_lock, project_origin,
    publish_artifact, save_artifact)


def result(synthetic=False):
    return {
        "is_synthetic": synthetic, "generated_at": "2026-12-10T00:00:00Z",
        "rfm_version": "rfm-original", "rec_version": "item_cf-original",
        "rfm": {"status": "insufficient_data", "selected_k": 0, "metrics": {},
                "summaries": [], "customer_segments": []},
        "evaluation": {"status": "insufficient_data"}, "global_popular": [],
        "recommendations_by_customer": {}, "segment_menu_affinity": [],
    }


class TrainingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ogi-training-test-")
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.config = {"model": "item_cf", "days": 90, "k": 5, "top_k": 6}
        self.dataset = {"customers": [{"id": "c"}], "orders": [], "menus": [], "snapshot_at": "test"}

    def save(self, synthetic=False):
        return save_artifact(self.output, self.dataset, result(synthetic), self.config,
            "synthetic" if synthetic else "supabase", None if synthetic else "https://example.supabase.co")

    def test_artifact_roundtrip_preserves_results_without_raw_dataset(self):
        artifact = self.save()
        loaded = load_artifact(artifact)
        self.assertEqual(loaded["result"], result())
        self.assertEqual(loaded["report"]["row_counts"]["customers"], 1)
        self.assertNotIn("orders", loaded)
        self.assertEqual(json.loads(artifact.with_name("report.json").read_text()), loaded["report"])

    def test_modified_artifact_is_rejected(self):
        artifact = self.save()
        artifact.write_text(artifact.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Checksum"): load_artifact(artifact)

    def test_synthetic_publish_rejected_before_client_configuration(self):
        artifact = self.save(True)
        with patch("train.run_pipeline.SupabaseRestClient.from_env") as factory, patch("builtins.print"):
            self.assertEqual(main(["publish", "--artifact", str(artifact)]), 1)
            factory.assert_not_called()

    def test_wrong_project_cannot_receive_artifact(self):
        artifact = self.save()
        client = Mock(rest_base="https://different.supabase.co/rest/v1")
        with patch("train.run_pipeline.publish_to_supabase") as publish:
            with self.assertRaisesRegex(ValueError, "Project Supabase berbeda"): publish_artifact(artifact, client)
            publish.assert_not_called()

    def test_publish_uses_exact_result_without_retraining_and_prevents_repeat(self):
        artifact = self.save()
        client = Mock(rest_base="https://example.supabase.co/rest/v1")
        with patch("train.run_pipeline.publish_to_supabase", return_value={"rfm_run_id": "rfm-id", "rec_run_id": "rec-id"}) as publish, patch("train.run_pipeline.run_offline_pipeline") as train:
            receipt = publish_artifact(artifact, client)
            train.assert_not_called()
            self.assertEqual(publish.call_args.args[1], result())
            self.assertEqual(receipt["rec_run_id"], "rec-id")
            self.assertTrue(artifact.with_name("published.json").is_file())
            with self.assertRaisesRegex(ValueError, "sudah dipublikasikan"): publish_artifact(artifact, client)
            self.assertEqual(publish.call_count, 1)

    def test_publication_failure_keeps_artifact_and_no_success_receipt(self):
        artifact = self.save()
        client = Mock(rest_base="https://example.supabase.co/rest/v1")
        with patch("train.run_pipeline.publish_to_supabase", side_effect=RuntimeError("outage")):
            with self.assertRaises(RuntimeError): publish_artifact(artifact, client)
        self.assertEqual(load_artifact(artifact)["result"], result())
        self.assertFalse(artifact.with_name("published.json").exists())
        self.assertFalse(artifact.with_name("publish.lock").exists())

    def test_local_lock_blocks_overlapping_work(self):
        path = self.output / "training.lock"
        with operation_lock(path):
            with self.assertRaises(ValueError):
                with operation_lock(path): pass
        self.assertFalse(path.exists())

    def test_train_runs_checks_before_loading_data_and_never_auto_publishes(self):
        with patch("train.run_pipeline.load_default_env_files"), patch("train.run_pipeline.subprocess.run") as tests, patch("train.run_pipeline.generate_synthetic_dataset", return_value=self.dataset), patch("train.run_pipeline.run_offline_pipeline", return_value=result(True)) as training, patch("train.run_pipeline.publish_to_supabase") as publish, patch("builtins.print"):
            self.assertEqual(main(["train", "--source", "synthetic", "--output-dir", str(self.output)]), 0)
            tests.assert_called_once()
            training.assert_called_once()
            publish.assert_not_called()
            self.assertEqual(len(list(self.output.glob("*/artifact.json"))), 1)

    def test_failed_checks_stop_training_before_dataset_read(self):
        import subprocess
        with patch("train.run_pipeline.subprocess.run", side_effect=subprocess.CalledProcessError(1, "tests")), patch("train.run_pipeline.SupabaseRestClient.from_env") as factory, patch("builtins.print"):
            self.assertEqual(main(["train", "--output-dir", str(self.output)]), 1)
            factory.assert_not_called()
        self.assertFalse((self.output / "training.lock").exists())

    def test_project_url_never_accepts_embedded_credentials(self):
        with self.assertRaises(ValueError): project_origin("https://user:password@example.com")
        self.assertEqual(project_origin("https://example.supabase.co/rest/v1"), "https://example.supabase.co")
