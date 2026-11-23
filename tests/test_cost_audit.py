from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from storyboard.cost_audit import audit_scope, build_report, finish_run, record_call, start_run


class CostAuditTests(unittest.TestCase):
    def test_exact_chat_and_image_usage_are_aggregated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "storyboard.prepro_store.DRAFT_DIR", Path(tmp)
        ):
            project_id = "audit-demo"
            run_id = start_run(project_id, {"label": "test"})["run_id"]
            with audit_scope(
                project_id=project_id,
                run_id=run_id,
                beat_id="beat_001",
                beat_order=1,
                attempt=0,
                operation="semantic_planner",
            ):
                record_call(
                    provider="openai",
                    endpoint="chat.completions",
                    model="gpt-4o-mini",
                    status="completed",
                    usage={
                        "prompt_tokens": 1000,
                        "completion_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                    request={"response_format": "json_schema"},
                )
            with audit_scope(
                project_id=project_id,
                run_id=run_id,
                beat_id="beat_001",
                beat_order=1,
                attempt=1,
                operation="image_generation",
            ):
                record_call(
                    provider="openai",
                    endpoint="images.edit",
                    model="gpt-image-1",
                    status="completed",
                    usage={
                        "input_tokens": 300,
                        "input_tokens_details": {"text_tokens": 100, "image_tokens": 200},
                        "output_tokens": 6208,
                        "output_tokens_details": {"image_tokens": 6208},
                    },
                    request={"quality": "high", "size": "1536x1024", "reference_count": 1},
                )
            report = finish_run(project_id, run_id)

            self.assertEqual(report["totals"]["calls"], 2)
            self.assertTrue(report["totals"]["is_fully_exact"])
            self.assertAlmostEqual(report["totals"]["exact_usd"], 0.25103, places=8)
            self.assertEqual(report["by_operation"]["image_generation"]["calls"], 1)
            self.assertTrue(Path(report["report_path"]).is_file())
            self.assertEqual(build_report(project_id, run_id)["run"]["status"], "completed")

    def test_missing_image_usage_is_explicitly_estimated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "storyboard.prepro_store.DRAFT_DIR", Path(tmp)
        ):
            project_id = "audit-estimate"
            run_id = start_run(project_id)["run_id"]
            with audit_scope(project_id=project_id, run_id=run_id, operation="image_generation"):
                record_call(
                    provider="openai",
                    endpoint="images.generate",
                    model="gpt-image-1",
                    status="completed",
                    request={"quality": "high", "size": "1536x1024"},
                )
            report = build_report(project_id, run_id)
            self.assertFalse(report["totals"]["is_fully_exact"])
            self.assertEqual(report["totals"]["exact_usd"], 0)
            self.assertEqual(report["totals"]["estimated_usd"], 0.25)
            self.assertEqual(
                report["events"][0]["cost"]["basis"],
                "output_only_catalog_estimate",
            )


if __name__ == "__main__":
    unittest.main()
