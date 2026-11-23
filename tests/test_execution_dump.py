import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from storyboard import execution_dump
from storyboard.image_providers import (
    generate_with_fallback,
    is_stub_image_bytes,
    provider_fallback_chain,
    vision_verify_with_receipt,
)
from storyboard.llm_storyboard_planner import plan_storyboard_beat


class ExecutionDumpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def env(self, **extra):
        return mock.patch.dict(os.environ, {"SCRIPTBOX_EXECUTION_DUMPS_DIR": str(self.root), **extra})

    def test_disabled_writes_nothing(self):
        with self.env(SCRIPTBOX_EXECUTION_DUMPS=""):
            stage = execution_dump.begin_stage("midnight-run", "compute")
            stage.input(draft={"title": "The Midnight Run"})
            self.assertIsNone(stage.file("source.pdf", b"%PDF"))
        self.assertFalse(stage)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_every_stage_has_input_and_output_and_files_are_referenced(self):
        with self.env(SCRIPTBOX_EXECUTION_DUMPS="1"):
            stage = execution_dump.begin_stage("midnight-run", "import_pdf", new_run=True)
            stage.input(pdf=stage.file("source.pdf", b"%PDF"))
            stage.output(import_result={"title": "The Midnight Run"})
            beat = execution_dump.begin_stage("midnight-run", "beat_001")
            attempt = beat.child("attempt_01")
            attempt.input(references=[{"role": "likeness", "bytes": b"abc"}])
            attempt.input(final_prompt=attempt.file("final_prompt.txt", "Beat 1"))
        run_dir = self.root / "midnight-run" / (self.root / "midnight-run" / "ACTIVE_RUN").read_text()
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual([s["dir"] for s in manifest["steps"]], ["001_import_pdf", "002_beat_001"])
        imported = json.loads((run_dir / "001_import_pdf" / "input.json").read_text())
        self.assertEqual((run_dir / "001_import_pdf" / imported["pdf"]).read_bytes(), b"%PDF")
        self.assertTrue((run_dir / "001_import_pdf" / "output.json").is_file())
        attempt_input = json.loads((run_dir / "002_beat_001" / "attempt_01" / "input.json").read_text())
        self.assertEqual(attempt_input["references"][0]["bytes"]["omitted_bytes"], 3)
        self.assertEqual(attempt_input["final_prompt"], "files/final_prompt.txt")
        self.assertFalse((run_dir / "002_beat_001" / "output.json").exists())

    def test_bundle_changes_lists_only_changed_sections(self):
        changes = execution_dump.bundle_changes({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4})
        self.assertEqual(changes["changed_keys"], ["b", "c"])
        self.assertEqual(changes["changed_sections"], {"b": 3, "c": 4})


class OfflineModeTests(unittest.TestCase):
    def offline(self):
        return mock.patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1", "OPENAI_API_KEY": "sk-should-not-be-used"})

    def test_images_render_locally_and_are_not_stubs(self):
        with self.offline():
            self.assertEqual(provider_fallback_chain("openai"), ["offline"])
            img, used, errors = generate_with_fallback("Beat 1: The Midnight Run opens.", preferred="openai")
        self.assertEqual((used, errors), ("offline", []))
        self.assertTrue(img.startswith(b"\x89PNG"))
        self.assertFalse(is_stub_image_bytes(img))

    def test_verifier_and_planner_skip_model_calls(self):
        checklist = [{"id": "v_location", "category": "location", "criterion": "Diner", "required": True}]
        with self.offline(), mock.patch("openai.OpenAI", side_effect=AssertionError("network")):
            results, meta = vision_verify_with_receipt(checklist, "prompt", b"png")
            with tempfile.TemporaryDirectory() as tmp, mock.patch(
                "storyboard.prepro_store.assets_dir", return_value=Path(tmp)
            ):
                planned = plan_storyboard_beat("midnight-run", {}, {"id": "beat_001"}, "prompt")
        self.assertEqual(meta["status"], "offline")
        self.assertIs(results[0]["pass"], False)
        self.assertEqual(planned["status"], "offline")


if __name__ == "__main__":
    unittest.main()
