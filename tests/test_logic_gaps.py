from __future__ import annotations

import io
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).resolve().parent / "fixtures" / "story_pack")

from storyboard.codex_prompt_compiler import (  # noqa: E402
    _binding_source_locks,
    compile_codex_production_brief,
    is_unpopulated_establishing,
    resolve_active_character_ids,
)
from storyboard.generation_pipeline import _scope_checklist_to_active_cast  # noqa: E402
from storyboard.generation_policy import atomic_bytes, sha256_bytes, sha256_file  # noqa: E402
from storyboard.image_providers import continuity_still  # noqa: E402
from storyboard.prepro_compute import (  # noqa: E402
    _blocking_for,
    _physics_locks,
    attach_orphan_dialogue_cues,
    compute_from_draft,
    scene_context,
)
from storyboard.prepro_store import load_playbook  # noqa: E402
from storyboard.scene_wardrobe import suggest_costumes_for_sequence  # noqa: E402
from writing.screenplay_import import X_CHARACTER_MIN, _classify_row  # noqa: E402


def _noise_png(path: Path) -> None:
    from PIL import Image

    rng = random.Random(7)
    image = Image.new("RGB", (64, 64))
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(64 * 64)])
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())


class DialogueRecoveryTests(unittest.TestCase):
    def test_multi_word_cue_in_character_column_is_a_cue(self) -> None:
        self.assertEqual(_classify_row(X_CHARACTER_MIN + 30, "MAYA MOTHER IN LAW"), "character")

    def test_cue_glued_to_action_is_recovered(self) -> None:
        flat = [
            {"type": "action", "text": "They decide who speaks first.\n\nMAYA MOTHER IN LAW", "source_block_index": 0},
            {"type": "dialogue", "text": "Three years already.", "source_block_index": 1},
        ]
        out = attach_orphan_dialogue_cues(flat)
        self.assertEqual([e["type"] for e in out], ["action", "character", "dialogue"])
        self.assertEqual(out[0]["text"], "They decide who speaks first.")
        self.assertEqual(out[1]["text"], "MAYA MOTHER IN LAW")

    def test_speakerless_dialogue_is_kept_and_flagged(self) -> None:
        draft = {
            "beats": [
                {"scene": "INT. DINER - NIGHT"},
                {"action": "Rain on the window."},
                {"dialogue": "Somebody say something."},
            ]
        }
        shots = compute_from_draft(draft)["shot_plan"]["shots"]
        spoken = [s for s in shots if s.get("dialogue")]
        self.assertEqual(len(spoken), 1)
        self.assertTrue(spoken[0].get("speaker_unresolved"))


class SceneScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.physics = load_playbook("physics_continuity.json")
        self.continuity = load_playbook("continuity_locks.json")
        self.blocking = load_playbook("blocking.json")
        self.family_scene = scene_context(
            ["They sit at a fine dining restaurant.", "Her mother-in-law folds a napkin."],
            ["MAYA", "IRIS"],
        )

    def test_family_dinner_beat_without_keyword_gets_no_date_locks(self) -> None:
        beat = "Suddenly the table feels like a courtroom."
        ids = [lk["id"] for lk in _physics_locks(beat, self.physics, self.continuity, ["restaurant"], self.family_scene)]
        self.assertFalse([i for i in ids if i.startswith("restaurant_date")])
        self.assertIn("restaurant_family_seating", ids)
        blocking = _blocking_for(beat, self.blocking, ["restaurant", "dining"], self.family_scene)
        self.assertNotIn("two-top", blocking)

    def test_hyphenated_keyword_matches_spaced_cue(self) -> None:
        scene = scene_context(["MAYA MOTHER IN LAW"], [])
        ids = [lk["id"] for lk in _physics_locks("She waits.", self.physics, self.continuity, ["restaurant"], scene)]
        self.assertIn("restaurant_family_seating", ids)

    def test_require_cast_rule_skipped_when_cast_absent(self) -> None:
        continuity = {"locks": [{"id": "duo_lock", "rule": "r", "prompt_clause": "p", "require_cast": ["LEO"]}]}
        ids = [lk["id"] for lk in _physics_locks("x", {}, continuity, [], scene_context([], ["MAYA"]))]
        self.assertNotIn("duo_lock", ids)
        ids = [lk["id"] for lk in _physics_locks("x", {}, continuity, [], scene_context([], ["MAYA", "LEO"]))]
        self.assertIn("duo_lock", ids)


class ExpressionMatchingTests(unittest.TestCase):
    def _expressions(self, text: str) -> list[dict]:
        physics = load_playbook("physics_continuity.json")
        return [lk for lk in _physics_locks(text, physics, {}, []) if lk["kind"] == "expression"]

    def test_doors_close_is_not_tender(self) -> None:
        ids = [lk["id"] for lk in self._expressions("The elevator doors close behind him.")]
        self.assertNotIn("tender_intimate", ids)

    def test_negated_keyword_does_not_fire(self) -> None:
        physics = {"expression_keywords": [{"id": "touchy", "keywords": ["touch"], "prompt_clause": "EXPRESSION: x"}]}
        ids = [lk["id"] for lk in _physics_locks("No one touches the food.", physics, {}, [])]
        self.assertNotIn("touchy", ids)
        ids = [lk["id"] for lk in _physics_locks("She touches his sleeve.", physics, {}, [])]
        self.assertIn("touchy", ids)

    def test_conflicting_expressions_keep_the_more_specific(self) -> None:
        ids = [lk["id"] for lk in self._expressions("He raises a hand, gentle and final.")]
        self.assertIn("firm_cutoff", ids)
        self.assertNotIn("tender_intimate", ids)

    def test_criteria_are_readable(self) -> None:
        rows = [
            row for row in self._expressions("A long silence at the table.")
            if row["id"] != "beat_motivated_expression"
        ]
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn(row["id"], row["rule"])
            self.assertTrue(row["rule"].startswith("Expression"))


class DevicePhysicsTests(unittest.TestCase):
    def test_phone_torch_keeps_device_class_emitter_and_targets(self) -> None:
        physics = load_playbook("physics_continuity.json")
        locks = _physics_locks(
            "He switches on his phone torch; its beam crosses both bags.",
            physics,
            {},
            [],
        )
        lock = next(row for row in locks if row["id"] == "phone_torch_emitter")
        self.assertEqual(lock["kind"], "prop")
        self.assertIn("full-size smartphone", lock["prompt_clause"])
        self.assertIn("LED beside the rear camera module", lock["prompt_clause"])
        self.assertIn("reach every scripted target", lock["prompt_clause"])

    def test_camera_lock_binds_optical_orientation_timing_and_free_hand(self) -> None:
        physics = load_playbook("physics_continuity.json")
        locks = _physics_locks(
            "He requests a photo and raises one hand in blessing.",
            physics,
            {},
            [],
        )
        lock = next(row for row in locks if row["id"] == "camera_optics_orientation")
        self.assertEqual(lock["kind"], "prop")
        self.assertIn("rear camera lenses toward the subjects", lock["prompt_clause"])
        self.assertIn("do not show capture prematurely", lock["prompt_clause"])
        self.assertIn("gesturing hand free", lock["prompt_clause"])


class IdentitySafeFramingTests(unittest.TestCase):
    def test_single_frame_check_rejects_headless_identity_crop(self) -> None:
        from storyboard.prepro_compute import build_verify_checklist

        rows = build_verify_checklist(
            {"id": "beat_001", "action": "He reacts quietly."},
            None,
            [],
            [],
        )
        framing = next(row for row in rows if row["id"] == "v_single_frame")
        self.assertTrue(framing["required"])
        self.assertIn("decapitation-like headless body", framing["criterion"])
        self.assertIn("motivated frame-edge crop", framing["criterion"])
        self.assertIn("plausible neck/head anatomy", framing["criterion"])


class ContinuityStillTests(unittest.TestCase):
    def _bundle(self, passed: bool) -> dict:
        return {"verify": {"by_shot": {"beat_001": {"items": [{"id": "v_x", "required": True, "pass": passed}]}}}}

    def test_failed_pending_is_never_a_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _noise_png(root / "shots" / "beat_001" / "pending.png")
            self.assertIsNone(continuity_still(root, self._bundle(False), "beat_001"))

    def test_verified_pending_is_labelled_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _noise_png(root / "shots" / "beat_001" / "pending.png")
            self.assertEqual(
                continuity_still(root, self._bundle(True), "beat_001"),
                ("shots/beat_001/pending.png", "verified"),
            )

    def test_selected_is_accepted_even_if_newer_pending_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _noise_png(root / "shots" / "beat_001" / "selected.png")
            pending = root / "shots" / "beat_001" / "pending.png"
            _noise_png(pending)
            os.utime(pending, (pending.stat().st_atime, pending.stat().st_mtime + 10))
            self.assertEqual(
                continuity_still(root, self._bundle(False), "beat_001"),
                ("shots/beat_001/selected.png", "accepted"),
            )


class AtomicOutputVerificationTests(unittest.TestCase):
    def test_published_bytes_match_source_size_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shots" / "beat_001" / "selected.png"
            source = b"generated-image" * 4096

            atomic_bytes(path, source)

            self.assertEqual(path.stat().st_size, len(source))
            self.assertEqual(sha256_file(path), sha256_bytes(source))
            self.assertFalse(path.with_name(f".{path.name}.tmp").exists())


class ChecklistScopeTests(unittest.TestCase):
    def test_per_character_checks_follow_active_cast_and_photos(self) -> None:
        bundle = {
            "bible": {
                "characters": [
                    {"id": "char_maya", "name": "MAYA", "likeness_paths": ["likeness/maya.jpg"]},
                    {"id": "char_iris", "name": "IRIS", "likeness_paths": []},
                    {"id": "char_leo", "name": "LEO", "likeness_paths": ["likeness/leo.jpg"]},
                ]
            }
        }
        checklist = [
            {"id": "v_like_MAYA", "required": True},
            {"id": "v_like_IRIS", "required": True},
            {"id": "v_like_LEO", "required": True},
            {"id": "v_wardrobe_char_leo", "required": True},
            {"id": "v_wardrobe_char_maya", "required": True},
            {"id": "v_single_frame", "required": True},
        ]
        kept = [row["id"] for row in _scope_checklist_to_active_cast(checklist, bundle, ["char_maya", "char_iris"])]
        self.assertEqual(kept, ["v_like_MAYA", "v_wardrobe_char_maya", "v_single_frame"])


class WardrobeDistinctTests(unittest.TestCase):
    def test_same_generic_suggestion_is_differentiated(self) -> None:
        seq = {"id": "seq_1_diner_night", "tod": "NIGHT", "scene_heading": "INT. RESTAURANT - NIGHT"}
        cast = [
            {"id": "char_maya", "name": "MAYA", "gender": "female"},
            {"id": "char_iris", "name": "IRIS", "gender": "female"},
        ]
        out = suggest_costumes_for_sequence(seq, cast, {"canonical_name": "RESTAURANT", "space_tags": ["restaurant"]})
        self.assertNotEqual(out["char_maya"], out["char_iris"])


class EstablishingAndPromptTests(unittest.TestCase):
    def test_empty_establishing_beat_has_no_cast(self) -> None:
        shot = {"id": "beat_001", "coverage": "establishing", "action": "Monitors dim across the empty floor.",
                "character_ids": ["char_maya"]}
        bundle = {"bible": {"characters": [{"id": "char_maya", "name": "MAYA"}]}, "shot_plan": {"shots": [shot]}}
        self.assertTrue(is_unpopulated_establishing(shot))
        self.assertEqual(resolve_active_character_ids(bundle, shot), [])
        shot["action"] = "Employees trickle out past the lobby."
        self.assertFalse(is_unpopulated_establishing(shot))

    def test_wardrobe_lock_header_keeps_its_body(self) -> None:
        prompt = "WARDROBE LOCK (scene group):\nMAYA: navy kurta\nEXPRESSION LOCK: calm"
        characters = {"char_maya": {"id": "char_maya", "name": "MAYA"}}
        rows = _binding_source_locks(prompt, ["char_maya"], characters)
        self.assertIn("WARDROBE LOCK (scene group): MAYA: navy kurta", rows)

    def test_custom_look_name_not_internal_id(self) -> None:
        shot = {"id": "beat_001", "action": "Rain on the window.", "sequence_id": "seq_1", "character_ids": []}
        bundle = {
            "aesthetic": {
                "style_template_id": "custom_mood-noir",
                "custom": {"id": "custom_mood-noir", "name": "Rain noir", "prompt_clauses": ["wet neon"]},
            },
            "shot_plan": {"shots": [shot]},
            "sequences": {"sequences": [{"id": "seq_1"}]},
        }
        prompt = compile_codex_production_brief(bundle, shot, "", [])["prompt"]
        self.assertNotIn("custom_mood-noir", prompt)
        self.assertIn("Rain noir", prompt)


if __name__ == "__main__":
    unittest.main()
