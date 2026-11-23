from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).parent / "fixtures" / "story_pack")

from storyboard.codex_prompt_compiler import compile_codex_production_brief
from storyboard.codex_sync import checklist as imported_checklist
from storyboard.generation_policy import (
    framing_criterion,
    load_operational_policy,
    manifest_checklist,
    policy_block,
    surface_finish_repair_invariant,
)
from storyboard.prepro_compute import build_prompt, build_verify_checklist
from storyboard.review_checkpoint import DEFAULT_REVIEW_GATES


class SurfaceFinishTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shot = {
            "id": "beat_001", "beat_order": 1, "sequence_id": "seq_1",
            "action": "ALPHA listens quietly beside a warm practical light.",
            "character_ids": ["char_alpha"], "shot_size": "MS",
            "coverage": "single", "angle": "eye-level",
        }
        self.bundle = {
            "bible": {"characters": [{"id": "char_alpha", "name": "ALPHA"}], "locations": []},
            "sequences": {"sequences": [{"id": "seq_1", "character_ids": ["char_alpha"]}]},
            "shot_plan": {"shots": [self.shot]},
        }

    def prepro_prompt(self):
        return build_prompt(
            shot=self.shot, location=None, characters=[], style=None,
            aesthetic_clauses=[], locks=[], prompt_pb={},
        )

    def assert_narrow_rule(self, text):
        for clause in (
            "Only when an explicitly authorized surface-finish repair",
            "specified skin/material microtexture and highlight roll-off",
            "restrained natural detail", "exact facial geometry, age/complexion",
            "expression, mouth and gaze", "hair texture/curl pattern",
            "intended focus hierarchy", "established overall grade, exposure and light direction",
            "retain motivated practical brightness and illumination",
            "do not dim, relight, move lights or globally lower contrast/change grade",
            "unless separately explicitly authorized", "Never turn this into universal pore enhancement",
            "automatic retouching", "both existing neighbors", "disclose residual issues",
            "no extra image calls or verification waiver",
        ):
            self.assertIn(clause, text)

    def test_surface_repair_is_conditional_not_a_relight_or_performance_change(self):
        self.assert_narrow_rule(surface_finish_repair_invariant())
        self.assertEqual(len(DEFAULT_REVIEW_GATES), 13)

    def test_all_prompt_paths_share_rule_and_preserve_exact_current_action(self):
        invariant = surface_finish_repair_invariant()
        compiled = compile_codex_production_brief(self.bundle, self.shot, "", [])
        prepro = self.prepro_prompt()
        for prompt in (compiled["prompt"], prepro):
            self.assertIn(self.shot["action"], prompt)
            self.assertEqual(prompt.count(invariant), 1)
            self.assert_narrow_rule(prompt)
        self.assertIn(invariant, policy_block())

    def test_existing_required_framing_checks_share_rule_without_new_ids(self):
        for rows in (
            manifest_checklist(self.shot, set()),
            build_verify_checklist(self.shot, None, [], []),
            imported_checklist(self.shot),
        ):
            with self.subTest(ids=[row["id"] for row in rows]):
                framing = next(row for row in rows if row["id"] == "v_framing")
                self.assertTrue(framing["required"])
                self.assertEqual(framing["category"], "framing")
                self.assert_narrow_rule(framing["criterion"])
                self.assertFalse(any("surface_finish" in row["id"] for row in rows))

    def test_shared_fallback_preserves_existing_framing_content(self):
        expected = surface_finish_repair_invariant()
        with patch("storyboard.generation_policy.load_operational_policy", return_value={}):
            self.assertEqual(surface_finish_repair_invariant(), expected)
            self.assert_narrow_rule(framing_criterion())
            self.assert_narrow_rule(policy_block())
            self.assertTrue(framing_criterion("Keep a wide environmental view").startswith("Keep a wide environmental view; "))

    def test_policy_override_reaches_prompts_and_existing_checks_from_one_source(self):
        custom = "Only an explicitly authorized synthetic finish edit; preserve the current light."
        policy = {**load_operational_policy(), "surface_finish_repair_invariant": custom}
        with patch("storyboard.generation_policy.load_operational_policy", return_value=policy):
            self.assertIn(custom, policy_block())
            self.assertIn(custom, framing_criterion())
            self.assertIn(custom, self.prepro_prompt())
            self.assertIn(custom, next(row for row in imported_checklist(self.shot) if row["id"] == "v_framing")["criterion"])


if __name__ == "__main__":
    unittest.main()
