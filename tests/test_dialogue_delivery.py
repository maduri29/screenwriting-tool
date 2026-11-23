from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).parent / "fixtures" / "story_pack")

from storyboard.codex_prompt_compiler import compile_codex_production_brief
from storyboard.codex_sync import checklist as imported_checklist
from storyboard.generation_policy import (
    dialogue_delivery_invariant,
    manifest_checklist,
    policy_block,
    text_free_criterion,
)
from storyboard.prepro_compute import build_prompt, build_verify_checklist
from storyboard.prepro_store import load_playbook


class DialogueDeliveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shot = {
            "id": "beat_001", "beat_order": 1, "sequence_id": "seq_1",
            "speaker": "ALPHA", "dialogue": "Please wait.",
            "action": "ALPHA speaks to BETA.", "coverage": "two-shot",
            "character_ids": ["char_alpha", "char_beta"],
        }
        self.bundle = {
            "bible": {"characters": [
                {"id": "char_alpha", "name": "ALPHA"},
                {"id": "char_beta", "name": "BETA"},
            ], "locations": []},
            "sequences": {"sequences": [{"id": "seq_1", "character_ids": self.shot["character_ids"]}]},
            "shot_plan": {"shots": [self.shot]},
        }

    def compile(self, shot=None, semantic_plan=None):
        return compile_codex_production_brief(
            self.bundle, shot or self.shot, "", [], semantic_plan=semantic_plan or {},
        )

    @staticmethod
    def section(plan, label):
        return next(row["value"] for row in plan["sections"] if row["label"] == label)

    def assert_narrow_rule(self, text):
        self.assertIn("natural mid-line speech by default", text)
        self.assertIn("plausible phoneme variation", text)
        self.assertIn("Only an explicit current screenplay direction", text)
        self.assertIn("validated current shot plan or authorized local edit", text)
        self.assertIn("clipped line-end or just-finished delivery", text)
        self.assertIn("including near-closed tense lips", text)
        self.assertIn("Never infer this phase from punctuation, mood, a generic pause", text)
        self.assertIn("Only the scripted speaker owns the line", text)
        self.assertIn("all others listen and react with fully closed mouths", text)
        self.assertIn("off-camera speaker stays off camera", text)
        self.assertIn("A still does not prove exact elapsed speech timing", text)

    def test_default_dialogue_keeps_natural_speech_speaker_ownership_and_no_text(self):
        plan = self.compile()
        self.assertEqual(self.section(plan, "Performance"), dialogue_delivery_invariant("ALPHA"))
        self.assert_narrow_rule(self.section(plan, "Performance"))
        self.assertIn("ALPHA remains the clear dialogue focus", plan["prompt"])
        self.assertIn("Text: none", plan["prompt"])
        self.assertIn("never written in the frame", plan["prompt"])

    def test_explicit_current_delivery_survives_source_and_validated_plan_prompts(self):
        direction = "ALPHA has just finished the clipped line with near-closed tense lips; BETA listens."
        for use_plan in (False, True):
            with self.subTest(validated_plan=use_plan):
                shot = dict(self.shot, action=direction if not use_plan else "ALPHA addresses BETA.")
                semantic = {"resolved_action": direction} if use_plan else {}
                plan = self.compile(shot, semantic)
                self.assertIn(direction, self.section(plan, "Primary request"))
                self.assertIn("exact current authorized delivery instant", self.section(plan, "Primary request"))
                self.assert_narrow_rule(self.section(plan, "Performance"))
                self.assertNotIn("speaker with a natural mid-speech mouth", plan["prompt"])
                self.assertNotIn("while remaining the clear speaking focus", plan["prompt"])

    def test_pause_mood_and_punctuation_do_not_select_an_inferred_phase(self):
        shot = dict(self.shot, dialogue="Wait...", action="ALPHA pauses uneasily.")
        self.assertEqual(
            self.section(self.compile(shot), "Performance"),
            self.section(self.compile(), "Performance"),
        )
        self.assert_narrow_rule(self.section(self.compile(shot), "Performance"))

    def test_offscreen_speaker_keeps_precedence_over_delivery_shape(self):
        shot = dict(self.shot, character_ids=["char_beta"], action="BETA listens to ALPHA's phone voice.")
        plan = self.compile(shot, {
            "active_character_ids": ["char_beta"],
            "resolved_action": "ALPHA has just finished a clipped line off camera; BETA listens.",
        })
        performance = self.section(plan, "Performance")
        self.assertIn("no one in frame is speaking", performance)
        self.assertIn("closed mouths", performance)
        self.assertNotIn("natural mid-line", performance)
        self.assertIn("is heard off-screen", self.section(plan, "Primary request"))

    def test_explicit_silent_action_keeps_every_visible_mouth_closed(self):
        shot = dict(self.shot, dialogue="", speaker="", action="Nobody talks after the pause.")
        performance = self.section(self.compile(shot), "Performance")
        self.assertIn("every visible person's lips are fully closed", performance)
        self.assertIn("no teeth or speech-shaped mouth", performance)
        self.assertNotIn("just-finished delivery", performance)

    def test_source_template_and_fallback_share_the_narrow_rule(self):
        direction = "ALPHA has just finished a clipped line with near-closed tense lips."
        for prompt_pb in ({}, load_playbook("prompt_templates.json")):
            with self.subTest(template=bool(prompt_pb)):
                prompt = build_prompt(
                    shot=dict(self.shot, action=direction), location=None, characters=[],
                    style=None, aesthetic_clauses=[], locks=[], prompt_pb=prompt_pb,
                )
                self.assertIn(direction, prompt)
                self.assert_narrow_rule(prompt)
                self.assertNotIn("show the speaker mid-line", prompt)

    def test_existing_required_check_ids_share_authority_exception_across_paths(self):
        shot = dict(self.shot, action="ALPHA has just finished the line with near-closed tense lips.")
        variants = (
            manifest_checklist(shot, set()),
            build_verify_checklist(shot, None, [], []),
            imported_checklist(shot),
        )
        for checks, expected_id in zip(variants, ("v_text_free", "v_no_text", "v_text_free")):
            with self.subTest(ids=[row["id"] for row in checks]):
                text_free = next(row for row in checks if row["category"] == "text_free")
                self.assertEqual(text_free["id"], expected_id)
                self.assertTrue(text_free["required"])
                self.assert_narrow_rule(text_free["criterion"])
                self.assertIn("no dialogue text", text_free["criterion"])
                self.assertNotIn("ALPHA is visibly speaking", text_free["criterion"])
        normal = manifest_checklist(self.shot, set())
        directed = manifest_checklist(shot, set())
        self.assertEqual([row["id"] for row in normal], [row["id"] for row in directed])
        scope = next(row for row in directed if row["id"] == "v_performance_scope")
        self.assertTrue(scope["required"])
        self.assert_narrow_rule(scope["criterion"])

    def test_policy_and_missing_playbook_fallback_do_not_restore_unconditional_speaking(self):
        self.assert_narrow_rule(policy_block())
        with patch("storyboard.generation_policy.load_operational_policy", return_value={}):
            self.assert_narrow_rule(dialogue_delivery_invariant("ALPHA"))
            criterion = text_free_criterion("ALPHA")
            self.assertIn("no text of any kind", criterion)
            self.assert_narrow_rule(criterion)


if __name__ == "__main__":
    unittest.main()
