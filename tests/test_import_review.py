from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storyboard import prepro_store  # noqa: E402
from writing.import_review import (  # noqa: E402
    apply_import_ops,
    heuristic_suggestions,
    normalize_beats,
    review_import,
    split_cue,
)
from writing.screenplay_import import looks_like_character  # noqa: E402

PID = "midnight-run-01"


def _beat(*elements: tuple[str, str]) -> dict:
    return {"elements": [{"type": t, "text": x} for t, x in elements]}


BEATS = [
    _beat(("action", "INT. HARBOR DINER - NIGHT"), ("action", "Rain on the windows. Maya waits in the booth.")),
    _beat(("character", "MAYA"), ("dialogue", "You're late.")),
    _beat(("action", "LEO"), ("action", "traffic was a nightmare")),
    _beat(("action", "MAYA: Sit down, Leo.")),
    _beat(("character", "LEO"), ("action", "(quietly)"), ("dialogue", "I brought the keys.")),
    _beat(("action", "CUT TO:")),
    _beat(("scene", "EXT. PIER - LATER"), ("dialogue", "Gulls circle overhead as Maya walks alone.")),
]


def _text(beats: list[dict]) -> list[str]:
    return [e["text"] for b in normalize_beats(beats) for e in b["elements"]]


class ImportReviewTest(unittest.TestCase):
    def test_all_caps_action_fragments_are_not_character_cues(self) -> None:
        self.assertFalse(looks_like_character("IRIS GIVES A NOD"))
        self.assertFalse(
            looks_like_character(
                "NORA MAKES A SMALL SOUND AND EVERYONE STARTS LOOKING AT HER"
            )
        )
        self.assertTrue(looks_like_character("MAYA'S MOTHER IN LAW"))

    def test_heuristic_finds_parser_mistakes_and_leaves_correct_lines_alone(self) -> None:
        found = {(s["beat"], s["element"]): (s["op"], s["to"] or s["name"]) for s in heuristic_suggestions(normalize_beats(BEATS))}
        self.assertEqual(found, {
            (0, 0): ("retype", "scene"),
            (2, 0): ("retype", "character"),
            (2, 1): ("retype", "dialogue"),
            (3, 0): ("split_cue", "MAYA"),
            (4, 1): ("retype", "parenthetical"),
            (5, 0): ("retype", "transition"),
            (6, 1): ("retype", "action"),
        })

    def test_apply_changes_types_only_and_skips_stale_ops(self) -> None:
        suggestions = heuristic_suggestions(normalize_beats(BEATS))
        edited = json.loads(json.dumps(BEATS))
        edited[5]["elements"][0]["text"] = "SMASH CUT TO:"
        out = apply_import_ops(edited, suggestions)
        self.assertEqual((out["applied"], out["skipped"]), (6, 1))
        beats = out["beats"]
        self.assertEqual(beats[0]["elements"][0], {"type": "scene", "text": "INT. HARBOR DINER - NIGHT"})
        self.assertEqual([e["type"] for e in beats[2]["elements"]], ["character", "dialogue"])
        self.assertEqual(beats[3]["elements"], [
            {"type": "character", "text": "MAYA"}, {"type": "dialogue", "text": "Sit down, Leo."},
        ])
        self.assertEqual(beats[4]["elements"][1], {"type": "parenthetical", "text": "quietly"})
        self.assertEqual(beats[5]["elements"][0], {"type": "action", "text": "SMASH CUT TO:"})
        self.assertEqual(beats[6]["elements"][1]["type"], "action")
        words = lambda rows: " ".join(rows).replace(":", " ").replace("(", " ").replace(")", " ").split()  # noqa: E731
        self.assertEqual(words(_text(beats)), words(_text(edited)))

    def test_split_cue_keeps_words_and_rejects_non_cues(self) -> None:
        self.assertEqual(split_cue("LEO\n(beat) Fine.", "LEO"), [
            {"type": "character", "text": "LEO"},
            {"type": "parenthetical", "text": "beat"},
            {"type": "dialogue", "text": "Fine."},
        ])
        self.assertIsNone(split_cue("LEONARD walks in.", "LEO"))
        self.assertIsNone(split_cue("Maya: hi", "Maya"))
        self.assertIsNone(split_cue("MAYA:", "MAYA"))

    def test_llm_ops_are_validated_and_merged_over_heuristics(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        answer = {"analysis": "Two fixes.", "ops": [
            {"element": "6.1", "op": "retype", "to": "action", "name": "", "reason": "Narrative line."},
            {"element": "1.1", "op": "retype", "to": "character", "name": "", "reason": "Not a cue."},
            {"element": "3.0", "op": "split_cue", "name": "MAYA", "to": "", "reason": "Glued cue."},
            {"element": "6.0", "op": "split_cue", "name": "GULLS", "to": "", "reason": "Wrong."},
            {"element": "99.0", "op": "retype", "to": "scene", "name": "", "reason": "No such line."},
        ]}

        class Completions:
            @staticmethod
            def create(**kwargs):
                usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
                message = types.SimpleNamespace(content=json.dumps(answer))
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage, model="m")

        fake_openai = types.SimpleNamespace(
            OpenAI=lambda **_: types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PREPRO_", "SCRIPTBOX_"))}
        env["OPENAI_API_KEY"] = "test-key"
        with patch.object(prepro_store, "DRAFT_DIR", Path(tmp.name)), \
                patch.dict(os.environ, env, clear=True), \
                patch.dict(sys.modules, {"openai": fake_openai}):
            out = review_import(PID, BEATS)
        self.assertEqual((out["source"], out["analysis"]), ("llm", "Two fixes."))
        by_pos = {(s["beat"], s["element"]): s for s in out["suggestions"]}
        self.assertEqual(by_pos[(6, 1)]["source"], "llm")
        self.assertEqual(by_pos[(3, 0)]["source"], "llm")
        self.assertNotIn((1, 1), by_pos)
        self.assertNotIn((6, 0), by_pos)
        self.assertEqual(by_pos[(0, 0)]["source"], "heuristic")

    def test_offline_review_uses_heuristics(self) -> None:
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}):
            out = review_import(PID, BEATS)
        self.assertEqual(out["source"], "heuristic")
        self.assertIn("offline", out["llm"])
        self.assertEqual(len(out["suggestions"]), 7)

    def test_short_pdf_roundtrip_preserves_dialogue_and_parenthetical(self) -> None:
        from storyboard.prepro_compute import compute_from_draft
        from writing.pdf_export import ExportBody, build_pdf
        from writing.screenplay_import import import_pdf_bytes

        blocks = [
            {"type": "scene", "text": "INT. HARBOR DINER - NIGHT"},
            {"type": "action", "text": "Rain streaks the neon-lit glass. MAYA slides a brass key toward LEO."},
            {"type": "character", "text": "MAYA"},
            {"type": "parenthetical", "text": "(low)"},
            {"type": "dialogue", "text": "The ferry leaves at midnight."},
            {"type": "character", "text": "LEO"},
            {"type": "dialogue", "text": "Then we stop talking and walk."},
            {"type": "scene", "text": "EXT. PIER ROAD - NIGHT"},
            {"type": "action", "text": "Maya and Leo hurry toward the glowing ferry ramp."},
        ]
        pdf_bytes = build_pdf(ExportBody(title="The Midnight Run", author="Demo Writer", blocks=blocks))
        imported = import_pdf_bytes(pdf_bytes)

        dialogue_lines = [b["dialogue"] for b in imported["beats"] if b.get("dialogue")]
        parentheticals = [b["parenthetical"] for b in imported["beats"] if b.get("parenthetical")]
        self.assertEqual(
            dialogue_lines,
            ["The ferry leaves at midnight.", "Then we stop talking and walk."],
        )
        self.assertEqual(parentheticals, ["low"])

        computed = compute_from_draft({"title": imported["title"], "beats": imported["beats"]})
        shots = computed["shot_plan"]["shots"]
        dialogue_shots = [s for s in shots if s.get("beat_kind") == "dialogue"]
        self.assertEqual(len(dialogue_shots), 2)
        self.assertEqual([s.get("speaker") for s in dialogue_shots], ["MAYA", "LEO"])


if __name__ == "__main__":
    unittest.main()
