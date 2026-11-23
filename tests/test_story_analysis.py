from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storyboard import prepro_store  # noqa: E402
from storyboard.prepro_compute import _scene_scope_ok, compute_from_draft, scene_context  # noqa: E402
from storyboard.prepro_store import active_project, load_base_playbook, load_playbook  # noqa: E402
from storyboard.story_analysis import (  # noqa: E402
    ensure_story_pack,
    extract_story_facts,
    heuristic_bible,
    heuristic_staging,
    heuristic_timeline,
    merge_bible,
    merge_timeline,
    normalize_staging,
    story_review,
)

PID = "midnight-run-01"


def _block(**fields: str) -> dict[str, str]:
    return {k: fields.get(k, "") for k in ("scene", "action", "character", "parenthetical", "dialogue", "transition")}


DRAFT = {
    "title": "The Midnight Run",
    "beats": [
        _block(scene="INT. HARBOR DINER - NIGHT"),
        _block(action="Rain on the windows. MAYA slides into the booth across the table from LEO. She pushes a menu toward him. BANG. SLAM."),
        _block(character="MAYA"),
        _block(dialogue="You kept the table."),
        _block(character="LEO"),
        _block(dialogue="I always keep the table."),
        _block(action="Leo turns the menu over. He does not read it."),
        _block(scene="EXT. PIER ROAD - NIGHT"),
        _block(action="Maya and Leo walk to her car under the sodium lamps."),
        _block(scene="INT. MAYA'S CAR - NIGHT"),
        _block(action="MAYA drives. IRIS sits beside her, silent. Iris watches the road."),
        _block(character="IRIS"),
        _block(dialogue="Left at the lights."),
    ],
}


class StoryAnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_base_playbook("story_analysis.json")
        self.facts = extract_story_facts(DRAFT, self.config)

    def test_facts_read_scenes_cast_and_capitalised_names(self) -> None:
        scenes = self.facts["scenes"]
        self.assertEqual([s["index"] for s in scenes], [1, 2, 3])
        self.assertEqual(scenes[0]["cast"], ["MAYA", "LEO"])
        self.assertEqual(scenes[2]["cast"], ["MAYA", "IRIS"])
        names = {c["name"] for c in self.facts["characters"]}
        self.assertEqual(names, {"MAYA", "LEO", "IRIS"})
        self.assertEqual({p["key"] for p in self.facts["places"]}, {"HARBOR DINER", "PIER ROAD", "MAYA'S CAR"})

    def test_bible_tags_places_and_guesses_gender_from_pronouns(self) -> None:
        bible = heuristic_bible(self.facts, self.config)
        tags = {loc["key"]: loc["space_tags"] for loc in bible["locations"]}
        self.assertIn("street", tags["PIER ROAD"])
        self.assertIn("exterior", tags["PIER ROAD"])
        self.assertIn("car", tags["MAYA'S CAR"])
        self.assertIn("interior", tags["HARBOR DINER"])
        genders = {c["name"]: c["gender"] for c in bible["characters"]}
        self.assertEqual(genders, {"MAYA": "female", "LEO": "male", "IRIS": "unknown"})

    def test_staging_puts_first_speaker_left_and_finds_the_driver(self) -> None:
        bible = heuristic_bible(self.facts, self.config)
        locations = {loc["key"]: loc for loc in bible["locations"]}
        diner = heuristic_staging(self.facts["scenes"][0], locations["HARBOR DINER"], ["MAYA", "LEO"], self.config)
        self.assertEqual(diner["situation"], "table")
        self.assertEqual([(p["name"], p["side"]) for p in diner["positions"]], [("MAYA", "left"), ("LEO", "right")])
        car = heuristic_staging(self.facts["scenes"][2], locations["MAYA'S CAR"], ["MAYA", "IRIS"], self.config)
        self.assertEqual(car["situation"], "vehicle")
        self.assertEqual(car["positions"][0], {"name": "MAYA", "side": "center", "posture": "driving", "facing": "the road"})

    def test_llm_bible_merges_places_and_is_limited_to_known_names(self) -> None:
        heuristic = heuristic_bible(self.facts, self.config)
        llm = {
            "locations": [
                {"key": "PIER ROAD", "canonical": "Harbor Pier", "space_tags": ["street", "waterfront"], "visual_desc": "Wet pier road.",
                 "layout": "Water on the left, warehouses on the right, lamps every ten metres."},
                {"key": "NOWHERE", "canonical": "X", "space_tags": [], "visual_desc": ""},
            ],
            "characters": [
                {"name": "IRIS", "is_character": True, "gender": "female", "relationships": "Maya's younger sister"},
                {"name": "LEO", "is_character": False, "gender": "unknown"},
            ],
            "crowd_words": ["Regulars"],
        }
        bible = merge_bible(heuristic, llm, self.facts)
        pier = next(loc for loc in bible["locations"] if loc["key"] == "PIER ROAD")
        self.assertEqual(pier["canonical"], "HARBOR PIER")
        self.assertEqual(pier["space_tags"], ["street", "waterfront", "exterior"])
        genders = {c["name"]: c["gender"] for c in bible["characters"]}
        self.assertEqual(genders["IRIS"], "female")
        self.assertIn("LEO", genders)
        self.assertEqual(bible["crowd_words"], ["regulars"])
        self.assertIn("warehouses on the right", pier["layout"])
        iris = next(c for c in bible["characters"] if c["name"] == "IRIS")
        self.assertEqual(iris["relationships"], "Maya's younger sister")

    def test_llm_staging_rejects_unknown_names(self) -> None:
        raw = {
            "situation": "booth", "staging": "They sit across the booth.", "camera": "", "fixed_props": [],
            "mood": [], "performances": [], "crowd_words": [],
            "positions": [{"name": "STRANGER", "side": "left", "posture": "seated", "facing": "MAYA"}],
        }
        self.assertIsNone(normalize_staging(raw, ["MAYA", "LEO"]))

    def test_moves_need_a_cue_from_the_action_lines(self) -> None:
        pos = [{"name": "MAYA", "side": "left", "posture": "standing", "facing": "LEO"}]
        raw = {
            "situation": "booth", "staging": "They sit across the booth.", "camera": "", "fixed_props": [],
            "mood": [], "performances": [], "crowd_words": [], "positions": pos,
            "moves": [
                {"cue": "Leo turns the menu over", "positions": pos, "blocking": "Maya stands at the end of the booth."},
                {"cue": "Maya leaves in a taxi", "positions": pos, "blocking": "Invented."},
                {"cue": "MAYA slides into the booth", "positions": pos, "blocking": "Maya sits."},
            ],
        }
        staging = normalize_staging(raw, ["MAYA", "LEO"], self.facts["scenes"][0])
        self.assertEqual([m["cue"] for m in staging["moves"]], ["MAYA slides into the booth", "Leo turns the menu over"])

    def test_aliases_merge_only_names_that_never_talk_to_each_other(self) -> None:
        heuristic = heuristic_bible(self.facts, self.config)
        llm = {"characters": [
            {"name": "MAYA", "is_character": True, "gender": "female", "aliases": ["IRIS", "LEO", "NOBODY"],
             "age_range": "early 30s", "look": "rain jacket", "physical_notes": "", "tier": "principal", "relationships": ""},
        ], "locations": [], "crowd_words": [], "props": [
            {"name": "Maya's car", "description": "A dented grey hatchback.", "scene_indexes": [2, 3, 99]},
        ], "world": {"era": "present day", "style_template_id": "not-a-style"}}
        bible = merge_bible(heuristic, llm, self.facts)
        self.assertEqual(bible["aliases"], {"IRIS": "MAYA"})
        self.assertNotIn("IRIS", {c["name"] for c in bible["characters"]})
        self.assertEqual(bible["props"][0]["scene_indexes"], [2, 3])
        self.assertEqual(bible["world"], {"era": "present day"})
        maya = next(c for c in bible["characters"] if c["name"] == "MAYA")
        self.assertEqual((maya["age_range"], maya["tier"]), ("early 30s", "principal"))

    def test_timeline_resolves_relative_times_and_keeps_heading_types(self) -> None:
        draft = {"beats": [
            _block(scene="INT. HARBOR DINER - NIGHT"), _block(action="MAYA waits."),
            _block(scene="EXT. PIER ROAD - CONTINUOUS"), _block(action="MAYA runs."),
            _block(scene="INT. HARBOR DINER - DAY (FLASHBACK)"), _block(action="MAYA laughs."),
        ]}
        facts = extract_story_facts(draft, self.config)
        timeline = heuristic_timeline(facts)
        self.assertEqual([s["tod"] for s in timeline["scenes"]], ["NIGHT", "NIGHT", "DAY"])
        self.assertEqual(timeline["scenes"][2]["scene_type"], "flashback")
        merged = merge_timeline(timeline, {"story_days": [{"label": "Night 1", "note": "", "scene_indexes": [1, 2, 7]}],
                                           "scenes": [{"scene_index": 3, "tod": "DAY", "scene_type": "present", "weather": "", "time_note": ""},
                                                      {"scene_index": 2, "tod": "DAWN", "scene_type": "present", "weather": "fog", "time_note": ""}]}, facts)
        self.assertEqual(merged["story_days"], [{"label": "Night 1", "note": "", "scene_indexes": [1, 2]}])
        self.assertEqual(merged["scenes"][2]["scene_type"], "flashback")
        self.assertEqual((merged["scenes"][1]["tod"], merged["scenes"][1]["weather"]), ("DAWN", "fog"))

    def test_cue_window_scopes_rules_to_part_of_a_scene(self) -> None:
        scene = scene_context(["a"], [], 1)
        opening = {"scene_indexes": [1], "until_cue": "turns the menu"}
        moved = {"scene_indexes": [1], "after_cue": "turns the menu"}
        before = {**scene, "so_far": "maya sits. you kept the table."}
        after = {**scene, "so_far": "maya sits. you kept the table. leo turns the menu over."}
        self.assertEqual((_scene_scope_ok(opening, before), _scene_scope_ok(moved, before)), (True, False))
        self.assertEqual((_scene_scope_ok(opening, after), _scene_scope_ok(moved, after)), (False, True))
        self.assertEqual((_scene_scope_ok(opening, scene), _scene_scope_ok(moved, scene)), (True, False))


class StoryPackLayersTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        env = {k: v for k, v in os.environ.items() if k != "SCRIPTBOX_STORY_PACK_DIR"}
        env["SCRIPTBOX_OFFLINE"] = "1"
        self.patches = [
            patch.object(prepro_store, "DRAFT_DIR", Path(self.tmp.name)),
            patch.dict(os.environ, env, clear=True),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_generated_pack_drives_scene_staging_in_compute(self) -> None:
        with active_project(PID):
            meta = ensure_story_pack(PID, DRAFT)
            self.assertEqual(meta["bible_source"], "heuristic")
            computed = compute_from_draft(DRAFT)
        shots = computed["shot_plan"]["shots"]
        seqs = {s["id"]: s for s in computed["sequences"]["sequences"]}
        diner = [s for s in shots if seqs[s["sequence_id"]]["scene_index"] == 1]
        car = [s for s in shots if seqs[s["sequence_id"]]["scene_index"] == 3]
        self.assertTrue(all(s["blocking"].startswith("SCENE STAGING") for s in diner))
        self.assertIn("MAYA frame-left, LEO frame-right", diner[0]["blocking"])
        self.assertTrue(all("scene_001_stage" in s["continuity_lock_ids"] for s in diner))
        self.assertIn("MAYA at the wheel", car[0]["blocking"])
        self.assertEqual(seqs[car[0]["sequence_id"]]["ie"], "INT")

    def test_manual_pack_wins_and_no_project_means_no_story_pack(self) -> None:
        with active_project(PID):
            ensure_story_pack(PID, DRAFT)
            manual = Path(self.tmp.name) / PID / "story_pack" / "blocking.json"
            manual.write_text(json.dumps({"templates": [{"id": "default", "keywords": [], "text": "hand staging"}]}), encoding="utf-8")
            self.assertEqual(load_playbook("blocking.json")["templates"][0]["text"], "hand staging")
            self.assertEqual(prepro_store.playbook_sources("blocking.json"), ["base", "generated", "manual"])
        self.assertFalse(any(t.get("scene_wide") for t in load_playbook("blocking.json")["templates"]))

    def test_llm_staging_becomes_scene_rules(self) -> None:
        from storyboard import story_analysis

        def fake_chat(project_id, kind, request, schema):
            if kind == "story_bible":
                return {"status": "completed", "parsed": {"locations": [], "characters": [], "crowd_words": ["regulars"]}}
            if kind != "scene_staging" or request["payload"]["scene_index"] != 1:
                return {"status": "error", "error": "skip"}
            return {"status": "completed", "parsed": {
                "situation": "booth by the window",
                "positions": [
                    {"name": "LEO", "side": "left", "posture": "seated", "facing": "MAYA"},
                    {"name": "MAYA", "side": "right", "posture": "seated", "facing": "LEO"},
                ],
                "staging": "Leo holds the window side of the booth; Maya faces him.",
                "moves": [{
                    "cue": "Leo turns the menu over",
                    "positions": [
                        {"name": "LEO", "side": "left", "posture": "seated", "facing": "the menu"},
                        {"name": "MAYA", "side": "center", "posture": "standing", "facing": "LEO"},
                    ],
                    "blocking": "Maya stands at the head of the table, looming over Leo.",
                }],
                "camera": "master from the aisle",
                "fixed_props": ["two coffee cups", "closed menu"],
                "mood": ["neon rain light through the window"],
                "performances": [{"name": "LEO", "note": "guarded, avoids eye contact"}],
                "crowd_words": [],
            }}

        with patch.object(story_analysis, "story_llm_status", return_value=(True, "enabled")), \
                patch.object(story_analysis, "story_llm_model", return_value="test-model"), \
                patch.object(story_analysis, "_chat_json", side_effect=fake_chat), active_project(PID):
            meta = ensure_story_pack(PID, DRAFT)
            blocking = load_playbook("blocking.json")["templates"]
            locks = load_playbook("continuity_locks.json")["locks"]
            packs = load_playbook("cinematic_aesthetic.json")["packs"]
            crowd = load_playbook("beat_rules.json")["extra_crowd_keywords"]
            computed = compute_from_draft(DRAFT)
        self.assertEqual(meta["scenes_staged_by_llm"], 1)
        self.assertTrue(meta["audit_run_id"].startswith("run_"))
        seqs = {s["id"]: s for s in computed["sequences"]["sequences"]}
        diner = [s for s in computed["shot_plan"]["shots"] if seqs[s["sequence_id"]]["scene_index"] == 1]
        self.assertIn("until “Leo turns the menu over”", diner[0]["blocking"])
        self.assertIn("scene_001_stage", diner[0]["continuity_lock_ids"])
        self.assertIn("Maya stands at the head of the table", diner[-1]["blocking"])
        self.assertIn("scene_001_stage_move01", diner[-1]["continuity_lock_ids"])
        self.assertNotIn("scene_001_stage", diner[-1]["continuity_lock_ids"])
        move_lock = next(lk for lk in locks if lk["id"] == "scene_001_stage_move01")
        self.assertIn("until the script moves someone", move_lock["prompt_clause"])
        scene1 = next(t for t in blocking if t["id"] == "scene_001_staging")
        self.assertIn("Camera: master from the aisle.", scene1["text"])
        self.assertIn("Performance: LEO — guarded", scene1["text"])
        self.assertEqual(scene1["source"], "llm")
        stage = next(lk for lk in locks if lk["id"] == "scene_001_stage")
        self.assertIn("LEO frame-left, MAYA frame-right", stage["prompt_clause"])
        self.assertTrue(any(lk["id"] == "scene_001_props" for lk in locks))
        self.assertEqual(packs[0]["id"], "scene_001_mood")
        self.assertIn("regulars", crowd)
        self.assertEqual(next(t for t in blocking if t["id"] == "scene_003_staging")["source"], "heuristic")

    def test_unchanged_script_reuses_the_pack(self) -> None:
        with active_project(PID):
            first = ensure_story_pack(PID, DRAFT)
            second = ensure_story_pack(PID, DRAFT)
            self.assertEqual(first["created_at"], second["created_at"])
            edited = {**DRAFT, "beats": [*DRAFT["beats"], {"scene": "INT. HARBOR DINER - DAY"}]}
            third = ensure_story_pack(PID, edited)
        self.assertNotEqual(first["input_sha256"], third["input_sha256"])

    def test_llm_calls_are_audited_from_worker_threads(self) -> None:
        import types

        from storyboard import cost_audit, story_analysis

        seen: list[dict] = []
        original = cost_audit.record_call

        def spy(**kwargs):
            seen.append(cost_audit.current_context())
            return original(**kwargs)

        def create(**kwargs):
            name = kwargs["response_format"]["json_schema"]["name"]
            payload = json.loads(kwargs["messages"][1]["content"])
            if name == "story_bible":
                body = {"analysis": "Two leads.", "locations": [], "characters": [], "crowd_words": []}
            elif name == "story_timeline":
                body = {"analysis": "One night.", "story_days": [], "scenes": []}
            elif name == "scene_beat_plan":
                body = {"analysis": "Cover it.", "axis": "", "shots": []}
            elif name == "story_review":
                body = {"analysis": "Consistent.", "issues": []}
            else:
                cast = payload["cast"]
                body = {
                    "analysis": "Walk the scene.", "situation": "talk", "staging": "They face each other.", "moves": [],
                    "positions": [{"name": c["name"], "side": "left", "posture": "standing", "facing": "camera"} for c in cast],
                    "camera": "", "fixed_props": [], "mood": [], "performances": [], "crowd_words": [],
                }
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(body)))],
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )

        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        fake_openai = types.SimpleNamespace(OpenAI=lambda api_key: client)
        with patch.dict(sys.modules, {"openai": fake_openai}), \
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
                patch.object(story_analysis, "story_llm_status", return_value=(True, "enabled")), \
                patch.object(story_analysis, "story_llm_model", return_value="test-model"), \
                patch.object(cost_audit, "record_call", side_effect=spy), active_project(PID):
            meta = ensure_story_pack(PID, DRAFT)
        # bible + timeline + (staging + beat plan) per scene + review
        self.assertEqual(len(seen), 9)
        self.assertTrue(all(ctx.get("run_id") == meta["audit_run_id"] for ctx in seen))
        self.assertTrue(all(ctx.get("operation") == "story_analysis" for ctx in seen))
        self.assertEqual(meta["audit_totals"]["calls"], 9)
        self.assertEqual(meta["review"], {"source": "llm", "issues": 0, "by_severity": {}})
        self.assertEqual(meta["scenes_staged_by_llm"], 3)

    def test_full_llm_plan_drives_compute_prompts_and_checklists(self) -> None:
        from storyboard import story_analysis
        from storyboard.llm_storyboard_planner import _story_plan_context
        from storyboard.prepro_compute import rebuild_shot_prompt
        from storyboard.wardrobe import _planner_context

        people = {"MAYA": "early 30s", "LEO": "late 30s", "IRIS": "teenager"}
        responses = {
            "story_bible": {
                "analysis": "Noir two-hander.",
                "world": {"era": "present day", "region": "a harbor town", "culture": "", "genre": "noir", "tone": "tense",
                          "dialogue_language": "English", "production_design": "salt-worn diner, old cars",
                          "style_template_id": "rockstar", "style_reason": "cool desaturated noir"},
                "locations": [],
                "characters": [{"name": n, "is_character": True, "gender": "unknown", "relationships": "", "age_range": a,
                                "look": "rain jacket" if n == "MAYA" else "", "physical_notes": "", "tier": "principal",
                                "aliases": []} for n, a in people.items()],
                "props": [{"name": "Maya's car", "description": "A dented grey hatchback.", "scene_indexes": [2, 3]}],
                "crowd_words": [],
            },
            "story_timeline": {
                "analysis": "One night.",
                "story_days": [{"label": "Night 1", "note": "", "scene_indexes": [1, 2, 3]}],
                "scenes": [{"scene_index": 1, "tod": "NIGHT", "scene_type": "present", "weather": "rain", "time_note": ""},
                           {"scene_index": 2, "tod": "NIGHT", "scene_type": "flashback", "weather": "", "time_note": ""}],
            },
            "story_review": {"analysis": "One flip.", "issues": [
                {"scene_index": 1, "beat": "b8", "severity": "warning", "kind": "staging", "message": "Leo changes sides."},
                {"scene_index": 9, "beat": "", "severity": "error", "kind": "other", "message": "No such scene."},
            ]},
        }
        staging = {
            "analysis": "Maya corners Leo.", "summary": "Maya corners Leo at the diner", "situation": "booth",
            "positions": [{"name": "MAYA", "side": "left", "posture": "seated", "facing": "LEO"},
                          {"name": "LEO", "side": "right", "posture": "seated", "facing": "MAYA"}],
            "staging": "They face each other across the booth.", "moves": [],
            "beats": [
                {"beat": "b3", "on_screen": ["MAYA"], "off_screen": [], "addressee": "LEO", "background": ""},
                {"beat": "b5", "on_screen": [], "off_screen": [], "addressee": "", "background": ""},
                {"beat": "b6", "on_screen": [], "off_screen": [], "addressee": "LEO", "background": ""},
                {"beat": "b8", "on_screen": ["LEO"], "off_screen": ["MAYA"], "addressee": "", "background": "a waiter clears a table"},
                {"beat": "b99", "on_screen": ["MAYA"], "off_screen": [], "addressee": "", "background": ""},
            ],
            "state_changes": [{"beat": "b8", "subject": "menu", "state": "turned face down"}],
            "background": {"people": "few", "description": "two regulars at the counter"},
            "breakdown": {"props": ["menu"], "vehicles": [], "extras": "2 regulars", "stunts_fx": ["rain on windows"], "makeup_hair": []},
            "camera": "", "fixed_props": [], "mood": [], "performances": [], "crowd_words": [],
        }
        beat_plan = {"analysis": "Insert on the menu.", "axis": "Line runs across the booth; camera stays on the aisle side.", "shots": [
            {"beat": "b8", "shot_size": "INSERT", "angle": "high angle", "coverage": "insert", "movement": "static",
             "lens_mm": 85, "composition": "Menu fills the frame, Leo's hands at the edges.", "reason": "The gesture is the beat.",
             "performances": [{"name": "LEO", "expression": "guarded", "posture": "seated", "eyeline": "the menu",
                               "hands": "both hands flip the menu"}],
             "must_show": ["menu face down"], "must_not_show": ["IRIS"]},
            {"beat": "b1", "shot_size": "HUGE", "angle": "eye-level", "coverage": "master", "movement": "static",
             "lens_mm": 5000, "composition": "", "reason": "", "performances": [], "must_show": [], "must_not_show": []},
        ]}

        def fake_chat(project_id, kind, request, schema):
            if kind in responses:
                return {"status": "completed", "parsed": responses[kind]}
            if request["payload"]["scene_index"] != 1:
                return {"status": "error", "error": "skip"}
            return {"status": "completed", "parsed": staging if kind == "scene_staging" else beat_plan}

        with patch.object(story_analysis, "story_llm_status", return_value=(True, "enabled")), \
                patch.object(story_analysis, "story_llm_model", return_value="test-model"), \
                patch.object(story_analysis, "_chat_json", side_effect=fake_chat), active_project(PID):
            meta = ensure_story_pack(PID, DRAFT)
            computed = compute_from_draft(DRAFT)
            shots = computed["shot_plan"]["shots"]
            by_action = {s["action"] or s["dialogue"]: s for s in shots}
            menu = by_action["Leo turns the menu over."]
            rebuilt = rebuild_shot_prompt(json.loads(json.dumps(computed)), menu["id"])
            edited = json.loads(json.dumps(computed))
            next(s for s in edited["shot_plan"]["shots"] if s["id"] == menu["id"])["action"] = "Leo tears the menu."
            edited = rebuild_shot_prompt(edited, menu["id"])

        self.assertEqual((meta["timeline_source"], meta["scenes_with_beat_plan"]), ("llm", 1))
        self.assertEqual(meta["review"]["issues"], 1)
        review = json.loads((Path(self.tmp.name) / PID / "story_pack" / "generated" / "review.json").read_text())
        self.assertEqual(review["issues"][0]["beat"], "b8")
        exposed = story_review(PID)
        self.assertEqual((exposed["source"], exposed["analysis"], exposed["meta"]["scenes_with_beat_plan"]), ("llm", "One flip.", 1))
        self.assertEqual(exposed["issues"][0]["heading"], "INT. HARBOR DINER - NIGHT")

        chars = {c["name"]: c for c in computed["bible"]["characters"]}
        seqs = {s["id"]: s for s in computed["sequences"]["sequences"]}
        diner = seqs[menu["sequence_id"]]
        self.assertEqual((diner["scene_summary"], diner["scene_summary_status"]), ("Maya corners Leo at the diner", "story_pack"))
        self.assertEqual((diner["story_day"], diner["weather"]), ("Night 1", "rain"))
        self.assertEqual(computed["aesthetic"]["style_template_id"], "rockstar")
        self.assertEqual(chars["MAYA"]["script_desc"], "early 30s; rain jacket")

        self.assertEqual(by_action["She pushes a menu toward him."]["character_ids"], [chars["MAYA"]["id"]])
        self.assertEqual(by_action["SLAM."]["character_ids"], [])
        self.assertIn(chars["LEO"]["id"], by_action["You kept the table."]["character_ids"])
        self.assertEqual(by_action["She pushes a menu toward him."]["addressee"], "LEO")
        self.assertEqual((menu["shot_size"], menu["angle"], menu["lens_mm"]), ("INSERT", "high angle", 85))
        self.assertEqual(by_action["Rain on the windows."]["lens_mm"] < 300, True)
        self.assertTrue(menu["blocking"].endswith("Background: a waiter clears a table."))
        self.assertIn(f"{menu['id']}_expression", menu["continuity_lock_ids"])
        state_id = "scene_001_state_01"
        self.assertIn(state_id, menu["continuity_lock_ids"])
        self.assertIn(state_id, by_action["He does not read it."]["continuity_lock_ids"])
        self.assertNotIn(state_id, by_action["I always keep the table."]["continuity_lock_ids"])
        self.assertTrue(all("story_world" in s["continuity_lock_ids"] for s in shots))
        self.assertIn("scene_001_weather", menu["continuity_lock_ids"])
        scene2 = [s for s in shots if seqs[s["sequence_id"]]["scene_index"] == 2]
        scene3 = [s for s in shots if seqs[s["sequence_id"]]["scene_index"] == 3]
        self.assertIn("scene_002_type", scene2[0]["continuity_lock_ids"])
        self.assertIn("prop_maya_s_car", scene3[0]["continuity_lock_ids"])

        prompt = computed["prompts"]["by_shot"][menu["id"]]
        self.assertIn("EXPRESSION LOCK (this beat): LEO — guarded", prompt["prompt"])
        self.assertIn("Composition: Menu fills the frame", prompt["prompt"])
        self.assertIn("OFF-CAMERA ONLY (do NOT depict): MAYA", prompt["prompt"])
        show = next(i for i in prompt["checklist"] if i["id"] == "v_plan_show_1")
        self.assertEqual((show["criterion"], show["required"]), ("Shows: menu face down", False))

        rebuilt_prompt = rebuilt["prompts"]["by_shot"][menu["id"]]
        self.assertIn("EXPRESSION LOCK (this beat): LEO — guarded", rebuilt_prompt["prompt"])
        self.assertTrue(any(i["id"] == "v_plan_show_1" for i in rebuilt_prompt["checklist"]))
        edited_shot = next(s for s in edited["shot_plan"]["shots"] if s["id"] == menu["id"])
        self.assertNotIn("beat_plan", edited_shot)
        self.assertFalse(any(i["id"] == "v_plan_show_1" for i in edited["prompts"]["by_shot"][menu["id"]]["checklist"]))

        story_plan = _story_plan_context(menu, diner)
        self.assertEqual(story_plan["beat"]["on_screen"], ["LEO"])
        self.assertEqual(story_plan["scene"]["story_day"], "Night 1")
        wardrobe_scene = next(s for s in _planner_context(computed)["scenes"] if s["id"] == diner["id"])
        self.assertEqual(wardrobe_scene["story_day"], "Night 1")


if __name__ == "__main__":
    unittest.main()
