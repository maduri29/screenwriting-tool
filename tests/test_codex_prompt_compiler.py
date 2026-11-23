from __future__ import annotations

import tempfile
import unittest
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).resolve().parent / "fixtures" / "story_pack")

from storyboard.codex_prompt_compiler import (
    COMPILER_ID,
    compile_codex_production_brief,
    resolve_active_character_ids,
)
from storyboard.image_providers import load_generation_reference_records
from storyboard.llm_storyboard_planner import (
    build_planner_context,
    normalize_plan,
    plan_storyboard_beat,
)


def sample_bundle() -> dict:
    return {
        "shot_plan": {
            "shots": [
                {
                    "id": "beat_001",
                    "beat_order": 1,
                    "sequence_id": "seq_patio",
                    "location_id": "loc_patio",
                    "coverage": "establishing",
                    "action": "VICTOR HALE surveys the patio tables.",
                    "character_ids": ["char_victor"],
                },
                {
                    "id": "beat_002",
                    "beat_order": 2,
                    "sequence_id": "seq_patio",
                    "location_id": "loc_patio",
                    "action": "MAYA and IRIS watch from the sidelines.",
                    "character_ids": ["char_maya", "char_iris"],
                },
                {
                    "id": "beat_003",
                    "beat_order": 3,
                    "sequence_id": "seq_patio",
                    "location_id": "loc_patio",
                    "shot_size": "MS",
                    "angle": "eye-level",
                    "movement": "static",
                    "coverage": "master",
                    "lens_mm": 40,
                    "blocking": "Victor remains frame-left with the approach path open.",
                    "action": "He sits in the folding chair and places the coffee on the table.",
                    "character_ids": ["char_victor", "char_maya", "char_iris"],
                },
                {
                    "id": "beat_004",
                    "beat_order": 4,
                    "sequence_id": "seq_patio",
                    "location_id": "loc_patio",
                    "shot_size": "MCU",
                    "angle": "eye-level",
                    "movement": "static",
                    "coverage": "single",
                    "lens_mm": 50,
                    "speaker": "VICTOR HALE",
                    "dialogue": "come here, partner",
                    "character_ids": ["char_victor", "char_leo", "char_maya"],
                },
            ]
        },
        "sequences": {
            "sequences": [
                {
                    "id": "seq_patio",
                    "source_scene_heading": "EXT. ROADSIDE DINER PATIO - DAY",
                    "tod": "DAY",
                    "location_id": "loc_patio",
                }
            ]
        },
        "bible": {
            "characters": [
                {
                    "id": "char_victor",
                    "name": "VICTOR HALE",
                    "likeness_actor": "Actor Victor",
                    "likeness_paths": ["likeness/victor.png"],
                    "costume_lock": "charcoal suit and loosened tie",
                },
                {
                    "id": "char_leo",
                    "name": "LEO",
                    "likeness_paths": ["likeness/leo.png"],
                    "costume_lock": "grey zip hoodie",
                },
                {"id": "char_maya", "name": "MAYA", "visual_desc": "woman"},
                {"id": "char_iris", "name": "IRIS", "visual_desc": "woman"},
            ],
            "locations": [
                {
                    "id": "loc_patio",
                    "canonical_name": "DINER PATIO",
                    "visual_desc": "Roadside diner patio with metal tables and umbrellas",
                }
            ],
        },
        "aesthetic": {"style_template_id": "96"},
    }


class ActiveCastTests(unittest.TestCase):
    def test_singular_pronoun_inherits_recent_compatible_named_subject(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        # Victor is the subject; Maya and Iris watch from the sidelines, outside the main frame.
        self.assertEqual(resolve_active_character_ids(bundle, shot), ["char_victor"])
        self.assertEqual(
            resolve_active_character_ids(bundle, bundle["shot_plan"]["shots"][1]),
            ["char_maya", "char_iris"],
        )

    def test_relationship_cue_adds_dialogue_addressee(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][3]
        self.assertEqual(resolve_active_character_ids(bundle, shot), ["char_victor", "char_leo"])

    def test_longest_speaker_name_wins_over_nested_character_name(self) -> None:
        bundle = sample_bundle()
        bundle["bible"]["characters"].append(
            {"id": "char_maya_mil", "name": "MAYA MOTHER IN LAW"}
        )
        shot = {
            "id": "beat_005",
            "sequence_id": "seq_patio",
            "speaker": "MAYA MOTHER IN LAW",
            "dialogue": "Think about the grandchildren",
            "character_ids": ["char_maya", "char_maya_mil"],
        }
        bundle["shot_plan"]["shots"].append(shot)
        resolved = resolve_active_character_ids(bundle, shot)
        self.assertEqual(resolved[0], "char_maya_mil")
        self.assertEqual(len(resolved), len(set(resolved)))


def scene_bundle(beats: list[dict]) -> dict:
    """One-scene bundle for "The Midnight Run" with the given beats in order."""
    bundle = sample_bundle()
    bundle["shot_plan"]["shots"] = [
        {"id": f"beat_{i:03d}", "beat_order": i, "sequence_id": "seq_diner", "location_id": "loc_patio",
         "coverage": "master", **beat}
        for i, beat in enumerate(beats, start=1)
    ]
    return bundle


class ScenePresenceTests(unittest.TestCase):
    def cast(self, beats: list[dict]) -> list[list[str]]:
        bundle = scene_bundle(beats)
        return [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]

    def test_two_hander_keeps_partner_in_frame(self) -> None:
        frames = self.cast([
            {"action": "MAYA slides into the booth opposite LEO."},
            {"action": "She pushes the menu away."},
            {"speaker": "LEO", "dialogue": "You came."},
        ])
        self.assertEqual(frames[1], ["char_maya", "char_leo"])
        self.assertEqual(frames[2], ["char_leo", "char_maya"])

    def test_names_in_dialogue_owners_and_call_targets_stay_out_of_frame(self) -> None:
        frames = self.cast([
            {"action": "LEO waits at the counter."},
            {"speaker": "LEO", "dialogue": "Did IRIS say she was coming?"},
            {"action": "LEO knocks on IRIS's door."},
            {"action": "LEO calls IRIS from the payphone."},
            {"action": "VICTOR HALE friends crowd the doorway."},
        ])
        self.assertEqual(frames, [["char_leo"]] * 5)

    def test_phone_voice_is_heard_not_seen(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA and LEO split a plate of fries."},
            {"action": "LEO's phone rings."},
            {"speaker": "IRIS", "dialogue": "Get out of there now."},
            {"speaker": "VICTOR HALE", "parenthetical": "V.O.", "dialogue": "Nobody leaves."},
        ])
        shots = bundle["shot_plan"]["shots"]
        self.assertEqual(resolve_active_character_ids(bundle, shots[2]), ["char_maya", "char_leo"])
        self.assertEqual(resolve_active_character_ids(bundle, shots[3]), ["char_maya", "char_leo"])
        brief = compile_codex_production_brief(bundle, shots[2], "", [])
        self.assertIn("IRIS is heard off-screen", brief["prompt"])
        self.assertIn("Get out of there now.", brief["prompt"])
        self.assertIn("Text: none", brief["prompt"])

    def test_exit_relocation_and_alone_end_presence(self) -> None:
        frames = self.cast([
            {"action": "MAYA, IRIS and LEO share the corner table."},
            {"action": "IRIS walks out without paying."},
            {"action": "They sit in silence."},
            {"action": "LEO heads upstairs to his room."},
            {"action": "He lights a single candle."},
            {"action": "MAYA alone counts the cash."},
        ])
        self.assertEqual(frames[2], ["char_maya", "char_leo"])
        self.assertEqual(frames[4], ["char_leo"])
        self.assertEqual(frames[5], ["char_maya"])

    def test_time_cue_in_action_relights_rest_of_scene(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA opens the diner for the lunch rush."},
            {"action": "She stays on and works late night, counting receipts."},
            {"speaker": "MAYA", "dialogue": "One more hour."},
        ])
        bundle["sequences"]["sequences"][0]["id"] = "seq_diner"
        shots = bundle["shot_plan"]["shots"]
        lighting = [
            next(s["value"] for s in compile_codex_production_brief(bundle, shot, "", [])["sections"]
                 if s["label"] == "Lighting/mood")
            for shot in shots
        ]
        self.assertNotIn("moved to night", lighting[0])
        self.assertIn("moved to night", lighting[1])
        self.assertIn("moved to night", lighting[2])

    def test_call_target_stays_out_of_frame_until_the_call_ends(self) -> None:
        frames = self.cast([
            {"action": "MAYA and IRIS share a milkshake in the booth."},
            {"action": "MAYA receives a call from LEO."},
            {"speaker": "LEO", "dialogue": "Where are you?"},
            {"action": "IRIS leans in and says hello to LEO."},
            {"action": "MAYA hangs up."},
        ])
        self.assertEqual(frames[2], ["char_maya", "char_iris"])
        self.assertEqual(frames[3], ["char_iris", "char_maya"])

    def test_calling_someone_in_the_scene_takes_them_out_of_frame(self) -> None:
        frames = self.cast([
            {"action": "MAYA, IRIS and LEO pile into the car."},
            {"action": "MAYA calls LEO to ask where he parked."},
            {"speaker": "MAYA", "dialogue": "Which lot?"},
        ])
        self.assertNotIn("char_leo", frames[2])

    def test_only_one_unknown_voice_is_the_other_end_of_a_call(self) -> None:
        frames = self.cast([
            {"action": "While they wait for the check, LEO's phone rings."},
            {"speaker": "VICTOR HALE", "parenthetical": "ON THE PHONE", "dialogue": "Come now."},
            {"speaker": "MAYA", "dialogue": "I'm coming with you."},
        ])
        self.assertEqual(frames[0], ["char_leo"])
        self.assertEqual(frames[2], ["char_maya", "char_leo"])

    def test_line_followed_by_a_call_cue_is_a_phone_voice(self) -> None:
        frames = self.cast([
            {"speaker": "VICTOR HALE", "dialogue": "Party tonight, you in?"},
            {"action": "LEO is tempted by the call and looks at MAYA."},
            {"speaker": "MAYA", "dialogue": "Don't."},
        ])
        self.assertEqual(frames[1], ["char_leo", "char_maya"])
        self.assertEqual(frames[2], ["char_maya", "char_leo"])

    def test_someone_on_a_characters_mind_is_not_in_frame(self) -> None:
        frames = self.cast([
            {"action": "LEO stares at the rain, worried about IRIS."},
            {"action": "He senses something bad is happening with MAYA."},
        ])
        self.assertEqual(frames, [["char_leo"], ["char_leo"]])

    def test_numbered_extra_is_placed_by_a_plural_noun(self) -> None:
        bundle = scene_bundle([
            {"action": "Waiters gather around MAYA at the counter."},
            {"action": "Her phone buzzes; she ignores it."},
            {"speaker": "WAITER 1", "dialogue": "Big night?"},
            {"action": "She keeps smiling."},
        ])
        bundle["bible"]["characters"].append({"id": "char_waiter_1", "name": "WAITER 1"})
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[3], ["char_maya", "char_waiter_1"])

    def test_sublocation_beat_frames_only_that_corner(self) -> None:
        frames = self.cast([
            {"action": "MAYA and LEO wait by the jukebox while IRIS argues with the owner."},
            {"action": "At the front counter, IRIS slaps down her keys."},
        ])
        self.assertEqual(frames[1], ["char_iris"])

    def test_short_role_name_resolves_to_the_person_already_in_the_scene(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA pays the NIGHT WAITER."},
            {"action": "The waiter nods, leaves."},
            {"action": "The booth is theirs alone."},
        ])
        bundle["bible"]["characters"] += [
            {"id": "char_night_waiter", "name": "NIGHT WAITER"},
            {"id": "char_waiter", "name": "WAITER"},
        ]
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[1], ["char_night_waiter", "char_maya"])
        self.assertEqual(frames[2], ["char_maya"])

    def test_riding_off_leaves_the_others_behind(self) -> None:
        frames = self.cast([
            {"action": "LEO and MAYA argue at the gate."},
            {"action": "LEO confidently rides the bike into the night."},
            {"action": "A truck horn blasts behind him."},
        ])
        self.assertEqual(frames[2], ["char_leo"])

    def test_names_in_a_list_share_the_first_names_fate(self) -> None:
        frames = self.cast([
            {"action": "MAYA stares at posters with LEO, IRIS and VICTOR HALE on every wall."},
            {"action": "MAYA calls LEO and IRIS from the booth."},
        ])
        self.assertEqual(frames, [["char_maya"], ["char_maya"]])

    def test_someone_behind_a_closed_door_is_not_in_frame(self) -> None:
        frames = self.cast([
            {"action": "MAYA waits in the hallway."},
            {"action": "LEO keeps his door closed for days."},
            {"action": "She knocks once more."},
        ])
        self.assertEqual(frames[2], ["char_maya"])

    def test_getting_into_a_car_leaves_the_others_behind(self) -> None:
        frames = self.cast([
            {"action": "MAYA, IRIS and LEO stand at the curb."},
            {"action": "LEO helps IRIS into the car."},
            {"action": "They arrive at the motel."},
        ])
        self.assertEqual(frames[2], ["char_leo", "char_iris"])

    def test_moving_to_another_area_follows_the_mover(self) -> None:
        frames = self.cast([
            {"action": "IRIS lies asleep while LEO watches through the glass."},
            {"action": "He then comes to the waiting area."},
            {"speaker": "LEO", "dialogue": "Go home, I'll stay."},
        ])
        self.assertEqual(frames[2], ["char_leo"])

    def test_leaving_for_a_room_keeps_camera_with_those_who_stay_when_they_carry_on(self) -> None:
        frames = self.cast([
            {"action": "MAYA and LEO welcome VICTOR HALE home."},
            {"action": "VICTOR HALE goes to his room."},
            {"action": "MAYA pours LEO a coffee."},
        ])
        self.assertEqual(frames[2], ["char_maya", "char_leo"])

    def test_group_leaving_together_takes_the_camera_along(self) -> None:
        frames = self.cast([
            {"action": "VICTOR HALE sleeps in the hospital bed while MAYA and LEO sit beside him."},
            {"action": "MAYA and LEO start walking to exit the ward."},
            {"action": "She feels dizzy in the corridor."},
        ])
        self.assertEqual(frames[2], ["char_maya", "char_leo"])

    def test_pronoun_relative_resolves_to_named_role_in_the_scene(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA arrives with her friend."},
            {"speaker": "MAYA FRIEND", "dialogue": "Is he here yet?"},
        ])
        bundle["bible"]["characters"].append({"id": "char_maya_friend", "name": "MAYA FRIEND", "visual_desc": "woman"})
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[0], ["char_maya", "char_maya_friend"])

    def test_late_entrance_is_not_in_the_opening_cast(self) -> None:
        frames = self.cast([
            {"action": "They slide into the corner booth.", "character_ids": ["char_maya", "char_leo", "char_iris"]},
            {"action": "MAYA orders for LEO."},
            {"action": "IRIS enters, shaking off the rain."},
        ])
        self.assertEqual(frames[0], ["char_maya", "char_leo"])

    def test_printed_face_is_not_the_person(self) -> None:
        frames = self.cast([
            {"action": "LEO pulls the blinds until MAYA's face appears on the fabric."},
            {"action": "He lights one candle."},
        ])
        self.assertEqual(frames, [["char_leo"], ["char_leo"]])

    def test_action_quoting_the_last_line_does_not_place_the_name(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA corners LEO by the jukebox."},
            {"speaker": "MAYA", "dialogue": "You scared the waiter off?"},
            {"action": "At you scared the waiter off, she folds her arms."},
        ])
        bundle["bible"]["characters"].append({"id": "char_waiter", "name": "WAITER"})
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertNotIn("char_waiter", frames[2])

    def test_time_skip_keeps_only_the_subjects(self) -> None:
        frames = self.cast([
            {"action": "MAYA, LEO and IRIS finish dinner."},
            {"action": "LEO shows MAYA her room."},
            {"action": "Over the night they keep thinking about tomorrow."},
            {"action": "They share a cold milkshake at dawn."},
        ])
        self.assertEqual(frames[3], ["char_leo", "char_maya"])

    def test_breakfast_with_the_family_opens_with_everyone(self) -> None:
        frames = self.cast([
            {"action": "LEO has breakfast with the family.", "character_ids": ["char_leo"]},
            {"speaker": "MAYA", "dialogue": "Eat something.", "character_ids": ["char_leo", "char_maya", "char_iris"]},
            {"speaker": "IRIS", "dialogue": "He never listens.", "character_ids": ["char_leo", "char_maya", "char_iris"]},
        ])
        self.assertEqual(frames[0], ["char_leo", "char_maya", "char_iris"])

    def test_sublocation_with_numbered_extras(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA and LEO sit at the head of the boardroom table.",
             "character_ids": ["char_maya", "char_leo", "char_clerk_1"]},
            {"action": "Outside of the boardroom there are whispers of clerks.",
             "character_ids": ["char_maya", "char_leo", "char_clerk_1"]},
        ])
        bundle["bible"]["characters"].append({"id": "char_clerk_1", "name": "CLERK 1"})
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[1], ["char_clerk_1"])

    def test_arrival_still_to_come_does_not_move_anyone(self) -> None:
        frames = self.cast([
            {"action": "While they wait to be alone once they reach the motel, LEO's phone rings.",
             "character_ids": ["char_leo"]},
            {"speaker": "VICTOR HALE", "parenthetical": "ON THE PHONE", "dialogue": "Come back now.",
             "character_ids": ["char_leo", "char_maya"]},
            {"speaker": "MAYA", "dialogue": "I'm coming too.", "character_ids": ["char_leo", "char_maya"]},
        ])
        self.assertEqual(frames[0], ["char_leo", "char_maya"])

    def test_one_scene_misspelling_of_a_lead_is_the_lead(self) -> None:
        bundle = scene_bundle([
            {"action": "VICTOR HAIE pours the coffee."},
            {"action": "CLERK 1 files a form alone."},
        ])
        chars = bundle["bible"]["characters"]
        next(c for c in chars if c["id"] == "char_victor")["scene_count"] = 12
        chars += [
            {"id": "char_victro", "name": "VICTOR HAIE", "scene_count": 1, "dialogue_count": 1},
            {"id": "char_clerk_1", "name": "CLERK 1", "scene_count": 1},
            {"id": "char_clerk_2", "name": "CLERK 2", "scene_count": 9},
        ]
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[0], ["char_victor"])
        self.assertEqual(frames[1], ["char_clerk_1"])

    def test_waiting_outside_leaves_the_patient_inside(self) -> None:
        frames = self.cast([
            {"action": "Nurses wheel IRIS in while LEO holds her hand."},
            {"action": "LEO is waiting outside the room."},
            {"action": "A doctor comes out of the room."},
        ])
        self.assertEqual(frames[2], ["char_leo"])

    def test_request_about_someone_is_not_their_presence(self) -> None:
        frames = self.cast([
            {"action": "MAYA asks the regulars to give a break to LEO so he can rest."},
        ])
        self.assertEqual(frames[0], ["char_maya"])

    def test_drive_leaves_one_scene_locals_behind(self) -> None:
        bundle = scene_bundle([
            {"action": "MAYA and LEO tour the old fort with a guide."},
            {"speaker": "GUIDE", "dialogue": "Honeymoon?"},
            {"action": "On the drive to the lake, she dozes off."},
        ])
        chars = bundle["bible"]["characters"]
        chars.append({"id": "char_guide", "name": "GUIDE", "scene_count": 1})
        for c in chars:
            c.setdefault("scene_count", 8)
        frames = [resolve_active_character_ids(bundle, shot) for shot in bundle["shot_plan"]["shots"]]
        self.assertEqual(frames[2], ["char_maya", "char_leo"])

    def test_watched_person_gets_the_next_pronoun_beat_alone(self) -> None:
        frames = self.cast([
            {"action": "LEO and IRIS watch MAYA eating."},
            {"action": "This is her first warm meal in weeks."},
        ])
        self.assertEqual(frames[1], ["char_maya"])

    def test_story_analysis_on_screen_plan_wins(self) -> None:
        frames = self.cast([
            {"action": "MAYA and LEO argue by the jukebox."},
            {"action": "The argument peaks.", "character_ids": ["char_iris"],
             "beat_plan": {"on_screen": ["IRIS"]}},
        ])
        self.assertEqual(frames[1], ["char_iris"])


class ProductionBriefTests(unittest.TestCase):
    def test_action_fragment_character_record_cannot_enter_active_cast(self) -> None:
        bundle = sample_bundle()
        bundle["bible"]["characters"].append(
            {
                "id": "char_parser_artifact",
                "name": "NORA GIVES A NOD",
                "scene_count": 1,
                "dialogue_count": 0,
            }
        )
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["character_ids"] = ["char_victor", "char_parser_artifact"]
        plan = compile_codex_production_brief(bundle, shot, "", [])

        self.assertEqual(plan["active_character_ids"], ["char_victor"])
        self.assertNotIn("NORA GIVES A NOD", plan["prompt"])

    def test_compiler_emits_observed_live_sections_and_action_physics(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        plan = compile_codex_production_brief(
            bundle,
            shot,
            "Lock: preserve the folding chairs\n"
            "Lock: LEO remains at the unrelated sideline\n"
            "Continuity: same patio geography",
            [{"role": "binding accepted continuity frame", "path": "beat_001.png"}],
        )
        prompt = plan["prompt"]
        self.assertEqual(plan["compiler_id"], COMPILER_ID)
        self.assertEqual(plan["active_character_ids"], ["char_victor"])
        for label in (
            "Primary request:",
            "Input images:",
            "Scene/backdrop:",
            "Composition/framing:",
            "Cast scope:",
            "Wardrobe lock:",
            "Constraints:",
            "Avoid:",
        ):
            self.assertIn(label, prompt)
        self.assertIn("correct seat contact", prompt)
        self.assertIn("physically plausible grip", prompt)
        self.assertIn("preserve the folding chairs", prompt)
        self.assertIn("Exactly 1 physical named principal on camera: VICTOR HALE", prompt)
        self.assertIn("reflections or mirrors", prompt)
        self.assertIn("photographs or posters", prompt)
        self.assertNotIn("unrelated sideline", prompt)

    def test_scripted_flat_portrait_is_not_counted_as_a_live_duplicate(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][0])
        shot["coverage"] = "master"
        shot["action"] = (
            "VICTOR HALE sleeps beneath a flat photograph of MAYA on the blinds."
        )
        plan = compile_codex_production_brief(bundle, shot, "", [])

        self.assertEqual(plan["active_character_ids"], ["char_victor"])
        self.assertEqual(plan["required_named_depictions"], ["MAYA"])
        self.assertIn("Exactly 1 physical named principal", plan["prompt"])
        self.assertIn("Explicitly required flat depictions: MAYA", plan["prompt"])
        self.assertIn("do not count toward the physical-person total", plan["prompt"])
        self.assertIn("must not become a live duplicate", plan["prompt"])
        self.assertIn("repeated copies of the same flat depiction", plan["prompt"])
        self.assertIn("exact count and layout as intentional display art", plan["prompt"])
        self.assertIn("never multiply it unless the beat requires repetition", plan["prompt"])

    def test_dialogue_brief_acts_the_line_without_drawing_text(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][3]
        plan = compile_codex_production_brief(bundle, shot, "", [])
        self.assertIn("come here, partner", plan["prompt"])
        self.assertIn("never written in the frame", plan["prompt"])
        self.assertIn("all others listen and react with fully closed mouths", plan["prompt"])
        self.assertIn("Text: none", plan["prompt"])
        self.assertNotIn("Text (verbatim)", plan["prompt"])
        self.assertNotIn("speaker label \"VICTOR HALE\"", plan["prompt"])

    def test_dialogue_does_not_literalize_reported_props_or_past_events(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][3])
        shot["dialogue"] = "I heard your phone call and will travel there tomorrow."
        plan = compile_codex_production_brief(bundle, shot, "", [])

        primary = next(
            section["value"] for section in plan["sections"]
            if section["label"] == "Primary request"
        )
        self.assertIn("not an automatic visible-prop or location instruction", primary)
        self.assertIn("reported, remembered, planned, off-screen, or past", primary)
        self.assertIn("unless the current action or validated semantic plan explicitly requires it", primary)

    def test_single_dialogue_uses_named_cast_as_complete_person_total(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][3]
        plan = compile_codex_production_brief(
            bundle,
            shot,
            "",
            [],
            semantic_plan={"active_character_ids": ["char_victor"]},
        )

        self.assertEqual(plan["active_character_ids"], ["char_victor"])
        self.assertIn("Exactly 1 physical named principal", plan["prompt"])
        self.assertIn("complete physical-person total", plan["prompt"])
        self.assertIn("no extra face, head, body, limb, silhouette, reflection, or cropped bystander", plan["prompt"])

    def test_explicit_silent_beat_closes_every_visible_mouth(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Nobody talks after the ring box opens."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        performance = next(
            section["value"] for section in plan["sections"]
            if section["label"] == "Performance"
        )
        self.assertIn("explicitly silent beat", performance)
        self.assertIn("every visible person's lips are fully closed", performance)
        self.assertIn("no teeth or speech-shaped mouth", performance)

    def test_multi_character_brief_forbids_duplicate_wardrobe(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][3]
        plan = compile_codex_production_brief(bundle, shot, "", [])
        prompt = plan["prompt"]
        self.assertIn("Every visible principal must retain a distinct top color/value", prompt)
        self.assertIn("no row of identical pale or white shirts", prompt)

    def test_human_carry_requires_load_bearing_anatomy(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor lifts Maya onto his shoulders and carries her forward."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            section["value"] for section in plan["sections"]
            if section["label"] == "Constraints"
        )

        self.assertIn("one coherent load-bearing pose", constraints)
        self.assertIn("weight transfer, center of mass, and contact compression", constraints)
        self.assertIn("no fused torsos, merged legs", constraints)

    def test_brief_prevents_principal_identity_leakage_into_other_roles(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor watches while an anonymous photographer raises a camera."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        avoid = next(
            row["value"] for row in plan["sections"] if row["label"] == "Avoid"
        )
        self.assertIn("supporting, background, or incidental people", avoid)
        self.assertIn("principal identity authority applies only to that principal", avoid)
        self.assertIn("face, hair, beard, build, or overall silhouette", avoid)

    def test_semantic_plan_drives_narrative_spatial_and_physical_sections(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        semantic = {
            "resolved_action": "Victor Hale clears a corner table and sits beside Ruth.",
            "active_character_ids": ["char_victor"],
            "narrative_intent": "Quiet setup for a business talk, not a celebration.",
            "story_exclusions": ["No birthday party"],
            "blocking": ["Victor Hale remains frame-left", "Keep an open approach path"],
            "set_dressing": [
                {
                    "detail": "two folding chairs and a metal patio table",
                    "authority": "visualization_choice",
                    "reason": "grounded interpretation of a quiet corner table",
                }
            ],
            "continuity": {
                "location": "same quiet patio corner",
                "lighting": "same umbrella-shaded late-morning light",
                "wardrobe": ["Victor Hale keeps the charcoal suit and loosened tie"],
                "screen_direction": "preserve the established approach direction",
            },
            "physics": ["chair contact and seated leg anatomy are physically correct"],
        }
        plan = compile_codex_production_brief(bundle, shot, "", [], semantic_plan=semantic)
        prompt = plan["prompt"]
        self.assertIn("Victor Hale clears a corner table", prompt)
        self.assertIn("Narrative intent:", prompt)
        self.assertIn("Keep an open approach path", prompt)
        self.assertIn("two folding chairs and a metal patio table", prompt)
        self.assertIn("chair contact and seated leg anatomy", prompt)
        self.assertIn("No birthday party", prompt)

    def test_phone_torch_constraint_binds_device_emitter_and_targets(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        shot["action"] = "Victor switches on his phone torch and sweeps it across both bags."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertIn("recognizable full-size smartphone", constraints)
        self.assertIn("small LED beside its rear camera module", constraints)
        self.assertIn("reaches every scripted target", constraints)

    def test_brief_keeps_required_evidence_inside_aspect_safe_margins(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertIn("visible breathing room inside the requested aspect ratio", constraints)
        self.assertIn("do not place required evidence against a crop edge", constraints)
        self.assertIn("recompose looser", constraints)
        self.assertIn("bounded canvas-extension edit", constraints)
        self.assertIn("outpaint only coherent environment", constraints)
        self.assertIn("no scaling, stretching, blurred padding, or subject repainting", constraints)

    def test_moving_vehicle_requires_road_gaze_and_steering_control(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor drives on the highway while arguing and gesturing with Maya."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        avoid = next(
            row["value"] for row in plan["sections"] if row["label"] == "Avoid"
        )
        self.assertIn("road-directed gaze", constraints)
        self.assertIn("at least one anatomically correct hand", constraints)
        self.assertIn("explicitly scripted two-handed grip", constraints)
        self.assertIn("leave the moving vehicle uncontrolled", constraints)
        self.assertIn("no anatomically correct hand controls the steering wheel", avoid)

    def test_vehicle_laterality_is_physical_and_viewpoint_aware(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor enters the car, then drives it past camera."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        avoid = next(
            row["value"] for row in plan["sections"] if row["label"] == "Avoid"
        )
        self.assertIn("physical driver/passenger sides", constraints)
        self.assertIn("story-world traffic convention", constraints)
        self.assertIn("translate those physical sides through each camera viewpoint", constraints)
        self.assertIn("neutral silhouettes or framing", constraints)
        self.assertIn("copying one viewer-left/viewer-right driver position", avoid)

    def test_vehicle_window_action_locks_control_glass_and_occupant_hands(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Maya presses the passenger window rocker and closes the window."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertIn("correct occupant-side door control", constraints)
        self.assertIn("one perspective-correct edge", constraints)
        self.assertIn("transparency, reflection, and refraction", constraints)
        self.assertIn("hands away from unrelated controls", constraints)

    def test_hospital_brief_requires_plausible_medical_routing_and_unreadable_values(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor enters the ICU beside a patient on oxygen and an ECG monitor."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertIn("tube, lead, cannula, sensor, rail, and line", constraints)
        self.assertIn("coherent patient or device attachment", constraints)
        self.assertIn("abstract waveform-only output", constraints)
        self.assertIn("no invented readable values", constraints)

    def test_stethoscope_topology_is_required_without_a_hospital_keyword(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        for action in (
            "Victor checks a stethoscope while listening quietly at the patio table.",
            "Victor checks the chestpiece while listening quietly at the patio table.",
        ):
            with self.subTest(action=action):
                shot["action"] = action
                plan = compile_codex_production_brief(bundle, shot, "", [])
                constraints = next(
                    row["value"] for row in plan["sections"] if row["label"] == "Constraints"
                )
                self.assertIn("when a stethoscope is present", constraints)
                self.assertIn("one connected instrument", constraints)
                self.assertIn("single chestpiece assembly", constraints)
                self.assertIn("legitimate dual-sided head", constraints)
                self.assertIn("coherent tubing and earpiece connections where visible", constraints)
                self.assertIn("duplicated, floating, or disconnected", constraints)
                self.assertIn("natural hand/grip/contact when handled", constraints)
                self.assertIn("performance", constraints)
                self.assertIn("do not introduce an unrequired instrument", constraints)

    def test_unrelated_action_does_not_invent_a_stethoscope(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor waits beside the empty patio table."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        ).lower()
        self.assertNotIn("stethoscope", constraints)
        self.assertNotIn("chestpiece", constraints)

    def test_required_grip_pressure_preserves_skin_and_scripted_injuries(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        for action in (
            "Victor keeps a tight grip on the rail.",
            "Victor increases his grip pressure on the rail; an established scar remains visible.",
        ):
            with self.subTest(action=action):
                shot["action"] = action
                plan = compile_codex_production_brief(bundle, shot, "", [])
                constraints = next(
                    row["value"] for row in plan["sections"] if row["label"] == "Constraints"
                )
                self.assertIn("only when visible hand/grip pressure is required", constraints)
                self.assertIn("localized compression, subtle blanching, or tendon tension", constraints)
                self.assertIn("actual pose/contact", constraints)
                self.assertIn("exact hand count, pose, and established contact", constraints)
                self.assertIn("scars, wounds, scar-like raised ridges, or etched/synthetic skin texture", constraints)
                self.assertIn("scripted or established injuries/skin marks", constraints)
                self.assertIn("ordinary relaxed hands", constraints)
                self.assertIn("performance", constraints)
                self.assertIn("composition", constraints)

    def test_relaxed_hands_do_not_trigger_pressure_or_skin_injury_constraints(self) -> None:
        bundle = sample_bundle()
        shot = dict(bundle["shot_plan"]["shots"][2])
        shot["action"] = "Victor rests his relaxed hands beside the patio chair."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertNotIn("only when visible hand/grip pressure is required", constraints)
        self.assertNotIn("localized compression, subtle blanching, or tendon tension", constraints)
        self.assertNotIn("scar-like raised ridges", constraints)

    def test_photo_request_keeps_camera_inactive_and_gesture_hand_free(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        shot["action"] = "Victor requests a photo and raises one hand in blessing."
        plan = compile_codex_production_brief(bundle, shot, "", [])
        constraints = next(
            row["value"] for row in plan["sections"] if row["label"] == "Constraints"
        )
        self.assertIn("rear camera lenses point toward the subjects", constraints)
        self.assertIn("do not depict capture prematurely", constraints)
        self.assertIn("free-hand gesture", constraints)

    def test_beat_specific_planned_location_overrides_generic_scene_tag(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        semantic = {
            "active_character_ids": ["char_victor"],
            "resolved_action": "Victor watches from a red-stone arch in the memory.",
            "continuity": {"location": "Agra monument garden at golden hour"},
        }

        plan = compile_codex_production_brief(bundle, shot, "", [], semantic_plan=semantic)
        backdrop = next(
            row["value"] for row in plan["sections"] if row["label"] == "Scene/backdrop"
        )

        self.assertEqual(backdrop, "Agra monument garden at golden hour")
        self.assertNotIn("patio", backdrop.lower())


class ReferenceStrategyTests(unittest.TestCase):
    def test_earliest_accepted_frame_anchors_unmapped_identity_across_sequences(self) -> None:
        bundle = sample_bundle()
        bundle["shot_plan"]["shots"] = [
            {
                "id": "beat_001",
                "sequence_id": "seq_patio",
                "action": "MAYA enters alone.",
                "character_ids": ["char_maya"],
            },
            {
                "id": "beat_002",
                "sequence_id": "seq_patio",
                "action": "MAYA watches VICTOR HALE.",
                "character_ids": ["char_maya", "char_victor"],
            },
            {
                "id": "beat_003",
                "sequence_id": "seq_theater",
                "action": "MAYA answers VICTOR HALE.",
                "character_ids": ["char_maya", "char_victor"],
            },
        ]
        shot = bundle["shot_plan"]["shots"][2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sid in ("beat_001", "beat_002"):
                folder = root / "shots" / sid
                folder.mkdir(parents=True)
                (folder / "selected.png").write_bytes(sid.encode() * 300)
            likeness = root / "likeness"
            likeness.mkdir()
            (likeness / "victor.png").write_bytes(b"v" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                records = load_generation_reference_records("demo", bundle, shot)

        self.assertEqual(records[0]["relative_path"], "shots/beat_001/selected.png")
        self.assertIn("project-wide recurring-character identity anchor for MAYA", records[0]["role"])
        self.assertIn("no authoritative likeness is mapped", records[0]["role"])
        self.assertIn("mapped likeness this frame remains continuity-only", records[0]["role"])
        victor = next(r for r in records if "authoritative exact face identity" in r["role"])
        self.assertIn("VICTOR HALE", victor["role"])

    def test_verified_pending_frame_never_bootstraps_unmapped_identity(self) -> None:
        bundle = sample_bundle()
        bundle["shot_plan"]["shots"] = [
            {
                "id": "beat_001",
                "sequence_id": "seq_patio",
                "action": "MAYA enters.",
                "character_ids": ["char_maya"],
            },
            {
                "id": "beat_002",
                "sequence_id": "seq_patio",
                "action": "MAYA waits.",
                "character_ids": ["char_maya"],
            },
        ]
        bundle["verify"] = {
            "by_shot": {
                "beat_001": {
                    "items": [{"id": "v", "required": True, "pass": True}]
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "shots" / "beat_001"
            folder.mkdir(parents=True)
            (folder / "pending.png").write_bytes(b"p" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                records = load_generation_reference_records(
                    "demo", bundle, bundle["shot_plan"]["shots"][1]
                )

        self.assertEqual(records[0]["relative_path"], "shots/beat_001/pending.png")
        self.assertNotIn("recurring-character identity anchor", records[0]["role"])
        self.assertIn("never use as face identity", records[0]["role"])

    def test_preceding_beat_anchors_then_character_overlap_frame(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        victor = next(c for c in bundle["bible"]["characters"] if c["id"] == "char_victor")
        victor["grooming_calibration_paths"] = ["likeness/victor_grooming.png"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sid in ("beat_001", "beat_002"):
                folder = root / "shots" / sid
                folder.mkdir(parents=True)
                (folder / "selected.png").write_bytes(b"x" * 1201)
            likeness = root / "likeness"
            likeness.mkdir()
            (likeness / "victor.png").write_bytes(b"r" * 1201)
            (likeness / "victor_grooming.png").write_bytes(b"g" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                records = load_generation_reference_records("demo", bundle, shot)
        self.assertEqual(
            [r["relative_path"] for r in records[:2]],
            ["shots/beat_002/selected.png", "shots/beat_001/selected.png"],
        )
        self.assertIn("continuity anchor", records[0]["role"])
        self.assertIn("never use as face identity or grooming authority", records[0]["role"])
        self.assertTrue(any("authoritative exact face identity" in r["role"] for r in records))
        identity = next(r for r in records if "authoritative exact face identity" in r["role"])
        self.assertIn("sole facial authority", identity["role"])
        self.assertIn("never inherit generated face or hair drift", identity["role"])
        grooming = next(r for r in records if "grooming calibration" in r["role"])
        self.assertIn("mutable scalp/facial-hair translation only", grooming["role"])
        self.assertIn("mapped likeness remains the sole facial authority", grooming["role"])
        self.assertIn("does not lower identity or grooming acceptance thresholds", grooming["role"])

    def test_crowded_frame_keeps_previous_beat_as_first_reference(self) -> None:
        names = ["MAYA", "LEO", "IRIS", "OTTO", "RUTH", "SAM"]
        bundle = scene_bundle([
            {"action": "MAYA, LEO, IRIS, OTTO, RUTH and SAM crowd into the last booth."},
            {"action": "The waitress sets down six coffees."},
        ])
        bundle["bible"]["characters"] = [
            {"id": f"char_{n.lower()}", "name": n, "likeness_paths": [f"likeness/{n.lower()}.png"]} for n in names
        ]
        shot = bundle["shot_plan"]["shots"][1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "shots" / "beat_001"
            folder.mkdir(parents=True)
            (folder / "selected.png").write_bytes(b"x" * 1201)
            (root / "likeness").mkdir()
            for n in names:
                (root / "likeness" / f"{n.lower()}.png").write_bytes(b"r" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                records = load_generation_reference_records("demo", bundle, shot)
        self.assertEqual(records[0]["relative_path"], "shots/beat_001/selected.png")
        self.assertEqual(len(records), 5)
        self.assertEqual(
            [r["relative_path"] for r in records[1:]],
            ["likeness/maya.png", "likeness/leo.png", "likeness/iris.png", "likeness/otto.png"],
        )

    def test_semantic_planner_reference_order_is_honored(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        semantic = {
            "active_character_ids": ["char_victor"],
            "reference_selection": [
                {"beat_id": "beat_002", "purpose": "immediate sideline geography"}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sid in ("beat_001", "beat_002"):
                folder = root / "shots" / sid
                folder.mkdir(parents=True)
                (folder / "selected.png").write_bytes(b"x" * 1201)
            likeness = root / "likeness"
            likeness.mkdir()
            (likeness / "victor.png").write_bytes(b"r" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                records = load_generation_reference_records(
                    "demo", bundle, shot, semantic_plan=semantic
                )
        self.assertEqual(records[0]["relative_path"], "shots/beat_002/selected.png")
        self.assertIn("selected by semantic planner", records[0]["role"])


class LLMPlannerTests(unittest.TestCase):
    def _raw_plan(self) -> dict:
        return {
            "resolved_action": "Victor Hale clears a corner table and sits down.",
            "active_characters": [
                {
                    "id": "char_victor",
                    "role": "primary subject",
                    "evidence": "Most recent compatible male antecedent for He.",
                    "confidence": 0.94,
                }
            ],
            "narrative_intent": "Quiet setup for a business talk.",
            "story_exclusions": ["No party"],
            "blocking": ["Victor remains frame-left", "Keep an approach path open"],
            "set_dressing": [
                {
                    "detail": "two folding chairs and a patio table",
                    "authority": "visualization_choice",
                    "reason": "minimal grounded interpretation of a corner table",
                }
            ],
            "continuity": {
                "location": "same patio corner",
                "lighting": "same umbrella-shaded daylight",
                "wardrobe": ["continue Victor's suit"],
                "screen_direction": "preserve approach direction",
            },
            "reference_selection": [
                {"beat_id": "beat_001", "purpose": "Victor and patio geography"}
            ],
            "physics": ["correct chair contact and grounded feet"],
            "inference_notes": [
                {
                    "claim": "He means Victor Hale",
                    "authority": "inference",
                    "evidence": "nearest compatible named male subject",
                    "confidence": 0.94,
                }
            ],
        }

    def test_normalizer_rejects_unknown_character_and_reference_ids(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "shots" / "beat_001"
            folder.mkdir(parents=True)
            (folder / "selected.png").write_bytes(b"x" * 1201)
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root):
                context = build_planner_context("demo", bundle, shot, "")
        raw = self._raw_plan()
        raw["active_characters"].append(
            {"id": "char_hallucinated", "role": "extra", "evidence": "none", "confidence": 1}
        )
        raw["reference_selection"].append(
            {"beat_id": "beat_999", "purpose": "hallucinated reference"}
        )
        plan = normalize_plan(raw, context)
        self.assertEqual(plan["active_character_ids"], ["char_victor"])
        self.assertEqual([r["beat_id"] for r in plan["reference_selection"]], ["beat_001"])

    def test_no_key_returns_unavailable_without_calling_provider(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "storyboard.prepro_store.assets_dir", lambda _project: Path(tmp)
        ), patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "", "PREPRO_LLM_STORYBOARD_PLANNER": "auto"},
            clear=False,
        ):
            result = plan_storyboard_beat("demo", bundle, shot, "source")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["plan"], {})

    def test_successful_plan_is_validated_written_and_reused_from_cache(self) -> None:
        bundle = sample_bundle()
        shot = bundle["shot_plan"]["shots"][2]
        calls: list[dict] = []
        raw = json.dumps(self._raw_plan())

        class Completions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]
                )

        fake_module = SimpleNamespace(
            OpenAI=lambda api_key=None: SimpleNamespace(
                chat=SimpleNamespace(completions=Completions())
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "shots" / "beat_001"
            folder.mkdir(parents=True)
            (folder / "selected.png").write_bytes(b"x" * 1201)
            env = {
                "OPENAI_API_KEY": "test-key",
                "PREPRO_LLM_STORYBOARD_PLANNER": "1",
                "OPENAI_STORYBOARD_PLANNER_MODEL": "planner-test-model",
            }
            with patch("storyboard.prepro_store.assets_dir", lambda _project: root), patch.dict(
                sys.modules, {"openai": fake_module}
            ), patch.dict(os.environ, env, clear=False):
                first = plan_storyboard_beat("demo", bundle, shot, "source")
                second = plan_storyboard_beat("demo", bundle, shot, "source")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "cached")
        self.assertEqual(first["plan"]["active_character_ids"], ["char_victor"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["response_format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
