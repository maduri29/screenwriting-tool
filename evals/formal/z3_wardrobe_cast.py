"""Z3 symbolic model checks for wardrobe continuity, catalog reconciliation, face locks, and active cast.

Covers:
  - storyboard/scene_wardrobe.py:
      is_continued_scene, synchronize_continued_wardrobe_sequences,
      clear_day_arc_if_misfit, compact_costume_for_character
  - storyboard/wardrobe.py:
      ensure_wardrobe_catalog, apply_assignments_to_costume_locks,
      reconcile_generated_assets, _item_id, _tryon_key
  - storyboard/character_locks.py:
      resolve_face_visibility_lock
  - storyboard/codex_prompt_compiler.py:
      _mention_spans, _typo_canonical, is_unpopulated_establishing,
      _classify_mentions, _scene_frame_cast, resolve_active_character_ids
"""
from __future__ import annotations

from typing import Any

from z3 import (
    And,
    Bool,
    If,
    Implies,
    Int,
    Not,
    Or,
    Solver,
    sat,
)

# Symbolic lock field states for W4 (resolve_face_visibility_lock)
LOCK_MISSING = 0
LOCK_FALSE = 1
LOCK_EMPTY_STR = 2
LOCK_TRUE_BOOL = 3
LOCK_CUSTOM_STR = 4

# Symbolic wardrobe item sources for W3 (reconcile_generated_assets)
SRC_MANUAL = 0
SRC_UPLOAD = 1
SRC_LLM = 2
SRC_INFERENCE = 3

# Symbolic output kinds for W4
OUT_NONE = 0
OUT_DEFAULT = 1
OUT_CUSTOM = 2

# Symbolic scopes for W4
SCOPE_NONE = 0
SCOPE_BEAT = 1
SCOPE_SCENE = 2
SCOPE_CHAR = 3


def _extract_model_dict(model: Any, variables: list[Any]) -> dict[str, str]:
    return {str(v): str(model.eval(v, model_completion=True)) for v in variables}


def _check_w1_continued_scene_heading_recognition() -> dict[str, Any]:
    """W1: Any sequence explicitly marked CONTINUED/CONTINUOUS in any scene heading field
    (including scene_heading alone) or tod/heading_tod must be recognized as continuous.

    Models storyboard/scene_wardrobe.py:25-40 faithfully: the real code inspects
    source_scene_heading, scene_heading_base, default_scene_heading, tod, heading_tod,
    and continued_from_sequence_id, but omits scene_heading.
    """
    s = Solver()
    has_explicit_parent = Bool("has_explicit_parent")
    scene_heading_cont = Bool("scene_heading_cont")
    source_heading_cont = Bool("source_heading_cont")
    base_heading_cont = Bool("base_heading_cont")
    default_heading_cont = Bool("default_heading_cont")
    tod_cont = Bool("tod_cont")
    heading_tod_cont = Bool("heading_tod_cont")

    # Actual implementation (storyboard/scene_wardrobe.py:31-40) omits scene_heading_cont.
    actual_result = Or(
        has_explicit_parent,
        source_heading_cont,
        base_heading_cont,
        default_heading_cont,
        tod_cont,
        heading_tod_cont,
    )
    # Expected contract: any explicit heading or tod continuity marker counts.
    expected_result = Or(
        has_explicit_parent,
        scene_heading_cont,
        source_heading_cont,
        base_heading_cont,
        default_heading_cont,
        tod_cont,
        heading_tod_cont,
    )

    s.add(expected_result, Not(actual_result))
    res = s.check()
    witness_vars = [
        has_explicit_parent,
        scene_heading_cont,
        source_heading_cont,
        base_heading_cont,
        default_heading_cont,
        tod_cont,
        heading_tod_cont,
    ]
    if res == sat:
        ce = _extract_model_dict(s.model(), witness_vars)
        ce["steps"] = (
            "1. Create a sequence with scene_heading='INT. DINER - CONTINUOUS' and tod='NIGHT' "
            "(no source_scene_heading, scene_heading_base, default_scene_heading, or continued_from_sequence_id). "
            "2. Call scene_wardrobe.is_continued_scene(seq). "
            "3. It returns False because lines 33-36 omit 'scene_heading', dropping wardrobe continuity."
        )
        return {
            "id": "W1",
            "title": "continued_scene_heading_recognition",
            "tool": "z3",
            "target": "storyboard/scene_wardrobe.py:is_continued_scene:25-40",
            "harm": "A CONTINUED/CONTINUOUS scene stored only in scene_heading drops wardrobe continuity and resets costume.",
            "scope": "Exhaustive over boolean continuity flags across all heading, tod, and explicit-parent fields",
            "passed": False,
            "finding": True,
            "counterexample": ce,
        }
    return {
        "id": "W1",
        "title": "continued_scene_heading_recognition",
        "tool": "z3",
        "target": "storyboard/scene_wardrobe.py:is_continued_scene:25-40",
        "harm": "A CONTINUED/CONTINUOUS scene stored only in scene_heading drops wardrobe continuity and resets costume.",
        "scope": "Exhaustive over boolean continuity flags across all heading, tod, and explicit-parent fields",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_w2_continued_sync_acyclic_and_idempotent() -> dict[str, Any]:
    """W2: synchronize_continued_wardrobe_sequences over a 3-sequence list must never link
    a scene to itself, must assign one continuity group per connected chain on pass 1, and
    must be idempotent across a second pass.

    Models the exact single-pass left-to-right loop in storyboard/scene_wardrobe.py:59-74.
    """
    s = Solver()
    n = 3
    # explicit_parent[i] in {-1 (none), 0, 1, 2}
    parent = [Int(f"parent_{i}") for i in range(n)]
    for p in parent:
        s.add(p >= -1, p < n)

    # Pass 1: initially each seq has no wardrobe_continuity_id (represented as -1).
    gid_p1 = [Int(f"gid_p1_{i}") for i in range(n)]
    cfrom_p1 = [Int(f"cfrom_p1_{i}") for i in range(n)]

    def zselect(arr: list[Any], idx: Any, default: Any) -> Any:
        expr = default
        for k in range(len(arr) - 1, -1, -1):
            expr = If(idx == k, arr[k], expr)
        return expr

    def run_pass(init_gid: list[Any], out_gid: list[Any], out_cfrom: list[Any]) -> None:
        # In the real loop, seq[i] mutates in place so later indices see updated gid[j] for j < i,
        # while earlier indices j > i still see init_gid[j].
        cur = list(init_gid)
        for i in range(n):
            p = parent[i]
            has_parent = p >= 0
            # line 72: group_id = str(parent.get("wardrobe_continuity_id") or parent_id)
            p_gid = zselect(cur, p, -1)
            eff_gid = If(p_gid >= 0, p_gid, p)
            s.add(out_gid[i] == If(has_parent, eff_gid, i))
            s.add(out_cfrom[i] == If(has_parent, p, -1))
            cur[i] = out_gid[i]

    run_pass([-1, -1, -1], gid_p1, cfrom_p1)

    # Pass 2 starts with pass 1's wardrobe_continuity_id values.
    gid_p2 = [Int(f"gid_p2_{i}") for i in range(n)]
    cfrom_p2 = [Int(f"cfrom_p2_{i}") for i in range(n)]
    run_pass(gid_p1, gid_p2, cfrom_p2)

    # Require the violating graph to be simple to read: at least one explicit parent edge.
    self_parent = Or(*[cfrom_p1[i] == i for i in range(n)])
    non_idempotent = Or(*[gid_p1[i] != gid_p2[i] for i in range(n)])
    split_chain = Or(
        *[
            And(parent[i] >= 0, gid_p1[i] != zselect(gid_p1, parent[i], -1))
            for i in range(n)
        ]
    )

    s.add(Or(self_parent, non_idempotent, split_chain))
    # Prefer the forward-parent chain if possible for clarity, otherwise any SAT witness.
    s.add(parent[0] == 1, parent[1] == 2, parent[2] == -1)

    # Sanity: if forward chain were somehow fixed, check unconstrained solver too.
    if s.check() != sat:
        s2 = Solver()
        p2 = [Int(f"p_{i}") for i in range(n)]
        for p in p2:
            s2.add(p >= -1, p < n)
        g1 = [Int(f"g1_{i}") for i in range(n)]
        cf1 = [Int(f"cf1_{i}") for i in range(n)]
        g2 = [Int(f"g2_{i}") for i in range(n)]
        cf2 = [Int(f"cf2_{i}") for i in range(n)]

        def rp(init_g: list[Any], out_g: list[Any], out_cf: list[Any]) -> None:
            cur = list(init_g)
            for i in range(n):
                p = p2[i]
                p_gid = zselect(cur, p, -1)
                eff_gid = If(p_gid >= 0, p_gid, p)
                s2.add(out_g[i] == If(p >= 0, eff_gid, i))
                s2.add(out_cf[i] == If(p >= 0, p, -1))
                cur[i] = out_g[i]

        rp([-1, -1, -1], g1, cf1)
        rp(g1, g2, cf2)
        s2.add(
            Or(
                *[cf1[i] == i for i in range(n)],
                *[g1[i] != g2[i] for i in range(n)],
                *[And(p2[i] >= 0, g1[i] != zselect(g1, p2[i], -1)) for i in range(n)],
            )
        )
        s = s2
        parent, gid_p1, cfrom_p1, gid_p2, cfrom_p2 = p2, g1, cf1, g2, cf2

    res = s.check()
    witness_vars = [*parent, *gid_p1, *cfrom_p1, *gid_p2]
    if res == sat:
        ce = _extract_model_dict(s.model(), witness_vars)
        ce["steps"] = (
            "1. Pass sequences [s0, s1, s2] with forward links s0->s1 and s1->s2 (s2 is root). "
            "2. Pass 1 assigns s0.wardrobe_continuity_id=s1 (stale pre-sync parent), s1=s2, s2=s2 — splitting the chain. "
            "3. Pass 2 updates s0.wardrobe_continuity_id from s1 to s2 — non-idempotent. "
            "4. Self-parent (s0->s0) sets wardrobe_continued_from='s0', and a 3-cycle (s0->s1->s2->s0) oscillates group IDs every pass."
        )
        return {
            "id": "W2",
            "title": "continued_sync_acyclic_and_idempotent",
            "tool": "z3",
            "target": "storyboard/scene_wardrobe.py:synchronize_continued_wardrobe_sequences:59-98",
            "harm": "Forward-parent chains split continuity groups and change on re-sync; self-parents and cycles never converge.",
            "scope": "3-sequence explicit-parent graph over 2 sequential left-to-right passes",
            "passed": False,
            "finding": True,
            "counterexample": ce,
        }
    return {
        "id": "W2",
        "title": "continued_sync_acyclic_and_idempotent",
        "tool": "z3",
        "target": "storyboard/scene_wardrobe.py:synchronize_continued_wardrobe_sequences:59-98",
        "harm": "Forward-parent chains split continuity groups and change on re-sync; self-parents and cycles never converge.",
        "scope": "3-sequence explicit-parent graph over 2 sequential left-to-right passes",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_w3_catalog_manual_preservation_and_dedupe(
    *, mutate_drop_manual_guard: bool = False
) -> dict[str, Any]:
    """W3: reconcile_generated_assets never drops manual/upload catalog items, collapses
    scene assignments from non-manual items matching a manual/upload normalized description
    onto that manual/upload item ID, and prunes unassigned LLM duplicates.

    Models storyboard/wardrobe.py:210-264. Scope excludes stale tryon_path retention on collapse
    (verified directly as a separate finding in test_hypothesis_wardrobe_cast.py).
    """
    s = Solver()
    # Two items: item0 (manual/upload candidate) and item1 (assigned to scene0).
    src0 = Int("src0")
    src1 = Int("src1")
    s.add(src0 >= SRC_MANUAL, src0 <= SRC_INFERENCE)
    s.add(src1 >= SRC_MANUAL, src1 <= SRC_INFERENCE)

    norm_match = Bool("norm_match")
    item0_has_desc = Bool("item0_has_desc")
    item0_assigned_before = Bool("item0_assigned_before")
    item1_assigned_before = Bool("item1_assigned_before")
    # Whether item1 is assigned to scene0 before reconcile (item0 != item1).
    is_manual0 = Or(src0 == SRC_MANUAL, src0 == SRC_UPLOAD)
    is_manual1 = Or(src1 == SRC_MANUAL, src1 == SRC_UPLOAD)

    # lines 210-214: manual_by_description includes only manual/upload with non-empty description
    in_manual_map = And(is_manual0, item0_has_desc, norm_match)

    # lines 224-225: collapse assignment from item1 to item0 if item1 is non-manual and matches manual0
    collapses_to_0 = And(item1_assigned_before, Not(is_manual1), in_manual_map)
    item0_assigned_after = Or(item0_assigned_before, collapses_to_0)
    item1_assigned_after = And(item1_assigned_before, Not(collapses_to_0))

    # lines 253-264: retention filter
    def retained(src: Any, assigned_after: Any, dup_of_manual: Any) -> Any:
        is_man = Or(src == SRC_MANUAL, src == SRC_UPLOAD)
        if mutate_drop_manual_guard:
            # Broken variant: drop unassigned manual/upload items just like inference items.
            return assigned_after
        return Or(
            assigned_after,
            is_man,
            And(
                src != SRC_INFERENCE,
                Not(And(src == SRC_LLM, dup_of_manual)),
            ),
        )

    keep0 = retained(src0, item0_assigned_after, Bool("item0_dup_self"))
    keep1 = retained(src1, item1_assigned_after, in_manual_map)
    s.add(Bool("item0_dup_self") == False)  # noqa: E712

    viol_drop_manual0 = And(is_manual0, Not(keep0))
    viol_drop_manual1 = And(is_manual1, Not(keep1))
    viol_no_collapse = And(
        item1_assigned_before,
        src1 == SRC_LLM,
        is_manual0,
        item0_has_desc,
        norm_match,
        Not(collapses_to_0),
    )
    viol_keep_unassigned_llm_dup = And(
        src1 == SRC_LLM,
        Not(item1_assigned_after),
        in_manual_map,
        keep1,
    )

    s.add(Or(viol_drop_manual0, viol_drop_manual1, viol_no_collapse, viol_keep_unassigned_llm_dup))
    res = s.check()
    if res == sat:
        return {
            "id": "W3",
            "title": "wardrobe_catalog_manual_preservation_and_dedupe",
            "tool": "z3",
            "target": "storyboard/wardrobe.py:ensure_wardrobe_catalog, reconcile_generated_assets:210-264",
            "harm": "Reconciliation could drop human-authored manual/upload wardrobe items or leave duplicate LLM entries active.",
            "scope": "2-item symbolic catalog (all sources, assignment states, normalized description match); excludes stale tryon_path retention on collapse",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(),
                [src0, src1, norm_match, item0_has_desc, item0_assigned_before, item1_assigned_before, collapses_to_0, keep0, keep1],
            ),
        }
    return {
        "id": "W3",
        "title": "wardrobe_catalog_manual_preservation_and_dedupe",
        "tool": "z3",
        "target": "storyboard/wardrobe.py:ensure_wardrobe_catalog, reconcile_generated_assets:210-264",
        "harm": "Reconciliation could drop human-authored manual/upload wardrobe items or leave duplicate LLM entries active.",
        "scope": "2-item symbolic catalog (all sources, assignment states, normalized description match); excludes stale tryon_path retention on collapse",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_w4_face_visibility_lock_precedence(
    *, mutate_swap_beat_scene: bool = False
) -> dict[str, Any]:
    """W4: resolve_face_visibility_lock obeys strict beat > scene > character precedence,
    and False/missing/empty-string values never create a lock.

    Models storyboard/character_locks.py:13-53 exhaustively across lock field states.
    """
    s = Solver()
    beat_state = Int("beat_state")
    scene_state = Int("scene_state")
    char_state = Int("char_state")
    for v in (beat_state, scene_state, char_state):
        s.add(v >= LOCK_MISSING, v <= LOCK_CUSTOM_STR)

    def to_out(state: Any) -> Any:
        return If(
            state == LOCK_TRUE_BOOL,
            OUT_DEFAULT,
            If(state == LOCK_CUSTOM_STR, OUT_CUSTOM, OUT_NONE),
        )

    def active(state: Any) -> Any:
        return Or(state == LOCK_TRUE_BOOL, state == LOCK_CUSTOM_STR)

    if mutate_swap_beat_scene:
        # Broken variant: check scene before beat.
        order = ((SCOPE_SCENE, scene_state), (SCOPE_BEAT, beat_state))
    else:
        order = ((SCOPE_BEAT, beat_state), (SCOPE_SCENE, scene_state))

    actual_scope = If(
        active(order[0][1]),
        order[0][0],
        If(active(order[1][1]), order[1][0], If(active(char_state), SCOPE_CHAR, SCOPE_NONE)),
    )
    actual_out = If(
        active(order[0][1]),
        to_out(order[0][1]),
        If(active(order[1][1]), to_out(order[1][1]), to_out(char_state)),
    )

    spec_scope = If(
        active(beat_state),
        SCOPE_BEAT,
        If(active(scene_state), SCOPE_SCENE, If(active(char_state), SCOPE_CHAR, SCOPE_NONE)),
    )
    spec_out = If(
        active(beat_state),
        to_out(beat_state),
        If(active(scene_state), to_out(scene_state), to_out(char_state)),
    )

    viol_precedence = Or(actual_scope != spec_scope, actual_out != spec_out)
    viol_falsy_lock = And(
        Not(active(beat_state)),
        Not(active(scene_state)),
        Not(active(char_state)),
        Or(actual_scope != SCOPE_NONE, actual_out != OUT_NONE),
    )

    s.add(Or(viol_precedence, viol_falsy_lock))
    res = s.check()
    if res == sat:
        return {
            "id": "W4",
            "title": "face_visibility_lock_precedence",
            "tool": "z3",
            "target": "storyboard/character_locks.py:resolve_face_visibility_lock:13-53",
            "harm": "A broader scene/character lock could override a beat-level decision, or False/empty values could inject a bogus lock.",
            "scope": "Exhaustive over all 5 lock states across beat, scene, and character scopes",
            "passed": False,
            "finding": True,
            "counterexample": _extract_model_dict(
                s.model(), [beat_state, scene_state, char_state, actual_scope, actual_out, spec_scope, spec_out]
            ),
        }
    return {
        "id": "W4",
        "title": "face_visibility_lock_precedence",
        "tool": "z3",
        "target": "storyboard/character_locks.py:resolve_face_visibility_lock:13-53",
        "harm": "A broader scene/character lock could override a beat-level decision, or False/empty values could inject a bogus lock.",
        "scope": "Exhaustive over all 5 lock states across beat, scene, and character scopes",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def _check_w5_active_cast_establishing_and_spans(
    *,
    mutate_drop_span_containment: bool = False,
    mutate_drop_typo_gate: bool = False,
) -> dict[str, Any]:
    """W5: Combined active-cast resolution invariants:
      (a) _mention_spans suppresses a shorter nested name inside a longer accepted span;
      (b) _typo_canonical maps only rare names (len >= 6, scene_count <= 1, dialogue_count <= 2)
          that are 1 edit from a lead (scene_count >= 5) with a distinct digit-stripped stem;
      (c) _scene_frame_cast excludes cast on unpopulated establishing beats even when an earlier
          beat in the same sequence populated `present`.

    Models storyboard/codex_prompt_compiler.py:56-71, 86-108, 145-153, 586-589.
    """
    s = Solver()

    # --- (a) Nested mention span dominance (codex_prompt_compiler.py:66-69) ---
    long_start = Int("long_start")
    long_end = Int("long_end")
    short_start = Int("short_start")
    short_end = Int("short_end")
    s.add(long_start >= 0, long_end > long_start, long_end <= 40)
    s.add(short_start >= long_start, short_end <= long_end, short_end > short_start)
    s.add((short_end - short_start) < (long_end - long_start))

    if mutate_drop_span_containment:
        short_accepted = Bool("short_accepted_mut")
        s.add(short_accepted == True)  # noqa: E712
    else:
        # Since (long_start, -long_len) sorts before (short_start, -short_len),
        # line 67 rejects short whenever short_start >= long_start and short_end <= long_end.
        short_accepted = Not(And(short_start >= long_start, short_end <= long_end))
    viol_nested_span = short_accepted

    # --- (b) Typo canonical eligibility (codex_prompt_compiler.py:92-104) ---
    rare_len = Int("rare_len")
    rare_scenes = Int("rare_scenes")
    rare_dialogues = Int("rare_dialogues")
    lead_scenes = Int("lead_scenes")
    edit_dist = Int("edit_dist")
    same_alpha_stem = Bool("same_alpha_stem")
    s.add(rare_len >= 1, rare_len <= 20)
    s.add(rare_scenes >= 0, rare_scenes <= 10)
    s.add(rare_dialogues >= 0, rare_dialogues <= 10)
    s.add(lead_scenes >= 0, lead_scenes <= 10)
    s.add(edit_dist >= 0, edit_dist <= 5)

    if mutate_drop_typo_gate:
        typo_maps = And(edit_dist == 1, Not(same_alpha_stem))
    else:
        typo_maps = And(
            rare_len >= 6,
            rare_scenes <= 1,
            rare_dialogues <= 2,
            lead_scenes >= 5,
            Not(same_alpha_stem),
            edit_dist == 1,
        )
    viol_typo_gate = And(
        typo_maps,
        Or(
            rare_len < 6,
            rare_scenes > 1,
            rare_dialogues > 2,
            lead_scenes < 5,
            same_alpha_stem,
            edit_dist != 1,
        ),
    )

    # --- (c) Unpopulated establishing beat exclusion (codex_prompt_compiler.py:586-589) ---
    is_unpop_est = Bool("is_unpop_est")
    focus_nonempty = Bool("focus_nonempty")
    present_nonempty = Bool("present_nonempty")
    opening_nonempty = Bool("opening_nonempty")
    is_remote = Bool("is_remote")

    # Line 586: frame = focus + [cid for cid in present if cid not in focus and cid not in observers]
    # (simplified with observers empty to test upper bound on cast leakage)
    frame_after_586 = Or(focus_nonempty, present_nonempty)
    # Line 587: if not frame and not remote and not is_unpopulated_establishing(row): frame = list(opening)
    frame_after_589 = If(
        And(Not(frame_after_586), Not(is_remote), Not(is_unpop_est)),
        opening_nonempty,
        frame_after_586,
    )
    # Property: an unpopulated establishing beat with no on-camera focus should yield an empty cast.
    # For mutation tests of (a) or (b), isolate the mutated sub-property so it proves its own catch.
    if mutate_drop_span_containment:
        s.add(viol_nested_span)
    elif mutate_drop_typo_gate:
        s.add(viol_typo_gate)
    else:
        viol_unpop_est_leak = And(is_unpop_est, Not(focus_nonempty), frame_after_589)
        s.add(Or(viol_nested_span, viol_typo_gate, viol_unpop_est_leak))

    res = s.check()
    if res == sat:
        ce = _extract_model_dict(
            s.model(),
            [
                long_start,
                long_end,
                short_start,
                short_end,
                rare_len,
                rare_scenes,
                rare_dialogues,
                lead_scenes,
                edit_dist,
                same_alpha_stem,
                is_unpop_est,
                focus_nonempty,
                present_nonempty,
                opening_nonempty,
                is_remote,
                frame_after_589,
            ],
        )
        if not mutate_drop_span_containment and not mutate_drop_typo_gate:
            ce["steps"] = (
                "1. Beat 1 in seq s1 puts MAYA on screen (e.g., coverage='MS', action='MAYA walks down the street.'), setting present=['c1']. "
                "2. Beat 2 in the same seq s1 is an unpopulated establishing beat (coverage='establishing', action='Rain falls on the empty neon street.', no speaker/dialogue/people cue). "
                "3. is_unpopulated_establishing(beat2) returns True, yet _scene_frame_cast line 586 populates frame from present=['c1'] and line 587 skips its unpopulated-establishing guard because frame is non-empty. "
                "4. resolve_active_character_ids returns ['c1'] instead of []."
            )
        return {
            "id": "W5",
            "title": "active_cast_establishing_and_span_dominance",
            "tool": "z3",
            "target": "storyboard/codex_prompt_compiler.py:_mention_spans, _typo_canonical, is_unpopulated_establishing, _scene_frame_cast:586-589",
            "harm": "An unpopulated establishing beat after a populated beat leaks the prior scene cast into an empty establishing shot.",
            "scope": "Nested spans in [0,40]; typo counts in [0,10], edit_dist in [0,5]; single-beat establishing transition with observers empty",
            "passed": False,
            "finding": True,
            "counterexample": ce,
        }
    return {
        "id": "W5",
        "title": "active_cast_establishing_and_span_dominance",
        "tool": "z3",
        "target": "storyboard/codex_prompt_compiler.py:_mention_spans, _typo_canonical, is_unpopulated_establishing, _scene_frame_cast:586-589",
        "harm": "An unpopulated establishing beat after a populated beat leaks the prior scene cast into an empty establishing shot.",
        "scope": "Nested spans in [0,40]; typo counts in [0,10], edit_dist in [0,5]; single-beat establishing transition with observers empty",
        "passed": True,
        "finding": False,
        "counterexample": None,
    }


def run_all() -> list[dict[str, Any]]:
    return [
        _check_w1_continued_scene_heading_recognition(),
        _check_w2_continued_sync_acyclic_and_idempotent(),
        _check_w3_catalog_manual_preservation_and_dedupe(),
        _check_w4_face_visibility_lock_precedence(),
        _check_w5_active_cast_establishing_and_spans(),
    ]


def run_mutation_self_checks() -> list[dict[str, Any]]:
    """Prove every passing check (and passing sub-properties of W5) fails when mutated."""
    cases = [
        ("W3_mut", "drop_manual_retention_guard", _check_w3_catalog_manual_preservation_and_dedupe(mutate_drop_manual_guard=True)),
        ("W4_mut", "swap_beat_and_scene_precedence", _check_w4_face_visibility_lock_precedence(mutate_swap_beat_scene=True)),
        ("W5a_mut", "drop_nested_span_containment", _check_w5_active_cast_establishing_and_spans(mutate_drop_span_containment=True)),
        ("W5b_mut", "drop_typo_scene_count_gate", _check_w5_active_cast_establishing_and_spans(mutate_drop_typo_gate=True)),
    ]
    out = []
    for mid, label, result in cases:
        out.append(
            {
                "id": mid,
                "mutation": label,
                "caught": not result["passed"],
                "counterexample": result["counterexample"],
            }
        )
    return out


if __name__ == "__main__":
    for row in run_all():
        status = "PASS" if row["passed"] else "FAIL (FINDING)"
        detail = row["counterexample"] if not row["passed"] else "unsat (holds)"
        print(f"[{status}] {row['id']} {row['title']}: {detail}")
    print("\n--- Mutation Self-Checks ---")
    for mut in run_mutation_self_checks():
        tag = "CAUGHT" if mut["caught"] else "MISSED"
        print(f"[{tag}] {mut['id']} {mut['mutation']}")
