"""Tests for storyboard runner, look resolve, and assemble-by-sequence helpers."""
from __future__ import annotations

import json
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SCRIPTBOX_STORY_PACK_DIR"] = str(Path(__file__).resolve().parent / "fixtures" / "story_pack")

from storyboard.generation_repair import (  # noqa: E402
    existing_repair_source,
    reconcile_generation_assets,
)
from storyboard.review_checkpoint import (  # noqa: E402
    DEFAULT_REVIEW_GATES,
    acquire_pilot_generation_permit,
    acquire_pilot_reconciler_lease,
    approve_pilot_review,
    authorize_full_review,
    assert_pilot_release_allowed,
    claim_pilot_candidates,
    configure_repair_experiment,
    configure_diagnostic_pilot,
    diagnostic_pilot_status,
    initialize_pilot_review,
    load_pilot_review,
    next_review_item,
    plan_read_only_review_phases,
    pilot_review_summary,
    record_repaired_selected,
    record_review_failure,
    record_pilot_generation_outcome,
    record_pilot_generation_observation,
    record_pilot_review_calibration,
    record_pilot_candidate_failure,
    record_verified_unchanged,
    repair_experiment_status,
    recover_stale_pilot_reservations,
    reconcile_review_requirements,
    register_pilot_candidate,
    release_review_candidates,
    release_pilot_generation_permit,
    release_pilot_reconciler_lease,
    reserve_pilot_candidate,
    reopen_review,
    review_summary,
    select_review_batch,
    select_pilot_candidate_claims,
    stage_pilot_worker_result,
    validate_pilot_candidate,
    verify_pilot_baseline,
)
from storyboard.youtube_look_refs import (  # noqa: E402
    additional_timestamps,
    apply_look_selection,
    compute_timestamps,
    resolve_look_package,
    write_session_meta,
    write_timestamps_list,
)
from storyboard.image_providers import load_generation_reference_records  # noqa: E402


class LookResolveTests(unittest.TestCase):
    def test_known_movie_matches_preset(self) -> None:
        resolved = resolve_look_package(
            movie_name="96",
            mood="noir",
            style_templates=[
                {"id": "96", "movie_name": "96", "name": "96", "prompt_clauses": ["warm"]}
            ],
        )
        self.assertEqual(resolved["kind"], "preset")
        self.assertEqual(resolved["style"]["id"], "96")

    def test_custom_mood_builds_clauses(self) -> None:
        resolved = resolve_look_package(
            movie_name="Blade Runner",
            mood="noir",
            style_templates=[],
        )
        self.assertEqual(resolved["kind"], "custom")
        clauses = resolved["style"]["prompt_clauses"]
        self.assertTrue(any("Blade Runner" in c for c in clauses))
        self.assertTrue(any("noir" in c.lower() or "shadow" in c.lower() for c in clauses))


    def test_compute_timestamps_batch_of_ten(self) -> None:
        times = compute_timestamps(200.0, None, 10)
        self.assertEqual(len(times), 10)
        self.assertEqual(len(set(times)), 10)

    def test_additional_timestamps_avoid_used(self) -> None:
        used = compute_timestamps(300.0, None, 10)
        more = additional_timestamps(300.0, used, 10, None)
        self.assertEqual(len(more), 10)
        for t in more:
            self.assertTrue(all(abs(t - u) > 0.05 for u in used))

    def test_apply_look_selection_copies_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            sid = "a" * 32
            session = assets / "look_sessions" / sid
            session.mkdir(parents=True)
            write_session_meta(
                session,
                youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                duration=120.0,
                interval_seconds=None,
                movie_name="Demo Film",
            )
            times = [10.0, 20.0, 30.0, 40.0, 50.0]
            write_timestamps_list(session, times)
            for i in range(5):
                (session / f"raw_{i}.jpg").write_bytes(b"jpeg-bytes-" + bytes([i]))
            out = apply_look_selection(
                assets, sid, [4, 1, 0], movie_name="Demo Film"
            )
            self.assertEqual(len(out["paths"]), 3)
            for rel in out["paths"]:
                self.assertTrue((assets / rel).is_file())
            self.assertEqual(out["selected_indices"], [4, 1, 0])

    def test_look_refs_default_not_sent_as_image_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            look = root / "look_refs" / "demo"
            look.mkdir(parents=True)
            (look / "01.jpg").write_bytes(b"look-jpeg")
            with patch("storyboard.prepro_store.assets_dir", lambda _pid: root), patch.dict(
                "os.environ", {"PREPRO_LOOK_REFS_AS_IMAGES": ""}, clear=False
            ):
                records = load_generation_reference_records(
                    "lookproj1",
                    {
                        "aesthetic": {
                            "look_ref_paths": ["look_refs/demo/01.jpg"],
                            "look_refs_as_images": False,
                        },
                        "shot_plan": {"shots": [{"id": "s1", "sequence_id": "q1"}]},
                        "bible": {"characters": [], "locations": []},
                    },
                    {"id": "s1", "sequence_id": "q1", "character_ids": []},
                )
            roles = [r["role"] for r in records]
            self.assertFalse(any("look" in r.lower() for r in roles))

class GenerationRecoveryTests(unittest.TestCase):
    def test_recovery_promotes_orphan_candidate_only_to_pending_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            candidate = root / "shots" / "beat_001" / "candidates" / "attempt_1.png"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"candidate" * 300)
            bundle = {
                "shot_plan": {
                    "shots": [
                        {"id": "beat_001", "beat_order": 1, "sequence_id": "seq_1"},
                        {"id": "beat_002", "beat_order": 2, "sequence_id": "seq_1"},
                    ]
                }
            }
            with patch("storyboard.generation_repair.assets_dir", return_value=root):
                repaired, report = reconcile_generation_assets("project", bundle)
                source = existing_repair_source("project", "beat_001")
            shots = repaired["shot_plan"]["shots"]
            self.assertEqual(shots[0]["status"], "pending_review_recovered")
            self.assertNotEqual(shots[0]["status"], "accepted")
            self.assertEqual(report["checkpoint"]["next_pending_beat"], "beat_001")
            self.assertEqual(report["recovered_beats"], ["beat_001"])
            self.assertIsNotNone(source)
            self.assertTrue((root / "shots" / "beat_001" / "pending.png").is_file())


class SecondPassReviewTests(unittest.TestCase):
    @staticmethod
    def png(color: str) -> bytes:
        from PIL import Image
        from io import BytesIO

        output = BytesIO()
        Image.new("RGB", (1600, 900), color).save(output, format="PNG")
        return output.getvalue()

    def test_batch_selection_is_ordered_bounded_and_skips_same_run_failures(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": f"beat_{number:03d}",
                    "beat_order": number,
                    "sequence_id": "seq_a",
                    "status": "pending",
                    "last_attempt_run": "batch-1" if number == 2 else None,
                }
                for number in range(12, 0, -1)
            ]
        }
        selected = select_review_batch(checkpoint, run_id="batch-1")
        self.assertEqual(len(selected), 10)
        self.assertEqual(
            [item["beat_order"] for item in selected],
            [1, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        )
        with self.assertRaises(ValueError):
            select_review_batch(checkpoint, run_id="batch-1", max_items=11)

    def test_parallel_phases_separate_adjacent_or_tightly_linked_beats(self) -> None:
        batch = [
            {"beat_id": "a1", "beat_order": 1, "sequence_id": "a"},
            {"beat_id": "a2", "beat_order": 2, "sequence_id": "a"},
            {"beat_id": "b1", "beat_order": 3, "sequence_id": "b"},
            {"beat_id": "c1", "beat_order": 4, "sequence_id": "c", "continuity_group": "linked"},
            {"beat_id": "d1", "beat_order": 8, "sequence_id": "d", "continuity_group": "linked"},
        ]
        phases = plan_read_only_review_phases(batch)
        self.assertTrue(all(len(phase) <= 3 for phase in phases))
        positions = {
            item["beat_id"]: phase_index
            for phase_index, phase in enumerate(phases)
            for item in phase
        }
        self.assertNotEqual(positions["a1"], positions["a2"])
        self.assertNotEqual(positions["c1"], positions["d1"])

    def test_verified_unchanged_records_hash_without_replacing_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            original = self.png("navy")
            selected.write_bytes(original)
            shots = [{"id": "beat_001", "beat_order": 1, "sequence_id": "seq_1"}]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = record_verified_unchanged(
                    "project", shots, "beat_001", run_id="review-1", note="all checks pass"
                )
            self.assertEqual(selected.read_bytes(), original)
            self.assertEqual(review_summary(checkpoint)["verified_unchanged"], 1)
            self.assertEqual(checkpoint["beats"][0]["outcome"], "verified_unchanged")
            event = json.loads((root / "review_ledger.jsonl").read_text().strip())
            self.assertEqual(event["outcome"], "verified_unchanged")
            self.assertEqual(event["saved_sha256"], checkpoint["beats"][0]["saved_sha256"])

    def test_failed_review_stays_pending_and_skips_same_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = [
                {"id": "beat_001", "beat_order": 1},
                {"id": "beat_002", "beat_order": 2},
            ]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = record_review_failure(
                    "project", shots, "beat_001", run_id="review-1", stage="visual_qa", error="wrong grooming"
                )
            self.assertEqual(checkpoint["beats"][0]["status"], "pending")
            self.assertEqual(next_review_item(checkpoint, run_id="review-1")["beat_id"], "beat_002")
            self.assertEqual(checkpoint["beats"][0]["consecutive_failures"], 1)
            self.assertEqual(next_review_item(checkpoint, run_id="review-2")["beat_id"], "beat_002")
            self.assertEqual(
                select_review_batch(checkpoint, run_id="review-2", max_items=1)[0]["beat_id"],
                "beat_002",
            )
            self.assertEqual(review_summary(checkpoint)["next_pending_beat"], "beat_001")

    def test_replayed_failure_in_same_run_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = [{"id": "beat_001", "beat_order": 1}]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                first = record_review_failure(
                    "project",
                    shots,
                    "beat_001",
                    run_id="review-1",
                    stage="candidate_validation",
                    error="wrong aspect ratio",
                )
                replayed = record_review_failure(
                    "project",
                    shots,
                    "beat_001",
                    run_id="review-1",
                    stage="candidate_validation",
                    error="wrong aspect ratio",
                )
            self.assertEqual(first, replayed)
            self.assertEqual(replayed["beats"][0]["attempts"], 1)
            self.assertEqual(replayed["beats"][0]["consecutive_failures"], 1)
            events = (root / "review_ledger.jsonl").read_text().splitlines()
            self.assertEqual(len(events), 1)
            self.assertEqual(json.loads(events[0])["outcome"], "attempt_failed_pending")

    def test_failed_generation_records_unpromoted_raster_without_candidate_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            provider_output = Path(tmp) / "provider-output.png"
            provider_output.write_bytes(self.png("purple"))
            shots = [{"id": "beat_001", "beat_order": 1}]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = record_review_failure(
                    "project",
                    shots,
                    "beat_001",
                    run_id="review-1",
                    stage="generation",
                    error="visual gates failed before candidate promotion",
                    unpromoted_audit_raster=provider_output,
                )

            evidence = checkpoint["beats"][0]["error"]["unpromoted_audit_evidence"]
            self.assertEqual(evidence["path"], str(provider_output))
            self.assertEqual(evidence["dimensions"], [1600, 900])
            self.assertTrue(evidence["aspect_valid"])
            self.assertFalse(evidence["promoted"])
            self.assertFalse((root / "pilot_review" / "candidates").exists())
            event = json.loads((root / "review_ledger.jsonl").read_text().splitlines()[0])
            self.assertFalse(event["candidate_created"])
            self.assertEqual(event["unpromoted_audit_evidence"]["sha256"], evidence["sha256"])
            provider_output.unlink()
            self.assertEqual(
                checkpoint["beats"][0]["error"]["unpromoted_audit_evidence"]["sha256"],
                evidence["sha256"],
            )

    def test_repair_keeps_first_source_backup_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            original = self.png("navy")
            first = self.png("maroon")
            second = self.png("olive")
            selected.write_bytes(original)
            shots = [{"id": "beat_001", "beat_order": 1}]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = record_repaired_selected(
                    "project", shots, "beat_001", first, run_id="review-1", note="first repair"
                )
                checkpoint = reopen_review(
                    "project", shots, "beat_001", run_id="review-2", reason="user found another defect"
                )
                checkpoint = record_repaired_selected(
                    "project", shots, "beat_001", second, run_id="review-3", note="second repair"
                )
            backup = root / "shots" / "beat_001" / "review_history" / "original_before_second_pass.png"
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(selected.read_bytes(), second)
            self.assertEqual(checkpoint["beats"][0]["outcome"], "repaired")
            self.assertTrue(Path(checkpoint["beats"][0]["rejected_version_path"]).is_file())

    def test_mandatory_regeneration_policy_blocks_verified_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            selected = root / "shots" / "beat_001" / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(self.png("navy"))
            shots = [{
                "id": "beat_001",
                "beat_order": 1,
                "review_requirement": {
                    "mode": "must_regenerate",
                    "policy_id": "identity-lock-v2",
                    "reason": "mapped identity standard tightened",
                },
            }]
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                with self.assertRaisesRegex(ValueError, "requires a regenerated candidate"):
                    record_verified_unchanged(
                        "project", shots, "beat_001", run_id="review-1", note="looks usable"
                    )

    def test_changed_review_policy_reopens_completed_beats_in_order_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = [
                {"id": "beat_002", "beat_order": 2},
                {"id": "beat_001", "beat_order": 1},
            ]
            for shot in shots:
                selected = root / "shots" / shot["id"] / "selected.png"
                selected.parent.mkdir(parents=True)
                selected.write_bytes(self.png("navy"))
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                record_verified_unchanged(
                    "project", shots, "beat_001", run_id="review-1", note="old policy pass"
                )
                record_verified_unchanged(
                    "project", shots, "beat_002", run_id="review-1", note="old policy pass"
                )
                tightened = [
                    {
                        **shot,
                        "review_requirement": {
                            "mode": "must_regenerate",
                            "policy_id": "identity-lock-v2",
                            "reason": "mapped identity and grooming standard tightened",
                        },
                    }
                    for shot in shots
                ]
                checkpoint = reconcile_review_requirements(
                    "project", tightened, run_id="review-2"
                )
                checkpoint = reconcile_review_requirements(
                    "project", tightened, run_id="review-3"
                )
            self.assertEqual(review_summary(checkpoint)["pending"], 2)
            self.assertTrue(all(item["review_policy_id"] == "identity-lock-v2" for item in checkpoint["beats"]))
            events = [json.loads(line) for line in (root / "review_ledger.jsonl").read_text().splitlines()]
            reopened = [event for event in events if event["outcome"] == "user_reopened_pending"]
            self.assertEqual([event["beat_id"] for event in reopened], ["beat_001", "beat_002"])
            self.assertTrue(all(event["review_policy_id"] == "identity-lock-v2" for event in reopened))


class PilotReviewTests(unittest.TestCase):
    @staticmethod
    def png(color: str, size: tuple[int, int] = (1600, 900)) -> bytes:
        from PIL import Image
        from io import BytesIO

        output = BytesIO()
        Image.new("RGB", size, color).save(output, format="PNG")
        return output.getvalue()

    def setup_assets(self, root: Path, count: int = 3) -> list[dict]:
        shots = []
        for number in range(1, count + 1):
            beat_id = f"beat_{number:03d}"
            selected = root / "shots" / beat_id / "selected.png"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(self.png(f"#{number:02x}2244"))
            shots.append(
                {
                    "id": beat_id,
                    "beat_order": number,
                    "sequence_id": "seq_1",
                    "continuity_group": "scene_1",
                }
            )
        return shots

    @staticmethod
    def review(beat_id: str, run_id: str, verdict: str = "pass") -> dict:
        return {
            "beat_id": beat_id,
            "run_id": run_id,
            "prompt": "exact compiled prompt",
            "reference_records": [
                {"role": "canonical identity", "path": "/private/reference.png"}
            ],
            "neighbors_inspected": ["beat_001", "beat_003"],
            "gates": dict.fromkeys(DEFAULT_REVIEW_GATES, "pass"),
            "verdict": verdict,
            "issues": [] if verdict == "pass" else ["complete review issue"],
        }

    def test_initialization_is_explicit_non_resettable_and_baseline_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            metadata = Path(tmp) / "policy.json"
            metadata.write_text('{"version": 1}')
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                with self.assertRaisesRegex(ValueError, "explicitly"):
                    load_pilot_review("project")
                checkpoint = initialize_pilot_review(
                    "project",
                    shots,
                    pilot_beat_ids=["beat_001"],
                    baseline_metadata_files=[metadata],
                    free_space_reserve=0,
                )
                with self.assertRaisesRegex(ValueError, "reset is not permitted"):
                    initialize_pilot_review(
                        "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                    )
                integrity = verify_pilot_baseline("project")
            self.assertFalse(checkpoint["pilot_approved"])
            self.assertTrue(integrity["original_baseline_unchanged"])
            self.assertEqual(pilot_review_summary(checkpoint)["candidates_generated"], 0)

    def test_one_candidate_per_run_and_both_neighbors_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_002"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_002", run_id="pilot-1")
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    reserve_pilot_candidate("project", "beat_002", run_id="pilot-1")
                review = self.review("beat_002", "pilot-1")
                review["neighbors_inspected"] = ["beat_001"]
                with self.assertRaisesRegex(ValueError, "both adjacent"):
                    register_pilot_candidate(
                        "project", "beat_002", self.png("navy"), review,
                        run_id="pilot-1", free_space_reserve=0,
                    )

    def test_candidate_preflight_is_strict_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            candidate = self.png("navy")
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_001", run_id="preflight-1")
                review = self.review("beat_001", "preflight-1")
                review["neighbors_inspected"] = []
                review["gate_evidence"] = {"identity": "matched canonical portrait"}
                manifest = root / "pilot_review" / "manifest.json"
                before = manifest.read_bytes()
                result = validate_pilot_candidate(
                    "project", "beat_001", candidate, review, run_id="preflight-1"
                )
                self.assertEqual(manifest.read_bytes(), before)
                self.assertFalse(result["state_mutated"])
                bad_gates = dict(review)
                bad_gates["gates"] = dict(review["gates"])
                bad_gates["gates"]["identity"] = "pass — matched canonical portrait"
                with self.assertRaisesRegex(ValueError, "gate"):
                    validate_pilot_candidate(
                        "project", "beat_001", candidate, bad_gates, run_id="preflight-1"
                    )
                alias_only = dict(review)
                alias_only["exact_prompt"] = alias_only.pop("prompt")
                with self.assertRaisesRegex(ValueError, "prompt field"):
                    validate_pilot_candidate(
                        "project", "beat_001", candidate, alias_only, run_id="preflight-1"
                    )
                checkpoint = load_pilot_review("project")
            self.assertEqual(
                checkpoint["beats"][0]["attempts_by_run"]["preflight-1"]["state"],
                "reserved",
            )

    def test_near_duplicate_of_prior_failure_cannot_pass_after_reencoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            failed = self.png("#553377")
            from PIL import Image
            from io import BytesIO

            image = Image.open(BytesIO(failed)).convert("RGB")
            pixels = image.load()
            pixels[0, 0] = (86, 51, 119)
            encoded = BytesIO()
            image.save(encoded, format="PNG", compress_level=1)
            retry = encoded.getvalue()
            self.assertNotEqual(hashlib.sha256(failed).digest(), hashlib.sha256(retry).digest())
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_001", run_id="failed-1")
                failed_review = self.review("beat_001", "failed-1", verdict="fail")
                failed_review["neighbors_inspected"] = []
                register_pilot_candidate(
                    "project", "beat_001", failed, failed_review,
                    run_id="failed-1", free_space_reserve=0,
                )
                reserve_pilot_candidate("project", "beat_001", run_id="retry-2")
                retry_review = self.review("beat_001", "retry-2", verdict="pass")
                retry_review["neighbors_inspected"] = []
                with self.assertRaisesRegex(ValueError, "near-duplicate of prior failed"):
                    validate_pilot_candidate(
                        "project", "beat_001", retry, retry_review, run_id="retry-2"
                    )

    def test_claims_oldest_retries_before_fresh_work_inside_shard(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": f"beat_{number:03d}",
                    "beat_order": number,
                    "status": "pending",
                    "audit_status": "repair_pending" if number in {2, 5, 9} else "not_reviewed",
                    "attempts_by_run": (
                        {"old": {"state": "reviewed", "reserved_at": stamp}}
                        if stamp
                        else {}
                    ),
                    "candidates": ([{"verdict": "fail"}] if stamp else []),
                    "error": ({"timestamp": stamp} if stamp else None),
                }
                for number, stamp in [
                    (1, ""),
                    (2, "2026-01-02T00:00:00Z"),
                    (5, "2026-01-01T00:00:00Z"),
                    (9, "2026-01-03T00:00:00Z"),
                    (12, ""),
                    (15, ""),
                ]
            ]
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=2, maximum_order=15
        )
        self.assertEqual(
            [(item["beat_id"], kind) for item, kind in selected],
            [
                ("beat_005", "retry"),
                ("beat_002", "retry"),
                ("beat_009", "retry"),
            ],
        )

        checkpoint["beats"][2]["attempts_by_run"]["active"] = {
            "state": "reserved",
            "reserved_at": "2026-01-04T00:00:00Z",
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=2, maximum_order=15
        )
        self.assertNotIn("beat_005", [item["beat_id"] for item, _ in selected])
        self.assertTrue(all(kind == "retry" for _, kind in selected))

    def test_diagnostic_pilot_counts_only_post_epoch_central_verdicts(self) -> None:
        checkpoint = {
            "diagnostic_strategy": {
                "strategy_epoch": "2026-10-25T01:45:00+00:00",
                "sample_size": 4,
                "minimum_pass_rate": 0.5,
                "max_claims_per_shard": 1,
            },
            "beats": [
                {
                    "candidates": [
                        {"verdict": "pass", "reviewed_at": "2026-10-25T01:44:59+00:00"},
                        {"verdict": "pass", "reviewed_at": "2026-10-25T01:45:01+00:00"},
                        {"verdict": "fail", "reviewed_at": "2026-10-25T01:45:02+00:00"},
                        {"verdict": "hold", "reviewed_at": "2026-10-25T01:45:03+00:00"},
                    ]
                }
            ],
        }
        status = diagnostic_pilot_status(checkpoint)
        self.assertEqual(status["adjudicated"], 3)
        self.assertTrue(status["claims_allowed"])
        checkpoint["beats"][0]["candidates"].append(
            {"verdict": "fail", "reviewed_at": "2026-10-25T01:45:04+00:00"}
        )
        status = diagnostic_pilot_status(checkpoint)
        self.assertEqual(status["pass_rate"], 0.25)
        self.assertFalse(status["claims_allowed"])

    def test_diagnostic_pilot_limits_claims_and_stops_below_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=3)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                checkpoint = configure_diagnostic_pilot(
                    "project",
                    strategy_epoch="2026-10-25T01:45:00Z",
                    sample_size=1,
                    minimum_pass_rate=0.5,
                )
                with self.assertRaisesRegex(ValueError, "diagnostic pilot shard limit"):
                    claim_pilot_candidates(
                        "project", run_id="two", minimum_order=1, maximum_order=3,
                        count=2, shard="A", lane_ids=["A1", "A2"],
                    )
                checkpoint["beats"][0]["candidates"] = [
                    {"verdict": "fail", "reviewed_at": "2026-10-25T01:45:01+00:00"}
                ]
                (root / "pilot_review" / "manifest.json").write_text(json.dumps(checkpoint))
                _, claimed = claim_pilot_candidates(
                    "project", run_id="stopped", minimum_order=1, maximum_order=3,
                    count=1, shard="A", lane_ids=["A1"],
                )
            self.assertEqual(claimed, [])

    def test_diagnostic_worker_report_requires_failure_specific_brief(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            candidate = self.png("purple")
            explicit = root / "explicit.png"
            explicit.parent.mkdir(parents=True, exist_ok=True)
            explicit.write_bytes(candidate)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                checkpoint = configure_diagnostic_pilot(
                    "project", strategy_epoch="2026-10-25T01:45:00Z"
                )
                _, claimed = claim_pilot_candidates(
                    "project", run_id="pilot-A-1", minimum_order=1, maximum_order=1,
                    count=1, shard="A", lane_ids=["A1"],
                )
                self.assertEqual(len(claimed), 1)
                report = {
                    "beat_id": "beat_001",
                    "run_id": "pilot-A-1",
                    "generation_provenance": {
                        "run_id": "pilot-A-1", "beat": "beat_001", "lane_id": "A1",
                        "tool_status": "completed", "explicit_tool_result": True,
                        "recovered_by_directory_scan": False,
                        "tool_result_path": str(explicit),
                        "tool_result_sha256": hashlib.sha256(candidate).hexdigest(),
                    },
                }
                with self.assertRaisesRegex(ValueError, "strategy epoch"):
                    stage_pilot_worker_result(
                        "project", "beat_001", candidate, report,
                        run_id="pilot-A-1", free_space_reserve=0,
                    )
                report.update(
                    strategy_epoch=checkpoint["diagnostic_strategy"]["strategy_epoch"],
                    primary_failure_category="identity",
                    secondary_failure_categories=["grooming"],
                    prior_failure_summary="Prior candidate missed the canonical face.",
                    prompt_delta="Prioritize canonical identity and negate the near-match.",
                    reference_strategy="Canonical portrait plus the accepted sequence anchor.",
                    sequence_anchor="beat_001 baseline and adjacent continuity",
                    invariants_preserved=["cast count", "screen direction"],
                )
                staged = stage_pilot_worker_result(
                    "project", "beat_001", candidate, report,
                    run_id="pilot-A-1", free_space_reserve=0,
                )
            self.assertTrue(Path(staged["report"]).is_file())

    def test_repair_experiment_is_fixed_cohort_single_lane_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=3)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                configure_repair_experiment(
                    "project",
                    experiment_id="hair-edit-1",
                    allowed_beat_ids=["beat_002", "beat_003"],
                    run_id_prefix="repair-hair-",
                    method="hair_only_edit",
                    max_candidates=2,
                )
                with self.assertRaisesRegex(ValueError, "unrelated run_id"):
                    claim_pilot_candidates(
                        "project", run_id="legacy", minimum_order=1, maximum_order=3,
                        count=1, shard="A", lane_ids=["A1"],
                    )
                with self.assertRaisesRegex(ValueError, "count 1"):
                    claim_pilot_candidates(
                        "project", run_id="repair-hair-first", minimum_order=1, maximum_order=3,
                        count=2, shard="A", lane_ids=["A1", "A2"],
                    )
                checkpoint, claimed = claim_pilot_candidates(
                    "project", run_id="repair-hair-first", minimum_order=1, maximum_order=3,
                    count=1, shard="A", lane_ids=["A1"],
                )
                self.assertEqual(claimed[0]["beat_id"], "beat_002")
                attempt = checkpoint["beats"][1]["attempts_by_run"]["repair-hair-first"]
                self.assertEqual(attempt["experiment_id"], "hair-edit-1")
                self.assertEqual(attempt["experiment_method"], "hair_only_edit")
                record_pilot_candidate_failure(
                    "project", "beat_002", run_id="repair-hair-first",
                    stage="generation", error="Definitive transport failure with no raster.",
                )
                stopped = repair_experiment_status(load_pilot_review("project"))
                self.assertEqual(stopped["state"], "stopped")
                with self.assertRaisesRegex(ValueError, "stopped"):
                    claim_pilot_candidates(
                        "project", run_id="repair-hair-second",
                        minimum_order=1, maximum_order=3,
                        count=1, shard="A", lane_ids=["A1"],
                    )

    def test_repair_experiment_requires_prior_pass_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=2)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            manifest = root / "pilot_review" / "manifest.json"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                configure_repair_experiment(
                    "project", experiment_id="method-1",
                    allowed_beat_ids=["beat_001", "beat_002"],
                    run_id_prefix="repair-", method="bounded_edit", max_candidates=2,
                )
                checkpoint, _ = claim_pilot_candidates(
                    "project", run_id="repair-first", minimum_order=1, maximum_order=2,
                    count=1, shard="A", lane_ids=["A1"],
                )
                item = checkpoint["beats"][0]
                item["attempts_by_run"]["repair-first"]["state"] = "reviewed"
                item["candidates"] = [
                    {"run_id": "repair-first", "verdict": "pass", "released": False}
                ]
                manifest.write_text(json.dumps(checkpoint))
                with self.assertRaisesRegex(ValueError, "awaits full pass and release"):
                    claim_pilot_candidates(
                        "project", run_id="repair-second", minimum_order=1, maximum_order=2,
                        count=1, shard="A", lane_ids=["A1"],
                    )
                checkpoint = load_pilot_review("project")
                checkpoint["beats"][0]["candidates"][0]["released"] = True
                checkpoint["beats"][0]["status"] = "complete"
                manifest.write_text(json.dumps(checkpoint))
                _, claimed = claim_pilot_candidates(
                    "project", run_id="repair-second", minimum_order=1, maximum_order=2,
                    count=1, shard="A", lane_ids=["A1"],
                )
                self.assertEqual(claimed[0]["beat_id"], "beat_002")

    def test_repair_experiment_uncertain_generation_latches_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                configure_repair_experiment(
                    "project", experiment_id="uncertain-1",
                    allowed_beat_ids=["beat_001"], run_id_prefix="repair-",
                    method="bounded_edit", max_candidates=1,
                )
                claim_pilot_candidates(
                    "project", run_id="repair-one", minimum_order=1, maximum_order=1,
                    count=1, shard="A", lane_ids=["A1"],
                )
                self.assertTrue(acquire_pilot_generation_permit(
                    "project", "beat_001", run_id="repair-one", lane_id="A1"
                )["acquired"])
                record_pilot_generation_observation(
                    "project", "beat_001", run_id="repair-one", lane_id="A1",
                    status="uncertain", detail="No trustworthy explicit result path.",
                )
                status = repair_experiment_status(load_pilot_review("project"))
                self.assertEqual(status["state"], "stopped")
                with self.assertRaisesRegex(ValueError, "stopped"):
                    acquire_pilot_generation_permit(
                        "project", "beat_001", run_id="repair-one", lane_id="A1"
                    )

    def test_review_calibration_is_append_only_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            supplied = root / "canonical.png"
            inspected = root / "neighbor.png"
            supplied.parent.mkdir(parents=True, exist_ok=True)
            supplied.write_bytes(b"canonical-reference")
            inspected.write_bytes(b"inspected-neighbor")
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_001", run_id="calibration-run")
                review = self.review("beat_001", "calibration-run", verdict="fail")
                review["gates"]["grooming"] = "fail"
                review["issues"] = ["Hair remains raised"]
                checkpoint = register_pilot_candidate(
                    "project", "beat_001", self.png("navy"), review,
                    run_id="calibration-run", free_space_reserve=0,
                )
                saved = checkpoint["beats"][0]["candidates"][0]
                history = Path(saved["report"])
                history_before = history.read_bytes()
                gates = {key: "pass" for key in DEFAULT_REVIEW_GATES}
                gates["grooming"] = "fail"
                gates["identity"] = "uncertain"
                report = record_pilot_review_calibration(
                    "project", "calibration-1", beat_id="beat_001",
                    candidate_path=Path(saved["path"]), candidate_sha256=saved["sha256"],
                    historical_reviews=[{"path": str(history), "sha256": hashlib.sha256(history_before).hexdigest()}],
                    corrections=[{"fields": ["gate_evidence.grooming"], "correction": "Earlier pass was unsupported."}],
                    gates=gates, gate_evidence={"grooming": "One visible defect remains."},
                    supplied_references=[{"role": "canonical_identity", "path": str(supplied), "sha256": hashlib.sha256(supplied.read_bytes()).hexdigest()}],
                    inspected_references=[{"role": "neighbor", "path": str(inspected), "sha256": hashlib.sha256(inspected.read_bytes()).hexdigest()}],
                    confirmed_visible_defects=[{"gate": "grooming", "description": "Raised hair"}],
                    intended_composition_preservation=True,
                )
                self.assertFalse(report["qualification"]["eligible_for_new_generation"])
                self.assertEqual(report["qualification"]["unresolved_gates"], ["identity"])
                self.assertEqual(history.read_bytes(), history_before)
                self.assertFalse(saved["released"])
                with self.assertRaisesRegex(ValueError, "immutable"):
                    record_pilot_review_calibration(
                        "project", "calibration-1", beat_id="beat_001",
                        candidate_path=Path(saved["path"]), candidate_sha256=saved["sha256"],
                        historical_reviews=[{"path": str(history), "sha256": hashlib.sha256(history_before).hexdigest()}],
                        corrections=[{"fields": ["issues[0]"], "correction": "Correction"}],
                        gates=gates, gate_evidence={},
                        supplied_references=[{"role": "canonical_identity", "path": str(supplied), "sha256": hashlib.sha256(supplied.read_bytes()).hexdigest()}],
                        inspected_references=[{"role": "neighbor", "path": str(inspected), "sha256": hashlib.sha256(inspected.read_bytes()).hexdigest()}],
                        confirmed_visible_defects=[{"gate": "grooming", "description": "Raised hair"}],
                    )

    def test_review_calibration_requires_every_non_target_gate_to_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            reference = root / "reference.png"
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_bytes(b"reference")
            reference_record = {"role": "canonical_identity", "path": str(reference), "sha256": hashlib.sha256(reference.read_bytes()).hexdigest()}
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review("project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0)
                reserve_pilot_candidate("project", "beat_001", run_id="calibration-run")
                review = self.review("beat_001", "calibration-run", verdict="fail")
                review["gates"]["grooming"] = "fail"
                review["issues"] = ["One grooming defect"]
                checkpoint = register_pilot_candidate("project", "beat_001", self.png("navy"), review, run_id="calibration-run", free_space_reserve=0)
                saved = checkpoint["beats"][0]["candidates"][0]
                history = Path(saved["report"])
                gates = {key: "pass" for key in DEFAULT_REVIEW_GATES}
                gates["grooming"] = "fail"
                report = record_pilot_review_calibration(
                    "project", "calibration-qualified", beat_id="beat_001",
                    candidate_path=Path(saved["path"]), candidate_sha256=saved["sha256"],
                    historical_reviews=[{"path": str(history), "sha256": hashlib.sha256(history.read_bytes()).hexdigest()}],
                    corrections=[{"fields": ["issues[0]"], "correction": "One verified defect."}],
                    gates=gates, gate_evidence={},
                    supplied_references=[reference_record], inspected_references=[reference_record],
                    confirmed_visible_defects=[{"gate": "grooming", "description": "Raised hair"}],
                    canonical_identity_approved=True,
                )
            self.assertTrue(report["qualification"]["fully_verified_single_defect"])
            self.assertTrue(report["qualification"]["eligible_for_new_generation"])

    def test_stale_reservations_recover_only_from_verified_central_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, 2)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001", "beat_002"]
                )
                with patch(
                    "storyboard.review_checkpoint.utc_now",
                    return_value="2026-10-17T00:00:00+00:00",
                ):
                    reserve_pilot_candidate("project", "beat_001", run_id="run-one")
                    reserve_pilot_candidate("project", "beat_002", run_id="run-two")
                staged = stage_pilot_worker_result(
                    "project",
                    "beat_001",
                    self.png("purple"),
                    {"beat_id": "beat_001", "run_id": "run-one", "verdict": "fail"},
                    run_id="run-one",
                    free_space_reserve=0,
                )
                with self.assertRaisesRegex(ValueError, "immutable"):
                    stage_pilot_worker_result(
                        "project",
                        "beat_001",
                        self.png("purple"),
                        {"beat_id": "beat_001", "run_id": "run-one", "verdict": "fail"},
                        run_id="run-one",
                        free_space_reserve=0,
                    )
                checkpoint, recoverable = recover_stale_pilot_reservations(
                    "project", now="2026-10-17T00:25:01+00:00"
                )

            self.assertEqual(recoverable[0]["beat_id"], "beat_001")
            self.assertEqual(recoverable[0]["sha256"], staged["sha256"])
            first = next(item for item in checkpoint["beats"] if item["beat_id"] == "beat_001")
            second = next(item for item in checkpoint["beats"] if item["beat_id"] == "beat_002")
            self.assertEqual(first["attempts_by_run"]["run-one"]["state"], "reserved")
            self.assertEqual(second["attempts_by_run"]["run-two"]["state"], "failed")
            self.assertEqual(second["audit_status"], "repair_pending")
            events = [
                json.loads(line)
                for line in (root / "pilot_review" / "ledger.jsonl").read_text().splitlines()
            ]
            recovery = [event for event in events if event.get("stage") == "stale_reservation_recovery"]
            self.assertEqual([event["beat_id"] for event in recovery], ["beat_002"])
            self.assertFalse(recovery[0]["candidate_created"])

    def test_claim_is_atomic_auditable_and_backfills_missing_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=3)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                checkpoint, claimed = claim_pilot_candidates(
                    "project",
                    run_id="full-claim-1",
                    minimum_order=1,
                    maximum_order=3,
                    shard="orders-1-3",
                )
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    reserve_pilot_candidate("project", "beat_001", run_id="full-claim-1")
            self.assertEqual(
                claimed,
                [
                    {"beat_id": "beat_001", "kind": "forward"},
                    {"beat_id": "beat_003", "kind": "forward"},
                ],
            )
            claimed_ids = {entry["beat_id"] for entry in claimed}
            self.assertTrue(all(
                item["attempts_by_run"]["full-claim-1"]["state"] == "reserved"
                for item in checkpoint["beats"]
                if item["beat_id"] in claimed_ids
            ))
            events = [
                json.loads(line)
                for line in (root / "pilot_review" / "ledger.jsonl").read_text().splitlines()
                if json.loads(line).get("outcome") == "reserved"
            ]
            self.assertEqual([event["beat_id"] for event in events], ["beat_001", "beat_003"])
            self.assertTrue(all(event["shard"] == "orders-1-3" for event in events))

    def test_durable_lanes_stage_independently_for_one_reconciler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=3)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                _, claimed = claim_pilot_candidates(
                    "project",
                    run_id="v3-l12-A-run",
                    minimum_order=1,
                    maximum_order=3,
                    shard="A",
                    lane_ids=["A1", "A2", "A3"],
                )
                self.assertEqual([entry["beat_id"] for entry in claimed], ["beat_001", "beat_003"])
                self.assertEqual([entry["lane_id"] for entry in claimed], ["A1", "A2"])
                second = self.png("blue")
                explicit = root / "explicit-beat-003.png"
                explicit.write_bytes(second)
                staged_second = stage_pilot_worker_result(
                    "project",
                    "beat_003",
                    second,
                    {
                        "beat_id": "beat_003",
                        "run_id": "v3-l12-A-run",
                        "generation_provenance": {
                            "run_id": "v3-l12-A-run",
                            "beat": "beat_003",
                            "lane_id": "A2",
                            "tool_status": "completed",
                            "explicit_tool_result": True,
                            "recovered_by_directory_scan": False,
                            "tool_result_path": str(explicit),
                            "tool_result_sha256": hashlib.sha256(second).hexdigest(),
                        },
                    },
                    run_id="v3-l12-A-run",
                    free_space_reserve=0,
                )
            self.assertTrue(Path(staged_second["candidate"]).is_file())

    def test_claim_requires_owner_and_blocks_active_range_or_unreleased_hold(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": "beat_001",
                    "beat_order": 1,
                    "sequence_id": "seq_a",
                    "status": "pending",
                    "audit_status": "pilot_review_pending",
                    "attempts_by_run": {},
                    "candidates": [{"verdict": "hold", "released": False}],
                },
                {
                    "beat_id": "beat_004",
                    "beat_order": 4,
                    "sequence_id": "seq_b",
                    "status": "pending",
                    "audit_status": "not_reviewed",
                    "attempts_by_run": {
                        "active": {"state": "reserved", "reserved_at": "2026-01-01T00:00:00Z"}
                    },
                    "candidates": [],
                },
                {
                    "beat_id": "beat_007",
                    "beat_order": 7,
                    "sequence_id": "seq_c",
                    "status": "pending",
                    "audit_status": "not_reviewed",
                    "attempts_by_run": {},
                    "candidates": [],
                },
            ]
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=1, maximum_order=7, count=1, retry_count=0
        )
        self.assertEqual(
            [(item["beat_id"], kind) for item, kind in selected],
            [("beat_007", "forward")],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                with self.assertRaisesRegex(ValueError, "shard/owner"):
                    claim_pilot_candidates(
                        "project",
                        run_id="claim-1",
                        minimum_order=1,
                        maximum_order=1,
                        count=1,
                        retry_count=0,
                    )
                _, first = claim_pilot_candidates(
                    "project",
                    run_id="claim-1",
                    minimum_order=1,
                    maximum_order=1,
                    count=1,
                    retry_count=0,
                    shard="owner-a",
                )
                _, second = claim_pilot_candidates(
                    "project",
                    run_id="claim-2",
                    minimum_order=1,
                    maximum_order=1,
                    count=1,
                    retry_count=0,
                    shard="owner-b",
                )
            self.assertEqual(first, [{"beat_id": "beat_001", "kind": "forward"}])
            self.assertEqual(second, [])

    def test_selector_separates_neighbors_and_same_sequence(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": f"beat_{order:03d}",
                    "beat_order": order,
                    "sequence_id": sequence,
                    "status": "pending",
                    "audit_status": "not_reviewed",
                    "attempts_by_run": {},
                    "candidates": [],
                }
                for order, sequence in [(1, "a"), (2, "b"), (4, "a"), (6, "c"), (9, "d")]
            ]
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=1, maximum_order=9, count=2, retry_count=0
        )
        items = [item for item, _ in selected]
        self.assertEqual([item["beat_order"] for item in items], [1, 6])
        self.assertEqual(len({item["sequence_id"] for item in items}), 2)

    def test_selector_drains_retry_backlog_before_fresh_beats(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": f"beat_{order:03d}",
                    "beat_order": order,
                    "sequence_id": f"seq_{order}",
                    "status": "pending",
                    "audit_status": "repair_pending" if attempted else "not_reviewed",
                    "attempts_by_run": (
                        {
                            f"old-{order}": {
                                "state": "failed",
                                "reserved_at": timestamp,
                            }
                        }
                        if attempted
                        else {}
                    ),
                    "candidates": [],
                }
                for order, attempted, timestamp in [
                    (1, True, "2026-01-03T00:00:00Z"),
                    (3, True, "2026-01-01T00:00:00Z"),
                    (5, True, "2026-01-02T00:00:00Z"),
                    (7, False, ""),
                    (9, False, ""),
                    (11, False, ""),
                ]
            ]
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=1, maximum_order=11, count=3, retry_count=1
        )
        self.assertEqual(
            [(item["beat_order"], kind) for item, kind in selected],
            [(3, "retry"), (5, "retry"), (1, "retry")],
        )

    def test_selector_uses_fresh_beats_only_after_retry_backlog_is_empty(self) -> None:
        checkpoint = {
            "beats": [
                {
                    "beat_id": f"beat_{order:03d}",
                    "beat_order": order,
                    "sequence_id": f"seq_{order}",
                    "status": "pending",
                    "audit_status": "not_reviewed",
                    "attempts_by_run": {},
                    "candidates": [],
                }
                for order in [1, 3, 5, 7]
            ]
        }
        selected = select_pilot_candidate_claims(
            checkpoint, minimum_order=1, maximum_order=7, count=3, retry_count=1
        )
        self.assertEqual(
            [(item["beat_order"], kind) for item, kind in selected],
            [(1, "forward"), (3, "forward"), (5, "forward")],
        )

    def test_claim_enforces_four_owners_and_twelve_global_reservations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=13)
            for number, shot in enumerate(shots, start=1):
                shot["beat_order"] = number * 3
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                for index, item in enumerate(checkpoint["beats"][:12]):
                    owner = chr(ord("A") + (index // 3))
                    item["attempts_by_run"] = {
                        f"active-{index}": {
                            "state": "reserved",
                            "reserved_at": f"2026-01-01T00:00:{index:02d}Z",
                            "shard": owner,
                        }
                    }
                manifest = root / "pilot_review" / "manifest.json"
                manifest.write_text(json.dumps(checkpoint))
                _, claimed = claim_pilot_candidates(
                    "project",
                    run_id="fifth-owner",
                    minimum_order=39,
                    maximum_order=39,
                    count=1,
                    retry_count=0,
                    shard="D",
                )
            self.assertEqual(claimed, [])

    def test_candidate_claim_rejects_more_than_three_beats(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 3"):
            select_pilot_candidate_claims(
                {"beats": []}, minimum_order=1, maximum_order=10, count=4
            )

    def test_durable_lane_permit_enforces_cap_owner_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                with self.assertRaisesRegex(ValueError, "one unique lane"):
                    claim_pilot_candidates(
                        "project", run_id="invalid-lanes", minimum_order=1, maximum_order=1,
                        count=1, retry_count=0, shard="A", lane_ids=["A1", "A2"],
                    )
                claim_pilot_candidates(
                    "project", run_id="v3-l12-A-run", minimum_order=1, maximum_order=1,
                    count=1, retry_count=0, shard="A", lane_ids=["A1"],
                )
                acquired = acquire_pilot_generation_permit(
                    "project", "beat_001", run_id="v3-l12-A-run", lane_id="A1", maximum=1
                )
                self.assertTrue(acquired["acquired"])
                with self.assertRaisesRegex(ValueError, "does not own"):
                    acquire_pilot_generation_permit(
                        "project", "beat_001", run_id="v3-l12-A-run", lane_id="A2"
                    )
                released = release_pilot_generation_permit(
                    "project", "beat_001", run_id="v3-l12-A-run", lane_id="A1"
                )
            self.assertTrue(released["released"])

    def test_reconciler_lease_has_one_owner_and_explicit_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                first = acquire_pilot_reconciler_lease("project", run_id="review-1")
                second = acquire_pilot_reconciler_lease("project", run_id="review-2")
                self.assertTrue(first["acquired"])
                self.assertFalse(second["acquired"])
                with self.assertRaisesRegex(ValueError, "another run"):
                    release_pilot_reconciler_lease("project", run_id="review-2")
                released = release_pilot_reconciler_lease("project", run_id="review-1")
                third = acquire_pilot_reconciler_lease("project", run_id="review-2")
            self.assertTrue(released["released"])
            self.assertTrue(third["acquired"])

    def test_empty_pilot_failure_does_not_close_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_001", run_id="failure-1")
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    record_pilot_candidate_failure(
                        "project", "beat_001", run_id="failure-1",
                        stage="generation", error="   ",
                    )
                checkpoint = load_pilot_review("project")
            self.assertEqual(
                checkpoint["beats"][0]["attempts_by_run"]["failure-1"]["state"],
                "reserved",
            )

    def test_durable_lane_rejects_directory_scan_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            candidate = self.png("orange")
            explicit = root / "explicit.png"
            explicit.parent.mkdir(parents=True, exist_ok=True)
            explicit.write_bytes(candidate)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                claim_pilot_candidates(
                    "project", run_id="v3-l12-A-run", minimum_order=1, maximum_order=1,
                    count=1, retry_count=0, shard="A", lane_ids=["A1"],
                )
                report = {
                    "beat_id": "beat_001",
                    "run_id": "v3-l12-A-run",
                    "generation_provenance": {
                        "run_id": "v3-l12-A-run", "beat": "beat_001", "lane_id": "A1",
                        "tool_status": "completed", "explicit_tool_result": True,
                        "recovered_by_directory_scan": True,
                        "tool_result_path": str(explicit),
                        "tool_result_sha256": hashlib.sha256(candidate).hexdigest(),
                    },
                }
                with self.assertRaisesRegex(ValueError, "recovered_by_directory_scan"):
                    stage_pilot_worker_result(
                        "project", "beat_001", candidate, report,
                        run_id="v3-l12-A-run", free_space_reserve=0,
                    )

    def test_cross_beat_staged_duplicate_cannot_be_promoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=3)
            for number, shot in enumerate(shots, start=1):
                shot["sequence_id"] = f"seq_{number}"
                shot["continuity_group"] = f"group_{number}"
            candidate = self.png("teal")
            digest = hashlib.sha256(candidate).hexdigest()
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                claim_pilot_candidates(
                    "project", run_id="v3-l12-A-run", minimum_order=1, maximum_order=3,
                    count=2, retry_count=0, shard="A", lane_ids=["A1", "A2"],
                )
                for beat_id, lane_id in (("beat_001", "A1"), ("beat_003", "A2")):
                    explicit = root / f"explicit-{beat_id}.png"
                    explicit.write_bytes(candidate)
                    stage_pilot_worker_result(
                        "project", beat_id, candidate,
                        {
                            "beat_id": beat_id,
                            "run_id": "v3-l12-A-run",
                            "generation_provenance": {
                                "run_id": "v3-l12-A-run", "beat": beat_id,
                                "lane_id": lane_id, "tool_status": "completed",
                                "explicit_tool_result": True,
                                "recovered_by_directory_scan": False,
                                "tool_result_path": str(explicit),
                                "tool_result_sha256": digest,
                            },
                        },
                        run_id="v3-l12-A-run", free_space_reserve=0,
                    )
                review = self.review("beat_001", "v3-l12-A-run", verdict="fail")
                review["neighbors_inspected"] = ["beat_002"]
                with self.assertRaisesRegex(ValueError, "duplicates a different beat"):
                    register_pilot_candidate(
                        "project", "beat_001", candidate, review,
                        run_id="v3-l12-A-run", free_space_reserve=0,
                    )

    def test_adaptive_permits_promote_only_after_certain_calls_and_back_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                state = {}
                for _ in range(24):
                    state = record_pilot_generation_outcome(
                        "project", certain_completed=True
                    )
                self.assertEqual(state["generation_permit_cap"], 4)
                state = record_pilot_generation_outcome(
                    "project", certain_completed=False, provenance_conflict=True
                )
            self.assertEqual(state["generation_permit_cap"], 3)
            self.assertEqual(state["certain_completion_streak"], 0)

    def test_generation_observation_is_lane_owned_idempotent_and_auditable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                claim_pilot_candidates(
                    "project", run_id="v3-l12-A-run", minimum_order=1, maximum_order=1,
                    count=1, retry_count=0, shard="A", lane_ids=["A1"],
                )
                first = record_pilot_generation_observation(
                    "project", "beat_001", run_id="v3-l12-A-run", lane_id="A1",
                    status="completed",
                )
                repeated = record_pilot_generation_observation(
                    "project", "beat_001", run_id="v3-l12-A-run", lane_id="A1",
                    status="completed",
                )
                self.assertEqual(len(repeated["observations"]), 1)
                corrected = record_pilot_generation_observation(
                    "project", "beat_001", run_id="v3-l12-A-run", lane_id="A1",
                    status="uncertain", detail="transport outcome could not be proven",
                )
                with self.assertRaisesRegex(ValueError, "does not own"):
                    record_pilot_generation_observation(
                        "project", "beat_001", run_id="v3-l12-A-run", lane_id="A2",
                        status="failed",
                    )
            self.assertEqual(first["certain_completion_streak"], 1)
            self.assertEqual(corrected["cap"], 3)
            self.assertEqual(corrected["observations"][0]["status"], "uncertain")
            self.assertIn("transport", corrected["last_backoff_reason"])

    def test_uncertain_gate_cannot_pass_and_wrong_aspect_failure_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_002"], free_space_reserve=0
                )
                reserve_pilot_candidate("project", "beat_002", run_id="pilot-1")
                review = self.review("beat_002", "pilot-1")
                review["gates"]["identity"] = "uncertain"
                with self.assertRaisesRegex(ValueError, "uncertain"):
                    register_pilot_candidate(
                        "project", "beat_002", self.png("navy"), review,
                        run_id="pilot-1", free_space_reserve=0,
                    )
                review["verdict"] = "fail"
                review["issues"] = ["identity uncertain and wrong aspect"]
                checkpoint = register_pilot_candidate(
                    "project", "beat_002", self.png("navy", (1000, 1000)), review,
                    run_id="pilot-1", free_space_reserve=0,
                )
            item = checkpoint["beats"][1]
            self.assertEqual(item["audit_status"], "repair_pending")
            self.assertFalse(item["candidates"][0]["aspect_valid"])
            self.assertFalse(item["candidates"][0]["released"])
            self.assertTrue(Path(item["candidates"][0]["path"]).is_file())

    def test_failed_staged_candidate_is_relocated_without_duplicate_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            candidate = self.png("navy")
            digest = hashlib.sha256(candidate).hexdigest()
            explicit = root / "explicit.png"
            explicit.parent.mkdir(parents=True, exist_ok=True)
            explicit.write_bytes(candidate)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                claim_pilot_candidates(
                    "project", run_id="v3-l12-A-run", minimum_order=1, maximum_order=1,
                    count=1, retry_count=0, shard="A", lane_ids=["A1"],
                )
                staged = stage_pilot_worker_result(
                    "project", "beat_001", candidate,
                    {
                        "beat_id": "beat_001",
                        "run_id": "v3-l12-A-run",
                        "generation_provenance": {
                            "run_id": "v3-l12-A-run", "beat": "beat_001",
                            "lane_id": "A1", "tool_status": "completed",
                            "explicit_tool_result": True,
                            "recovered_by_directory_scan": False,
                            "tool_result_path": str(explicit),
                            "tool_result_sha256": digest,
                        },
                    },
                    run_id="v3-l12-A-run", free_space_reserve=0,
                )
                review = self.review("beat_001", "v3-l12-A-run", verdict="fail")
                with patch(
                    "storyboard.review_checkpoint.atomic_bytes",
                    side_effect=AssertionError("failed staging must not duplicate the raster"),
                ):
                    checkpoint = register_pilot_candidate(
                        "project", "beat_001", candidate, review,
                        run_id="v3-l12-A-run", free_space_reserve=10**30,
                    )
            saved = Path(checkpoint["beats"][0]["candidates"][0]["path"])
            self.assertTrue(saved.is_file())
            self.assertFalse(Path(staged["candidate"]).exists())
            self.assertEqual(checkpoint["beats"][0]["status"], "pending")

    def test_pass_is_staged_and_release_waits_for_full_pilot_and_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=2)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                checkpoint = initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                with self.assertRaisesRegex(ValueError, "pilot approval"):
                    assert_pilot_release_allowed(checkpoint, ["beat_001"])
                reserve_pilot_candidate("project", "beat_001", run_id="pilot-1")
                review = self.review("beat_001", "pilot-1")
                review["neighbors_inspected"] = ["beat_002"]
                checkpoint = register_pilot_candidate(
                    "project", "beat_001", self.png("navy"), review,
                    run_id="pilot-1", free_space_reserve=0,
                )
                self.assertFalse(checkpoint["beats"][0]["candidates"][0]["released"])
                checkpoint = approve_pilot_review("project")
                assert_pilot_release_allowed(checkpoint, ["beat_001"])
                with self.assertRaisesRegex(ValueError, "incomplete-scene"):
                    assert_pilot_release_allowed(checkpoint, ["beat_001", "beat_002"])

    def test_explicit_full_authorization_preserves_failed_pilot_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                checkpoint = authorize_full_review(
                    "project", note="Operator authorized the complete ordered review"
                )
            self.assertEqual(checkpoint["phase"], "full")
            self.assertTrue(checkpoint["full_authorized"])
            self.assertFalse(checkpoint["pilot_approved"])
            self.assertEqual(checkpoint["selection_order"], "ascending")
            self.assertTrue(checkpoint["fresh_candidate_required"])

    def test_full_authorized_release_is_isolated_and_hash_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            original = (root / "shots" / "beat_001" / "selected.png").read_bytes()
            candidate = self.png("navy")
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                authorize_full_review("project", note="Review all beats in order")
                reserve_pilot_candidate("project", "beat_001", run_id="full-1")
                review = self.review("beat_001", "full-1")
                review["neighbors_inspected"] = []
                register_pilot_candidate(
                    "project", "beat_001", candidate, review,
                    run_id="full-1", free_space_reserve=0,
                )
                checkpoint = release_review_candidates(
                    "project", ["beat_001"], run_id="full-1", free_space_reserve=0
                )
            item = checkpoint["beats"][0]
            self.assertEqual(item["audit_status"], "released")
            self.assertEqual(Path(item["selected_review_path"]).read_bytes(), candidate)
            self.assertEqual((root / "shots" / "beat_001" / "selected.png").read_bytes(), original)
            self.assertEqual(Path(item["backup_path"]).read_bytes(), original)

    def test_release_rejects_review_report_changed_after_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "assets"
            shots = self.setup_assets(root, count=1)
            with patch("storyboard.review_checkpoint.assets_dir", return_value=root):
                initialize_pilot_review(
                    "project", shots, pilot_beat_ids=["beat_001"], free_space_reserve=0
                )
                authorize_full_review("project", note="Review all beats")
                reserve_pilot_candidate("project", "beat_001", run_id="full-1")
                review = self.review("beat_001", "full-1")
                review["neighbors_inspected"] = []
                checkpoint = register_pilot_candidate(
                    "project", "beat_001", self.png("navy"), review,
                    run_id="full-1", free_space_reserve=0,
                )
                candidate = checkpoint["beats"][0]["candidates"][0]
                report = Path(candidate["report"])
                report.write_text(report.read_text() + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "report changed"):
                    release_review_candidates(
                        "project", ["beat_001"], run_id="full-1", free_space_reserve=0
                    )

class GenerationUiTests(unittest.TestCase):
    def test_dedicated_wardrobe_step_precedes_generation(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("{ id: 'wardrobe', label: 'Wardrobe' }", html)
        self.assertLess(html.index("{ id: 'wardrobe'"), html.index("{ id: 'generate'"))
        self.assertIn('id="step-wardrobe"', html)
        self.assertIn("Choose from wardrobe", html)
        self.assertIn("Generate try-on", html)
        self.assertIn("runWardrobePlanning()", html)
        self.assertIn("Nothing runs automatically", html)
        self.assertNotIn("runWardrobeAuto(false)", html)
        self.assertNotIn("queueMicrotask(() => runWardrobe", html)
        self.assertIn("wardrobeRunning || !portrait", html)
        self.assertIn("force: !!existingItem?.image_path", html)
        self.assertNotIn("Characters — costumes &amp; accessories", html)

    def test_review_repairs_from_existing_still(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("Repair from this still", html)
        self.assertIn("repair_from_existing: repairFromExisting", html)
        self.assertIn("repair_instructions: repairInstructions", html)

    def test_look_step_discloses_what_generation_uses(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("Applied to generation", html)
        self.assertIn("Look stills sent directly to the image model", html)
        self.assertIn("No — extracted text is used", html)

    def test_generation_ui_is_scene_scoped_only(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertNotIn('id="btnGenMissing"', html)
        self.assertNotIn('runLiveGeneration(\'\')', html)
        self.assertIn("Generate missing stills from this scene", html)
        self.assertIn("if (!sequenceId) { setStatus('Pick a scene first.'); return; }", html)

    def test_generation_continues_after_one_beat_fails(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("failed and remains unresolved", html)
        self.assertIn("Continuing with the next beat", html)
        self.assertIn("it will not be used as trusted continuity", html)
        self.assertIn("completed_with_errors", html)

    def test_generation_ui_discloses_model_call_budget(self) -> None:
        html = (ROOT / "storyboard" / "static" / "prepro.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("Model-call budget per beat", html)
        self.assertIn("A targeted repair adds one image-edit call", html)
        self.assertIn("Provider fallback failures are extra and audited", html)


if __name__ == "__main__":
    unittest.main()
