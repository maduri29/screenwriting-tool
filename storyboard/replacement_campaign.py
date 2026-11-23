"""Frozen replacement objectives, separate from strict review and editorial selection.

This module neither generates nor installs images. A past retention is audit
history, not completion of a newly authorized replacement objective. Progress is
derived from live selections and immutable evidence, never a shrinking shortlist.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from storyboard.best_available import BestAvailableCollection, _image_dimensions
from storyboard.generation_policy import atomic_bytes, atomic_json, sha256_file, utc_now
from storyboard.review_checkpoint import _append_event, _parse_utc, _pilot_lock


PENDING_OUTCOMES = {"retain_baseline", "needs_scene_repair", "rejected", "failed", "uncertain"}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(_text(item) for item in value)


class FrozenReplacementCampaign:
    """Lease-serialized accounting for an explicitly frozen baseline cohort."""

    def __init__(self, collection: BestAvailableCollection, campaign_id: str) -> None:
        if not isinstance(campaign_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", campaign_id):
            raise ValueError("campaign id must be a bounded filename-safe identifier")
        self.collection = collection
        self.root = collection.export / "replacement_campaigns" / campaign_id
        self.campaign_id = campaign_id
        for directory in (self.root.parent, self.root):
            if directory.is_symlink():
                raise ValueError("replacement campaign directories cannot be symlinks")

    def _check_storage(self) -> None:
        # Recheck at every operation: a directory may have changed since this
        # object was constructed, including a dangling ledger symlink.
        paths = [self.root, self.root / "evidence"]
        for name in ("cohort.json", "authorization.json", "progress.json", "ledger.jsonl"):
            paths.extend((self.root / name, self.root / f".{name}.tmp"))
        if any(path.is_symlink() or path.resolve() != path for path in paths):
            raise ValueError("replacement campaign storage cannot use symlinks")

    def _live(self) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        data = self.collection._manifest()
        ordered = sorted(data["beats"], key=lambda row: (row["beat_order"], row["beat_id"]))
        by_id = {row["beat_id"]: row for row in ordered}
        if len(by_id) != len(ordered):
            raise ValueError("duplicate live beat id")
        if data["beats"] != ordered:
            raise ValueError("live collection must remain in ascending beat order")
        return data, ordered, by_id

    def _load(self) -> dict[str, Any]:
        self._check_storage()
        path = self.root / "cohort.json"
        anchor = self.root / "authorization.json"
        if path.is_symlink() or anchor.is_symlink() or not path.is_file() or not anchor.is_file():
            raise ValueError("initialize this replacement campaign explicitly")
        binding = json.loads(anchor.read_text())
        if binding.get("cohort_sha256") != sha256_file(path):
            raise ValueError("immutable replacement cohort changed")
        cohort = json.loads(path.read_text())
        if cohort.get("campaign_id") != self.campaign_id:
            raise ValueError("replacement cohort belongs to another campaign")
        return cohort

    def initialize(
        self, beat_ids: list[str], *, run_id: str, authorized_by: str, authorization: str
    ) -> dict[str, Any]:
        """Freeze exact baseline selections once; no reset or force operation exists."""
        if (
            not isinstance(beat_ids, list) or not beat_ids
            or any(not _text(beat_id) for beat_id in beat_ids)
            or len(set(beat_ids)) != len(beat_ids)
            or not _text(authorized_by) or not _text(authorization)
        ):
            raise ValueError("an explicit ordered cohort and full replacement authorization are required")
        with _pilot_lock(self.collection.pilot_root):
            self.collection._assert_lease(run_id)
            self._check_storage()
            if (self.root / "authorization.json").exists():
                cohort = self._load()
                if (
                    [row["beat_id"] for row in cohort["beats"]] != beat_ids
                    or cohort["authorized_by"] != authorized_by
                    or cohort["authorization"] != authorization
                ):
                    raise ValueError("replacement scope/authorization is immutable; use a new campaign id")
                return self._checkpoint()
            if (self.root / "cohort.json").exists():
                # A crash after the immutable cohort write may leave no anchor.
                # Bind only those exact frozen bytes and the same authority;
                # never recompute the cohort from a later live shortlist.
                path = self.root / "cohort.json"
                cohort = json.loads(path.read_text())
                _, ordered, by_id = self._live()
                if (
                    cohort.get("schema_version") != "storyboard-replacement-cohort-v1"
                    or cohort.get("campaign_id") != self.campaign_id
                    or [row["beat_id"] for row in cohort.get("beats", [])] != beat_ids
                    or cohort.get("authorized_by") != authorized_by
                    or cohort.get("authorization") != authorization
                    or cohort.get("collection_order") != [row["beat_id"] for row in ordered]
                    or cohort.get("strict_manifest_sha256") != sha256_file(self.collection.pilot_root / "manifest.json")
                ):
                    raise ValueError("incomplete initialization must match exact frozen scope and authorization")
                for frozen in cohort["beats"]:
                    row = by_id[frozen["beat_id"]]
                    self._verify_live_row(row)
                    if (
                        row["selection"] != "baseline_fallback"
                        or row["selected_sha256"] != frozen["frozen_selected_sha256"]
                        or row["baseline_path"] != frozen["baseline_path"]
                        or row["baseline_sha256"] != frozen["baseline_sha256"]
                    ):
                        raise ValueError("incomplete initialization baseline changed; no reset is permitted")
                self.collection._space(self.collection.export, 1024 * 1024)
                self.collection._assert_lease(run_id)
                atomic_json(self.root / "authorization.json", {
                    "cohort_sha256": sha256_file(path), "initialized_by": run_id,
                    "recovered_at": utc_now(),
                })
                return self._checkpoint()
            if (self.collection.export / ".selection_pending.json").exists():
                raise ValueError("finish the pending selection transaction first")
            _, ordered, by_id = self._live()
            expected_order = [row["beat_id"] for row in ordered if row["beat_id"] in beat_ids]
            if expected_order != beat_ids:
                raise ValueError("cohort must contain known beats in ascending collection order")
            frozen = []
            for beat_id in beat_ids:
                row = by_id[beat_id]
                if row["selection"] != "baseline_fallback" or row["selected_sha256"] != row["baseline_sha256"]:
                    raise ValueError("freeze only exact currently selected baseline fallbacks")
                self._verify_live_row(row)
                frozen.append({
                    "beat_id": beat_id, "frozen_selected_sha256": row["selected_sha256"],
                    "baseline_path": row["baseline_path"], "baseline_sha256": row["baseline_sha256"],
                    "historical_review_sha256": row.get("review_sha256"),
                })
            cohort = {
                "schema_version": "storyboard-replacement-cohort-v1", "campaign_id": self.campaign_id,
                "created_at": utc_now(), "authorized_by": authorized_by, "authorization": authorization,
                "collection_order": [row["beat_id"] for row in ordered], "beats": frozen,
                "strict_manifest_sha256": sha256_file(self.collection.pilot_root / "manifest.json"),
            }
            encoded = (json.dumps(cohort, indent=2, sort_keys=True) + "\n").encode()
            self.collection._space(self.collection.export, len(encoded) + 1024 * 1024)
            self.collection._assert_lease(run_id)
            atomic_bytes(self.root / "cohort.json", encoded)
            atomic_json(self.root / "authorization.json", {
                "cohort_sha256": hashlib.sha256(encoded).hexdigest(), "initialized_by": run_id,
            })
            return self._checkpoint()

    def _verify_live_row(self, row: dict[str, Any]) -> None:
        for path, digest in (
            (self.collection.export / row["output"], row["selected_sha256"]),
            (Path(row["selected_path"]), row["selected_sha256"]),
            (Path(row["baseline_path"]), row["baseline_sha256"]),
        ):
            if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
                raise ValueError("live replacement source/output hash changed")
            _image_dimensions(path)

    def _events(self) -> list[dict[str, Any]]:
        self._check_storage()
        ledger = self.root / "ledger.jsonl"
        if not ledger.exists():
            return []
        if ledger.is_symlink():
            raise ValueError("campaign ledger cannot be a symlink")
        events = []
        for line in ledger.read_text().splitlines():
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", event["sha256"]):
                raise ValueError("invalid campaign ledger evidence digest")
            path = self.root / "evidence" / f"{event['sha256']}.json"
            if path.is_symlink() or not path.is_file() or sha256_file(path) != event["sha256"]:
                raise ValueError("immutable campaign review evidence changed")
            report = json.loads(path.read_text())
            events.append({**event, "report": report})
        return events

    @staticmethod
    def _review_header(report: dict[str, Any]) -> None:
        if not isinstance(report, dict) or not _text(report.get("reviewer")) or not _text(report.get("reason")):
            raise ValueError("campaign evidence requires a reviewer and complete reason")
        if not _text(report.get("reviewed_at")) or datetime.fromisoformat(report["reviewed_at"].replace("Z", "+00:00")).tzinfo is None:
            raise ValueError("campaign review timestamp must be timezone-aware")
        if not _strings(report.get("remaining_issues")):
            raise ValueError("remaining issues must be a string list")

    def _neighbors(self, beat_id: str, ordered: list[dict[str, Any]]) -> dict[str, str]:
        index = next(i for i, row in enumerate(ordered) if row["beat_id"] == beat_id)
        return {
            row["beat_id"]: row["selected_sha256"]
            for row in ordered[max(0, index - 1):index] + ordered[index + 1:index + 2]
        }

    def _replacement(self, frozen: dict[str, Any], row: dict[str, Any], cohort: dict[str, Any]) -> bool:
        if (
            row["selected_sha256"] == frozen["frozen_selected_sha256"]
            or row["selection"] != "candidate" or row.get("editorial_repair") is not True
            or row.get("strict_verdict") is not None
        ):
            return False
        candidates = self.collection._editorial_candidates(row["beat_id"])
        matches = [item for item in candidates if item["path"] == row["selected_path"]
                   and item["sha256"] == row["selected_sha256"]]
        if len(matches) != 1:
            return False
        candidate = matches[0]
        observations = [item for item in self.collection._editorial_registry()["reservations"]
                        if item["run_id"] == candidate.get("run_id")
                        and item["beat_id"] == row["beat_id"]]
        if len(observations) != 1 or observations[0].get("state") != "registered" or observations[0].get("candidate_sha256") != candidate["sha256"]:
            return False
        if _parse_utc(candidate["registered_at"]) < _parse_utc(cohort["created_at"]):
            return False
        report = Path(candidate["report"])
        selection = Path(str(row.get("review_report") or ""))
        if (
            report.is_symlink() or not report.is_file() or sha256_file(report) != candidate["report_sha256"]
            or selection.is_symlink() or not selection.is_file()
            or sha256_file(selection) != row.get("review_sha256")
        ):
            raise ValueError("selected replacement review evidence changed")
        return True

    def _persist(self, kind: str, report: dict[str, Any], payload: bytes, run_id: str) -> dict[str, Any]:
        self._check_storage()
        digest = hashlib.sha256(payload).hexdigest()
        if any(event["sha256"] == digest and event["kind"] == kind for event in self._events()):
            return {**self._checkpoint(), "idempotent": True}
        path = self.root / "evidence" / f"{digest}.json"
        if path.is_symlink() or path.resolve() != path or path.with_name(f".{path.name}.tmp").is_symlink():
            raise ValueError("campaign evidence path cannot use symlinks")
        self.collection._space(self.collection.export, len(payload) + 1024 * 1024)
        if path.exists() and (path.is_symlink() or path.read_bytes() != payload):
            raise ValueError("immutable campaign evidence collision")
        self.collection._assert_lease(run_id)
        if not path.exists():
            atomic_bytes(path, payload)
        _append_event(self.root / "ledger.jsonl", {
            "kind": kind, "sha256": digest, "run_id": run_id, "recorded_at": utc_now(),
        })
        return {**self._checkpoint(), "idempotent": False}

    def record_review(self, report_path: Path, *, run_id: str) -> dict[str, Any]:
        """Append an honest outcome; only a currently selected new repair may complete a beat."""
        if Path(report_path).is_symlink():
            raise ValueError("campaign report cannot be a symlink")
        payload = Path(report_path).read_bytes()
        report = json.loads(payload)
        self._review_header(report)
        with _pilot_lock(self.collection.pilot_root):
            self.collection._assert_lease(run_id)
            cohort = self._load()
            _, ordered, by_id = self._live()
            frozen = next((item for item in cohort["beats"] if item["beat_id"] == report.get("beat_id")), None)
            if frozen is None:
                raise ValueError("review is outside the frozen replacement cohort")
            row = by_id[frozen["beat_id"]]
            self._verify_live_row(row)
            for beat_id in self._neighbors(row["beat_id"], ordered):
                self._verify_live_row(by_id[beat_id])
            outcome = report.get("outcome")
            if outcome not in PENDING_OUTCOMES | {"selected_replacement"}:
                raise ValueError("unknown replacement review outcome")
            if report.get("current_sha256") != row["selected_sha256"] or report.get("neighbors") != self._neighbors(row["beat_id"], ordered):
                raise ValueError("review must bind the exact current selection and every neighbor")
            if outcome in {"failed", "uncertain"} and not _text(report.get("error")):
                raise ValueError("failed/uncertain reviews require complete non-empty error detail")
            if outcome == "selected_replacement" and (
                not self._replacement(frozen, row, cohort)
                or report.get("selection_review_sha256") != row.get("review_sha256")
            ):
                raise ValueError("a hash change or prior retention alone is not a selected replacement")
            return self._persist("beat_review", report, payload, run_id)

    def record_join(self, report_path: Path, *, run_id: str) -> dict[str, Any]:
        """Bind an adjacent-join review to both actual selected hashes."""
        if Path(report_path).is_symlink():
            raise ValueError("join report cannot be a symlink")
        payload = Path(report_path).read_bytes()
        report = json.loads(payload)
        self._review_header(report)
        with _pilot_lock(self.collection.pilot_root):
            self.collection._assert_lease(run_id)
            cohort = self._load()
            _, ordered, by_id = self._live()
            pair = report.get("beat_ids")
            ids = [row["beat_id"] for row in ordered]
            if (
                not isinstance(pair, list) or len(pair) != 2 or pair[0] not in ids
                or ids[ids.index(pair[0]) + 1:ids.index(pair[0]) + 2] != pair[1:]
                or not set(pair) & {item["beat_id"] for item in cohort["beats"]}
            ):
                raise ValueError("join must be an adjacent pair affecting the frozen cohort")
            for beat_id in pair:
                self._verify_live_row(by_id[beat_id])
            if report.get("selected_hashes") != {beat_id: by_id[beat_id]["selected_sha256"] for beat_id in pair}:
                raise ValueError("join review is stale against current selected hashes")
            if report.get("verdict") not in {"pass", "fail", "hold"}:
                raise ValueError("join requires pass/fail/hold")
            if (report["verdict"] == "pass") != (not report["remaining_issues"]):
                raise ValueError("failed/held joins require issues; a passing join cannot hide issues")
            return self._persist("join_review", report, payload, run_id)

    def status(self, *, verify: bool = False) -> dict[str, Any]:
        """Read live hashes and immutable history; never trust cached progress counters."""
        cohort = self._load()
        _, ordered, by_id = self._live()
        if [row["beat_id"] for row in ordered] != cohort["collection_order"]:
            raise ValueError("collection order/coverage changed after the cohort was frozen")
        events = self._events()
        reviews = {event["report"]["beat_id"]: event["report"] for event in events if event["kind"] == "beat_review"}
        joins = {tuple(event["report"]["beat_ids"]): event["report"] for event in events if event["kind"] == "join_review"}
        replaced, pending, affected = [], [], set()
        failed = audited = retained = scene_repairs = stale = 0
        for frozen in cohort["beats"]:
            beat_id = frozen["beat_id"]
            row = by_id[beat_id]
            self._verify_live_row(row)
            if row["baseline_sha256"] != frozen["baseline_sha256"] or row["baseline_path"] != frozen["baseline_path"]:
                raise ValueError("frozen replacement baseline changed")
            review = reviews.get(beat_id, {})
            current = review.get("current_sha256") == row["selected_sha256"]
            neighbors_current = review.get("neighbors") == self._neighbors(beat_id, ordered)
            audited += bool(current and neighbors_current)
            stale += bool(review and not (current and neighbors_current))
            failed += bool(current and neighbors_current and review.get("outcome") in {"failed", "uncertain"})
            retained += bool(current and neighbors_current and review.get("outcome") == "retain_baseline")
            scene_repairs += bool(current and neighbors_current and review.get("outcome") == "needs_scene_repair")
            if (
                current and review.get("outcome") == "selected_replacement"
                and review.get("selection_review_sha256") == row.get("review_sha256")
                and self._replacement(frozen, row, cohort)
            ):
                replaced.append(beat_id)
                index = next(i for i, item in enumerate(ordered) if item["beat_id"] == beat_id)
                for left in (index - 1, index):
                    if 0 <= left < len(ordered) - 1:
                        affected.add((ordered[left]["beat_id"], ordered[left + 1]["beat_id"]))
            else:
                pending.append(beat_id)
        pending_joins = []
        for pair in sorted(affected):
            review = joins.get(pair, {})
            if review.get("verdict") != "pass" or review.get("selected_hashes") != {
                beat_id: by_id[beat_id]["selected_sha256"] for beat_id in pair
            }:
                pending_joins.append(list(pair))
        transaction = (self.collection.export / ".selection_pending.json").exists()
        strict_unchanged = sha256_file(self.collection.pilot_root / "manifest.json") == cohort["strict_manifest_sha256"]
        verification = self.collection.verify() if verify else None
        verified = bool(verification and verification.get("complete") is True)
        return {
            "campaign_id": self.campaign_id, "cohort": len(cohort["beats"]),
            "selected_replacements": len(replaced), "pending_replacements": len(pending),
            "remaining_target_baselines": sum(by_id[item["beat_id"]]["selected_sha256"] == item["frozen_selected_sha256"] for item in cohort["beats"]),
            "audited": audited, "retained_pending": retained, "needs_scene_repair": scene_repairs,
            "stale_reviews": stale,
            "failed_or_uncertain": failed, "next_pending_beat": pending[0] if pending else None,
            "affected_joins_pending": pending_joins, "pending_selection_transaction": transaction,
            "strict_manifest_unchanged": strict_unchanged, "verification": verification,
            "complete": not pending and not pending_joins and not stale and not transaction and strict_unchanged and verified,
        }

    def _checkpoint(self) -> dict[str, Any]:
        result = self.status()
        atomic_json(self.root / "progress.json", {**result, "updated_at": utc_now(), "complete": False})
        return result

    def checkpoint(self, *, run_id: str, verify: bool = False) -> dict[str, Any]:
        with _pilot_lock(self.collection.pilot_root):
            self.collection._assert_lease(run_id)
            result = self.status(verify=verify)
            self.collection._space(self.collection.export, 1024 * 1024)
            self.collection._assert_lease(run_id)
            atomic_json(self.root / "progress.json", {**result, "updated_at": utc_now()})
            return result
