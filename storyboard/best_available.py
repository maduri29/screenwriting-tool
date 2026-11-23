"""Auditable editorial selection from existing storyboard candidates.

This collection is deliberately separate from strict review.  It never generates an
image or changes a candidate verdict; it only compares immutable registered evidence
with the immutable baseline and writes an independent, complete export.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from storyboard.generation_policy import atomic_bytes, atomic_json, sha256_file, utc_now
from storyboard.review_checkpoint import (
    DEFAULT_FREE_SPACE_RESERVE,
    DEFAULT_REVIEW_GATES,
    REVIEW_GATE_VALUES,
    _parse_utc,
    _pilot_lock,
    _pilot_paths,
    load_pilot_review,
)
from datetime import datetime, timedelta, timezone


MAX_COMPARATIVE_BATCH = 6
MAX_SCHEDULED_COMPARISONS = 48


def _image_dimensions(path: Path) -> list[int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"unreadable comparative raster: {path}") from exc
    if height <= 0 or abs(width / height - 16 / 9) > 0.02:
        raise ValueError(f"comparative raster must be 16:9: {width}x{height}")
    return [width, height]


class BestAvailableCollection:
    """Build a standalone best-available export from baseline and registered evidence."""

    def __init__(
        self,
        project_id: str,
        export_root: Path,
        *,
        free_space_reserve: int = DEFAULT_FREE_SPACE_RESERVE,
    ) -> None:
        self.project_id = project_id
        self.export = Path(export_root).resolve()
        self.reserve = free_space_reserve
        _, _, self.pilot_root = _pilot_paths(project_id)
        self.pilot_root = self.pilot_root.resolve()
        if self.export == self.pilot_root or self.pilot_root in self.export.parents:
            raise ValueError("best-available export must be separate from strict review evidence")

    def _assert_lease(self, run_id: str) -> None:
        lease_path = self.pilot_root / "reconciler_lease.json"
        if not run_id or not lease_path.is_file():
            raise ValueError("an active reconciler lease is required")
        lease = json.loads(lease_path.read_text(encoding="utf-8"))
        acquired = _parse_utc(str(lease.get("acquired_at") or ""))
        ttl = int(lease.get("ttl_seconds") or 0)
        if (
            lease.get("run_id") != run_id
            or ttl <= 0
            or datetime.now(timezone.utc) >= acquired + timedelta(seconds=ttl)
        ):
            raise ValueError("an active reconciler lease owned by this run is required")

    def _space(self, directory: Path, incoming: int = 0) -> None:
        existing = directory
        while not existing.exists():
            existing = existing.parent
        if shutil.disk_usage(existing).free < self.reserve + incoming:
            raise ValueError("resource_blocked: preserve the configured free-space reserve")

    def _copy(self, source: Path, destination: Path, digest: str, *, replace: bool = False) -> None:
        if source.is_symlink() or not source.is_file() or sha256_file(source) != digest:
            raise ValueError("source raster changed or is not immutable evidence")
        expected_dimensions = _image_dimensions(source)
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink():
                raise ValueError("best-available output cannot contain symlinks")
            if sha256_file(destination) == digest:
                return
            if not replace:
                raise ValueError("refusing to overwrite a changed best-available image")
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._space(destination.parent)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        os.close(fd)
        os.unlink(temporary_name)
        temporary = Path(temporary_name)
        try:
            cloned = False
            if sys.platform == "darwin":
                try:
                    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
                    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
                    clonefile.restype = ctypes.c_int
                    cloned = clonefile(os.fsencode(source), os.fsencode(temporary), 0) == 0
                except (AttributeError, OSError):
                    pass
            if not cloned:
                self._space(destination.parent, source.stat().st_size)
                shutil.copy2(source, temporary)
            if sha256_file(temporary) != digest:
                raise ValueError("copied best-available raster hash mismatch")
            if _image_dimensions(temporary) != expected_dimensions:
                raise ValueError("copied best-available raster dimensions changed")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _manifest(self) -> dict[str, Any]:
        path = self.export / "manifest.json"
        if not path.is_file():
            raise ValueError("initialize the best-available collection explicitly")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != "storyboard-best-available-v1":
            raise ValueError("invalid best-available manifest")
        return data

    def initialize(self, *, run_id: str, context_by_beat: dict[str, Any] | None = None) -> dict[str, Any]:
        """Copy every baseline once; candidate-bearing beats remain explicitly pending."""
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            strict = load_pilot_review(self.project_id)
            existing = self.export / "manifest.json"
            if existing.exists():
                data = self._manifest()
                for row in data["beats"]:
                    output = self.export / row["output"]
                    if output.is_symlink() or sha256_file(output) != row["selected_sha256"]:
                        raise ValueError("existing best-available image changed")
                return self.status(data)
            rows: list[dict[str, Any]] = []
            for beat in sorted(strict["beats"], key=lambda row: (row.get("beat_order") or 0, row["beat_id"])):
                self._assert_lease(run_id)
                source = Path(beat["baseline_path"])
                digest = beat["baseline_sha256"]
                output = f"{beat['beat_id']}.png"
                self._copy(source, self.export / output, digest)
                candidates = beat.get("candidates") or []
                rows.append({
                    "beat_id": beat["beat_id"], "beat_order": beat.get("beat_order"),
                    "output": output, "baseline_path": str(source), "baseline_sha256": digest,
                    "selected_path": str(source), "selected_sha256": digest,
                    "selection": "baseline_fallback", "reviewed": False,
                    "dimensions": _image_dimensions(source),
                    "comparison_status": "pending" if candidates else "no_candidate",
                    "registered_candidate_count": len(candidates), "strict_verdict": None,
                    "residual_issues": [], "source_context": (context_by_beat or {}).get(beat["beat_id"]),
                })
            data = {
                "schema_version": "storyboard-best-available-v1", "created_at": utc_now(),
                "updated_at": utc_now(), "generation_enabled": False,
                "strict_outcomes_changed": False, "beats": rows,
            }
            self._space(self.export, len(json.dumps(data)) + 1024 * 1024)
            atomic_json(existing, data)
            return self.status(data)

    def status(self, data: dict[str, Any] | None = None) -> dict[str, Any]:
        data = data or self._manifest()
        rows = data["beats"]
        registry = self._editorial_registry()
        editorial_counts: dict[str, int] = {}
        for item in registry["repairs"]:
            editorial_counts[item["beat_id"]] = editorial_counts.get(item["beat_id"], 0) + 1
        counts = {
            row["beat_id"]: len(row.get("candidates") or []) + editorial_counts.get(row["beat_id"], 0)
            for row in load_pilot_review(self.project_id)["beats"]
        }
        return {
            "total_images": len(rows),
            "reviewed_candidate_beats": sum(bool(row["reviewed"]) for row in rows),
            "chosen_candidates": sum(row["selection"] == "candidate" for row in rows),
            "baseline_fallbacks": sum(row["selection"] == "baseline_fallback" for row in rows),
            "pending_comparisons": sum(
                row["comparison_status"] == "pending" or counts[row["beat_id"]] != row.get("registered_candidate_count", 0)
                for row in rows
            ),
            "without_candidate": sum(counts[row["beat_id"]] == 0 for row in rows),
            "new_images_generated": len(registry["repairs"]),
            "imagegen_calls_made_by_collection": 0,
            "selected_editorial_repairs": sum(bool(row.get("editorial_repair")) for row in rows),
            "registered_editorial_repairs": len(registry["repairs"]),
        }

    def _editorial_registry(self) -> dict[str, Any]:
        """Independent evidence registry: it never changes a strict review outcome."""
        path = self.export / "editorial_repairs" / "registry.json"
        if path.resolve() != path:
            raise ValueError("editorial registry cannot use symlinks")
        if not path.exists():
            return {"schema_version": "storyboard-editorial-repairs-v1", "repairs": [], "reservations": []}
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("editorial registry cannot use symlinks")
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("schema_version") != "storyboard-editorial-repairs-v1"
            or not isinstance(data.get("repairs"), list)
            or not isinstance(data.get("reservations"), list)
        ):
            raise ValueError("invalid editorial repair registry")
        return data

    def _editorial_candidates(self, beat_id: str) -> list[dict[str, Any]]:
        return [item for item in self._editorial_registry()["repairs"] if item["beat_id"] == beat_id]

    def _candidates(self, source: dict[str, Any]) -> list[dict[str, Any]]:
        return list(source.get("candidates") or []) + self._editorial_candidates(source["beat_id"])

    def _write_editorial_registry(self, data: dict[str, Any], run_id: str) -> None:
        self._assert_lease(run_id)
        self._space(self.export, len(json.dumps(data).encode("utf-8")) + 1024 * 1024)
        atomic_json(self.export / "editorial_repairs" / "registry.json", data)

    @staticmethod
    def _component(value: str, label: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", value):
            raise ValueError(f"invalid exact {label}")
        return value

    def authorize_editorial_repairs(
        self, *, run_id: str, authorized_by: str, authorization: str
    ) -> dict[str, Any]:
        """Record explicit editorial-only authority; this API cannot generate pixels."""
        if any(not isinstance(value, str) or not value.strip() for value in (authorized_by, authorization)):
            raise ValueError("explicit editorial authorization and authorizer are required")
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            self._manifest()
            path = self.export / "editorial_repairs" / "authorization.json"
            if path.resolve() != path:
                raise ValueError("editorial authorization cannot use symlinks")
            if path.exists():
                existing = self._editorial_authorization()
                if existing["authorized_by"] != authorized_by or existing["authorization"] != authorization:
                    raise ValueError("editorial authorization is immutable")
                return {**existing, "idempotent": True}
            record = {
                "schema_version": "storyboard-editorial-authorization-v1", "mode": "editorial_repair",
                "authorization": authorization, "authorized_by": authorized_by, "recorded_by": run_id,
                "recorded_at": utc_now(), "generation_enabled": False,
                "strict_production_authorized": False, "max_active_workers": 1,
                "max_candidate_jobs_per_generation_run": 1,
                "max_candidate_jobs_per_reconciler_run": 1,
            }
            self._space(self.export, len(json.dumps(record).encode("utf-8")) + 1024 * 1024)
            atomic_json(path, record)
            return {**record, "idempotent": False}

    def _editorial_authorization(self) -> dict[str, Any]:
        path = self.export / "editorial_repairs" / "authorization.json"
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError("explicit editorial repair authorization is required")
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("schema_version") != "storyboard-editorial-authorization-v1"
            or record.get("mode") != "editorial_repair"
            or record.get("strict_production_authorized") is not False
            or record.get("generation_enabled") is not False
            or record.get("max_active_workers") != 1
            or record.get("max_candidate_jobs_per_generation_run") != 1
            or record.get("max_candidate_jobs_per_reconciler_run") != 1
        ):
            raise ValueError("invalid editorial repair authorization")
        return record

    def reserve_repair(
        self, beat_id: str, *, generation_run_id: str, lane_id: str, run_id: str
    ) -> dict[str, Any]:
        """Atomically reserve one job; callers still supply their own authorized ImageGen result."""
        self._component(beat_id, "beat id")
        self._component(generation_run_id, "generation run")
        self._component(lane_id, "lane id")
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            self._editorial_authorization()
            data = self._manifest()
            if not any(row["beat_id"] == beat_id for row in data["beats"]):
                raise ValueError("unknown editorial repair beat")
            registry = self._editorial_registry()
            previous = [item for item in registry["reservations"] if item["run_id"] == generation_run_id]
            if previous:
                item = previous[0]
                if item["beat_id"] != beat_id or item["lane_id"] != lane_id:
                    raise ValueError("one candidate job per generation run; owner cannot change")
                if item["state"] != "reserved":
                    raise ValueError("a completed, failed or uncertain generation cannot retry in the same run")
                return {**item, "idempotent": True}
            if any(item["state"] == "reserved" for item in registry["reservations"]):
                raise ValueError("only one active editorial generation worker is authorized")
            if any(item.get("reserved_by") == run_id for item in registry["reservations"]):
                raise ValueError("only one new candidate job per scheduled reconciler run is authorized")
            stage = self.export / "editorial_repairs" / "staging" / generation_run_id
            item = {
                "beat_id": beat_id, "run_id": generation_run_id, "lane_id": lane_id,
                "state": "reserved", "reserved_at": utc_now(), "reserved_by": run_id,
                "raster_path": str(stage / f"{beat_id}.png"),
                "report_path": str(stage / f"{beat_id}.worker.json"),
            }
            registry["reservations"].append(item)
            self._write_editorial_registry(registry, run_id)
            return {**item, "idempotent": False}

    def fail_repair(
        self, beat_id: str, *, generation_run_id: str, detail: str, run_id: str,
        status: str = "failed",
    ) -> dict[str, Any]:
        """Record complete failure evidence, without marking the target beat complete."""
        if status not in {"failed", "uncertain"} or not isinstance(detail, str) or not detail.strip():
            raise ValueError("failure requires failed/uncertain status and complete non-empty detail")
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            registry = self._editorial_registry()
            matches = [item for item in registry["reservations"] if item["run_id"] == generation_run_id and item["beat_id"] == beat_id]
            if len(matches) != 1:
                raise ValueError("failure must match one exact editorial reservation")
            item = matches[0]
            if item["state"] != "reserved":
                if item["state"] == status and item.get("detail") == detail:
                    return {**item, "idempotent": True, "pending": True}
                if item["state"] != "registered" or status != "uncertain":
                    raise ValueError("editorial generation outcome is immutable")
                item["previous_state"] = "registered"
            item.update(state=status, detail=detail, completed_at=utc_now(), recorded_by=run_id)
            self._write_editorial_registry(registry, run_id)
            return {**item, "idempotent": False, "pending": True}

    @staticmethod
    def _references(records: Any, label: str) -> list[dict[str, str]]:
        if not isinstance(records, list) or not records:
            raise ValueError(f"{label} must be a non-empty ordered role-labeled list")
        for item in records:
            if not isinstance(item, dict) or any(
                not isinstance(item.get(field), str) or not item[field].strip()
                for field in ("role", "path", "sha256")
            ):
                raise ValueError(f"{label} require role, exact path and hash")
            path = Path(item["path"])
            if (
                not path.is_absolute() or path.is_symlink()
                or not path.is_file() or sha256_file(path) != item["sha256"]
            ):
                raise ValueError(f"{label} reference hash or exact path changed")
        return records

    def _registered_candidate(
        self, beat_id: str, path: str, source: dict[str, Any], strict: dict[str, Any],
        *, historical: bool = False,
    ) -> dict[str, Any]:
        registry = self._editorial_registry()
        matches = [item for item in list(source.get("candidates") or []) + [item for item in registry["repairs"] if item["beat_id"] == beat_id] if item.get("path") == path]
        if len(matches) != 1:
            raise ValueError("candidate must be exact registered evidence")
        candidate = matches[0]
        historical = historical and candidate.get("kind") == "editorial_repair"
        digest, raster = candidate.get("sha256"), Path(path)
        if not raster.is_absolute() or raster.is_symlink() or sha256_file(raster) != digest:
            raise ValueError("registered candidate raster changed")
        _image_dimensions(raster)
        if not historical and (any(
            row["beat_id"] != beat_id and any(item.get("sha256") == digest for item in row.get("candidates") or [])
            for row in strict["beats"]
        ) or any(item["beat_id"] != beat_id and item.get("sha256") == digest for item in registry["repairs"])):
            raise ValueError("candidate raster is registered for another beat")
        if not historical and any(
            item["beat_id"] != beat_id and Path(item["raster_path"]).is_file()
            and sha256_file(Path(item["raster_path"])) == digest
            for item in registry["reservations"]
        ):
            raise ValueError("candidate raster has ambiguous cross-beat staging evidence")
        report_path = Path(str(candidate.get("report") or ""))
        if report_path.is_symlink() or not report_path.is_file() or (
            candidate.get("report_sha256") and sha256_file(report_path) != candidate["report_sha256"]
        ):
            raise ValueError("registered candidate report changed")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("generation_status") in {"failed", "uncertain"}:
            raise ValueError("candidate has conflicting or uncertain generation provenance")
        if any(report.get(field) is not None and report[field] != value for field, value in (
            ("beat_id", beat_id), ("run_id", candidate.get("run_id")), ("verdict", candidate.get("verdict")),
        )):
            raise ValueError("registered candidate and immutable report disagree")
        provenance = report.get("generation_provenance")
        if provenance is not None:
            required = {"run_id": candidate.get("run_id"), "beat_id": beat_id,
                        "tool_status": "completed", "explicit_tool_result": True,
                        "recovered_by_directory_scan": False, "tool_result_sha256": digest}
            if not isinstance(provenance, dict) or any(provenance.get(key) != value for key, value in required.items()):
                raise ValueError("candidate has conflicting or uncertain generation provenance")
            if not isinstance(provenance.get("tool_result_path"), str) or not Path(provenance["tool_result_path"]).is_absolute():
                raise ValueError("candidate explicit tool result path missing")
        attempt = (source.get("attempts_by_run") or {}).get(candidate.get("run_id"), {})
        if attempt.get("generation_status") in {"failed", "uncertain"}:
            raise ValueError("candidate reservation has uncertain generation provenance")
        if candidate.get("kind") == "editorial_repair":
            attempts = [item for item in registry["reservations"] if item["run_id"] == candidate.get("run_id")]
            if (
                candidate.get("verdict") != "editorial" or not candidate.get("report_sha256")
                or raster.parent != self.export / "editorial_repairs" / "candidates"
                or not isinstance(provenance, dict)
                or provenance.get("lane_id") != candidate.get("lane_id")
                or report.get("review_verdict") != candidate.get("review_verdict")
                or len(attempts) != 1 or attempts[0]["beat_id"] != beat_id
                or attempts[0]["lane_id"] != candidate.get("lane_id")
                or attempts[0]["state"] not in ({"registered", "uncertain"} if historical else {"registered"})
                or attempts[0].get("candidate_sha256") != digest
                or (attempts[0]["state"] == "uncertain" and (
                    attempts[0].get("previous_state") != "registered"
                    or not isinstance(attempts[0].get("detail"), str) or not attempts[0]["detail"].strip()
                ))
            ):
                raise ValueError("invalid or uncertain editorial repair evidence")
        elif candidate.get("verdict") not in {"pass", "fail", "hold"}:
            raise ValueError("unknown strict candidate verdict")
        return candidate

    def register_repair(
        self, beat_id: str, worker_report_path: Path, *, run_id: str, validate_only: bool = False
    ) -> dict[str, Any]:
        """Read-only preflight or immutable registration of one explicit staged tool result."""
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            self._editorial_authorization()
            worker_report_path = Path(worker_report_path)
            payload = worker_report_path.read_bytes()
            report = json.loads(payload)
            generation_run = self._component(report.get("run_id"), "generation run")
            lane_id = self._component(report.get("lane_id"), "lane id")
            registry = self._editorial_registry()
            reservations = [item for item in registry["reservations"] if item["run_id"] == generation_run]
            if len(reservations) != 1 or reservations[0]["beat_id"] != beat_id or reservations[0]["lane_id"] != lane_id:
                raise ValueError("repair must match its exact reserved run, beat and lane")
            reservation = reservations[0]
            raster = Path(reservation["raster_path"])
            if (
                report.get("beat_id") != beat_id or worker_report_path != Path(reservation["report_path"])
                or worker_report_path.is_symlink() or worker_report_path.resolve() != worker_report_path
                or raster.is_symlink() or raster.resolve() != raster or not raster.is_file()
            ):
                raise ValueError("repair must use its exact central staging paths")
            digest, size = sha256_file(raster), _image_dimensions(raster)
            provenance = report.get("generation_provenance")
            expected = {"run_id": generation_run, "beat_id": beat_id, "lane_id": lane_id,
                        "tool_status": "completed", "explicit_tool_result": True,
                        "recovered_by_directory_scan": False, "tool_result_sha256": digest}
            if (
                not isinstance(provenance, dict) or any(provenance.get(key) != value for key, value in expected.items())
                or report.get("staged_sha256") != digest or report.get("generation_status") != "completed"
            ):
                raise ValueError("uncertain or conflicting repair provenance")
            self._references([{"role": "explicit_tool_result", "path": provenance.get("tool_result_path"), "sha256": digest}], "tool result")
            previous = [item for item in registry["repairs"] if item["run_id"] == generation_run]
            payload_digest = hashlib.sha256(payload).hexdigest()
            strict = load_pilot_review(self.project_id)
            source = next(row for row in strict["beats"] if row["beat_id"] == beat_id)
            if previous:
                item = previous[0]
                if item["beat_id"] != beat_id or item["sha256"] != digest or item["worker_report_sha256"] != payload_digest:
                    raise ValueError("registered repair run cannot be changed")
                self._registered_candidate(beat_id, item["path"], source, strict)
                return {"registered": True, "idempotent": True, "candidate": item, "mutated": False}
            if reservation["state"] != "reserved":
                raise ValueError("failed or uncertain generation cannot be retried in the same run")
            data = self._manifest()
            row = next(item for item in data["beats"] if item["beat_id"] == beat_id)
            output = self.export / row["output"]
            baseline = Path(source["baseline_path"])
            if (
                row["baseline_path"] != source["baseline_path"] or row["baseline_sha256"] != source["baseline_sha256"]
                or report.get("baseline_path") != row["baseline_path"] or report.get("baseline_sha256") != row["baseline_sha256"]
                or baseline.is_symlink() or sha256_file(baseline) != row["baseline_sha256"]
                or report.get("current_path") != str(output) or report.get("current_sha256") != row["selected_sha256"]
                or output.is_symlink() or sha256_file(output) != row["selected_sha256"]
            ):
                raise ValueError("repair baseline or current selection changed")
            if row["selection"] == "candidate":
                current_candidate = self._registered_candidate(beat_id, row["selected_path"], source, strict)
                if current_candidate["sha256"] != row["selected_sha256"]:
                    raise ValueError("repair current selection is not its registered source")
            elif (
                row["selection"] != "baseline_fallback" or row["selected_path"] != row["baseline_path"]
                or row["selected_sha256"] != row["baseline_sha256"]
            ):
                raise ValueError("repair current selection is not its immutable baseline")
            parent = report.get("parent_path")
            parent_source = row["selected_path"] if parent == str(output) else parent
            parent_digest = row["baseline_sha256"] if parent_source == row["baseline_path"] else self._registered_candidate(beat_id, parent_source, source, strict)["sha256"]
            if report.get("parent_sha256") != parent_digest:
                raise ValueError("repair parent hash changed")
            self._references([{"role": "parent", "path": parent, "sha256": parent_digest}], "parent")
            for field in ("prompt", "defect", "edit_request", "visual_result"):
                if not isinstance(report.get(field), str) or not report[field].strip():
                    raise ValueError(f"repair report requires non-empty {field}")
            self._references(report.get("supplied_references"), "supplied references")
            inspected = self._references(report.get("inspected_references"), "inspected references")
            if not any(item["path"] == parent for item in report["supplied_references"]):
                raise ValueError("exact repair parent must be an actually supplied reference")
            required_inspected = {(str(output), row["selected_sha256"]), (row["baseline_path"], row["baseline_sha256"])}
            ordered = sorted(data["beats"], key=lambda item: (item.get("beat_order") or 0, item["beat_id"]))
            index = next(i for i, item in enumerate(ordered) if item["beat_id"] == beat_id)
            neighbors = ordered[max(0, index - 1):index] + ordered[index + 1:index + 2]
            reported_neighbors = report.get("neighbors")
            if not isinstance(reported_neighbors, list) or len(reported_neighbors) != len(neighbors):
                raise ValueError("repair requires every current adjacent beat")
            for neighbor in neighbors:
                path = str(self.export / neighbor["output"])
                matches = [item for item in reported_neighbors if isinstance(item, dict) and item.get("beat_id") == neighbor["beat_id"]]
                if len(matches) != 1 or matches[0].get("path") != path or matches[0].get("sha256") != neighbor["selected_sha256"]:
                    raise ValueError("repair requires exact current adjacent beat hashes")
                required_inspected.add((path, neighbor["selected_sha256"]))
            if not required_inspected.issubset({(item["path"], item["sha256"]) for item in inspected}):
                raise ValueError("inspected references must cover current, baseline and both neighbors")
            gates = report.get("gates")
            if not isinstance(gates, dict) or set(gates) != set(DEFAULT_REVIEW_GATES) or any(
                not isinstance(value, str) or value not in REVIEW_GATE_VALUES for value in gates.values()
            ):
                raise ValueError("repair requires exactly thirteen scalar comparative gates")
            evidence = report.get("gate_evidence", {})
            if not isinstance(evidence, dict) or any(key not in gates or not isinstance(value, str) for key, value in evidence.items()):
                raise ValueError("optional gate evidence must be a separate string map")
            if report.get("verdict") not in {"pass", "fail", "hold"}:
                raise ValueError("repair requires a valid review verdict")
            for field in ("issues", "residual_issues", "major_regressions"):
                values = report.get(field)
                if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
                    raise ValueError(f"repair {field} must be a non-empty-string list")
            if report["verdict"] in {"fail", "hold"} and not report["issues"]:
                raise ValueError("fail or hold requires non-empty issues")
            if report["verdict"] == "pass" and any(value in {"fail", "uncertain"} for value in gates.values()):
                raise ValueError("repair pass cannot conceal failed or uncertain gates")
            if any(item.get("sha256") == digest for other in strict["beats"] for item in other.get("candidates") or []) or any(item.get("sha256") == digest for item in registry["repairs"]):
                raise ValueError("duplicate repair raster is already registered")
            for other in registry["reservations"]:
                other_raster = Path(other["raster_path"])
                if other["beat_id"] != beat_id and other_raster.is_file() and sha256_file(other_raster) == digest:
                    raise ValueError("duplicate raster exists in another beat's staging")
            result = {"valid": True, "beat_id": beat_id, "run_id": generation_run,
                      "sha256": digest, "dimensions": size, "visual_approval": False, "mutated": False}
            if validate_only:
                return result
            destination = self.export / "editorial_repairs" / "candidates" / f"{beat_id}_{generation_run}_{digest[:16]}.png"
            report_destination = destination.with_suffix(".worker.json")
            registration_report = dict(report, verdict="editorial", review_verdict=report["verdict"])
            encoded = (json.dumps(registration_report, indent=2, sort_keys=True) + "\n").encode("utf-8")
            if report_destination.exists() and report_destination.read_bytes() != encoded:
                raise ValueError("immutable repair report collision")
            self._space(self.export, raster.stat().st_size + len(encoded) + 1024 * 1024)
            self._assert_lease(run_id)
            self._copy(raster, destination, digest)
            if not report_destination.exists():
                atomic_bytes(report_destination, encoded)
            item = {"beat_id": beat_id, "kind": "editorial_repair", "verdict": "editorial",
                    "review_verdict": report["verdict"],
                    "run_id": generation_run, "lane_id": lane_id, "path": str(destination),
                    "sha256": digest, "dimensions": size, "report": str(report_destination),
                    "report_sha256": sha256_file(report_destination), "worker_report_sha256": payload_digest,
                    "parent_path": parent, "parent_sha256": parent_digest,
                    "registered_at": utc_now(), "registered_by": run_id}
            registry["repairs"].append(item)
            reservation.update(state="registered", completed_at=utc_now(), candidate_sha256=digest)
            self._write_editorial_registry(registry, run_id)
            return {**result, "registered": True, "candidate": item, "mutated": True}

    def _queued_recommendations(self) -> dict[str, list[tuple[Path, bytes, dict[str, Any]]]]:
        """Discover preliminary reviewer evidence without approving or recovering pixels."""
        queue = self.export / "reviewer_queue"
        by_beat: dict[str, list[tuple[Path, bytes, dict[str, Any]]]] = {}
        if not queue.is_dir() or queue.is_symlink():
            return by_beat
        queue_root = queue.resolve()
        for path in queue.rglob("beat_*.recommendation.json"):
            try:
                resolved = path.resolve()
                if path.is_symlink() or queue_root not in resolved.parents:
                    continue
                payload = path.read_bytes()
                report = json.loads(payload)
                report_beat = report.get("beat_id", report.get("beat"))
                if isinstance(report_beat, int):
                    report_beat = f"beat_{report_beat:03d}"
                if not isinstance(report, dict) or not isinstance(report_beat, str) or not report_beat:
                    continue
                by_beat.setdefault(report_beat, []).append((path, payload, report))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return by_beat

    def _compatible_recommendations(
        self,
        beat_id: str,
        row: dict[str, Any],
        candidates: list[dict[str, Any]],
        neighbors: list[dict[str, Any]],
        queued: dict[str, list[tuple[Path, bytes, dict[str, Any]]]],
    ) -> list[dict[str, Any]]:
        def nonempty(value: Any) -> bool:
            return isinstance(value, str) and bool(value.strip())

        expected = {candidate["path"]: candidate["sha256"] for candidate in candidates}
        current_neighbors = {item["beat_id"]: item["sha256"] for item in neighbors}
        result: list[dict[str, Any]] = []
        for path, payload, report in queued.get(beat_id, []):
            try:
                comparisons = report.get(
                    "candidate_comparisons", report.get("compared_candidates", report.get("candidates"))
                )
                compared = report.get("compared_candidate_paths")
                if compared is None and isinstance(comparisons, list):
                    compared = [item.get("path") for item in comparisons if isinstance(item, dict)]
                comparison_map = {
                    item["path"]: item["sha256"]
                    for item in comparisons
                    if isinstance(item, dict)
                } if isinstance(comparisons, list) else {}
                if (
                    report.get("baseline_path", report.get("v2_path")) != row["baseline_path"]
                    or report.get("baseline_sha256", report.get("v2_sha256")) != row["baseline_sha256"]
                    or report.get("source_and_neighbors_reviewed") is not True
                    or not isinstance(compared, list)
                    or len(compared) != len(expected)
                    or len(set(compared)) != len(compared)
                    or set(compared) != set(expected)
                    or not isinstance(comparisons, list)
                    or len(comparisons) != len(expected)
                    or len(comparison_map) != len(expected)
                    or comparison_map != expected
                ):
                    continue
                if (
                    not nonempty(report.get("reviewer"))
                    or not nonempty(report.get("evidence_timestamp"))
                    or not nonempty(report.get("improvement"))
                    or report.get("decision", report.get("proposed_decision"))
                    not in {"use_candidate", "retain_v2", "retain_baseline"}
                ):
                    continue
                decision = report.get("decision", report.get("proposed_decision"))
                if _parse_utc(report["evidence_timestamp"]).tzinfo is None:
                    continue
                if any(
                    not any(
                        nonempty(item.get(field))
                        for field in ("observation", "visual_comparison", "finding", "comparison")
                    )
                    for item in comparisons
                ):
                    continue
                if any(
                    not isinstance(report.get(field), list)
                    or any(not nonempty(value) for value in report[field])
                    for field in ("residual_issues", "major_regressions")
                ):
                    continue
                if decision == "use_candidate" and report["major_regressions"]:
                    continue
                source_evidence = report.get("source_evidence")
                prompt_facts = (
                    source_evidence.get("prompt_facts") if isinstance(source_evidence, dict) else None
                )
                prompt_recorded = (
                    isinstance(source_evidence, dict)
                    and (
                        nonempty(source_evidence.get("prompt"))
                        or nonempty(prompt_facts)
                        or (
                            isinstance(prompt_facts, list) and bool(prompt_facts)
                            and all(nonempty(value) for value in prompt_facts)
                        )
                    )
                )
                structured_source = (
                    isinstance(source_evidence, dict)
                    and nonempty(source_evidence.get("manifest_path", source_evidence.get("manifest")))
                    and (
                        nonempty(source_evidence.get("action"))
                        or nonempty(source_evidence.get("dialogue"))
                    )
                    and nonempty(source_evidence.get("v2_feedback"))
                    and (
                        source_evidence.get("prompt_reviewed_verbatim") is True
                        and prompt_recorded
                        or nonempty(source_evidence.get("manifest"))
                    )
                )
                legacy_source = (
                    nonempty(report.get("source_prompt"))
                    and (nonempty(report.get("source_action")) or nonempty(report.get("source_dialogue")))
                    and nonempty(report.get("v2_feedback"))
                )
                reviewed_source = report.get("source_reviewed")
                packet_source = (
                    isinstance(reviewed_source, dict)
                    and nonempty(reviewed_source.get("prompt"))
                    and (
                        nonempty(reviewed_source.get("action"))
                        or nonempty(reviewed_source.get("dialogue"))
                    )
                    and nonempty(report.get("v2_feedback_reviewed"))
                )
                if not structured_source and not legacy_source and not packet_source:
                    continue
                winner = report.get("proposed_winner") or {
                    "kind": decision,
                    "path": report.get(
                        "proposed_selected_path",
                        report.get("proposed_path", report.get("proposed_winner_path")),
                    ),
                    "sha256": report.get(
                        "proposed_selected_sha256",
                        report.get("proposed_sha256", report.get("proposed_winner_sha256")),
                    ),
                }
                selected_path = winner.get("path")
                selected_hash = (
                    row["baseline_sha256"] if selected_path == row["baseline_path"]
                    else expected.get(selected_path)
                )
                retaining = decision in {"retain_v2", "retain_baseline"}
                if (
                    not selected_hash
                    or winner.get("sha256") != selected_hash
                    or retaining != (selected_path == row["baseline_path"])
                ):
                    continue
                inspected_rows = report.get("neighbors", report.get("inspected_neighbors", []))
                inspected: dict[str, str] = {}
                for item in inspected_rows:
                    neighbor_id = item.get("beat_id", item.get("beat"))
                    if isinstance(neighbor_id, int):
                        neighbor_id = f"beat_{neighbor_id:03d}"
                    inspected[str(neighbor_id)] = item.get("sha256")
                if (
                    len(inspected_rows) != len(current_neighbors)
                    or set(inspected) != set(current_neighbors)
                    or any(
                        not nonempty(item.get("path"))
                        or not Path(item["path"]).is_absolute()
                        or not isinstance(item.get("sha256"), str)
                        or len(item["sha256"]) != 64
                        for item in inspected_rows
                    )
                ):
                    continue
                result.append({
                    "path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest(),
                    "reviewer": report["reviewer"],
                    "evidence_timestamp": report["evidence_timestamp"],
                    "decision": decision, "proposed_winner": winner,
                    "neighbor_hashes_current": inspected == current_neighbors,
                    "central_review_required": True,
                    "note": (
                        "Preliminary evidence only. Recheck exact baseline, candidates, source feedback, "
                        "and current neighbors before the leased reconciler makes a selection."
                    ),
                })
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        return sorted(
            result, key=lambda item: (item["evidence_timestamp"], item["path"]), reverse=True
        )

    def next(self, count: int = MAX_COMPARATIVE_BATCH) -> list[dict[str, Any]]:
        """Return an ascending, read-only shortlist; never make a visual decision."""
        if type(count) is not int or not 1 <= count <= MAX_COMPARATIVE_BATCH:
            raise ValueError("comparative batch size must be between 1 and 6")
        data, strict = self._manifest(), load_pilot_review(self.project_id)
        strict_by_id = {row["beat_id"]: row for row in strict["beats"]}
        chosen = {row["beat_id"]: row for row in data["beats"]}
        pending: list[dict[str, Any]] = []
        queued = self._queued_recommendations()
        ordered = sorted(data["beats"], key=lambda row: (row.get("beat_order") or 0, row["beat_id"]))
        for index, row in enumerate(ordered):
            candidates = self._candidates(strict_by_id[row["beat_id"]])
            if row["comparison_status"] != "pending" and len(candidates) == row.get("registered_candidate_count", 0):
                continue
            neighbors = []
            for neighbor in ordered[max(0, index - 1):index] + ordered[index + 1:index + 2]:
                output = self.export / neighbor["output"]
                if sha256_file(output) != neighbor["selected_sha256"]:
                    raise ValueError("selected neighbor changed")
                neighbors.append({"beat_id": neighbor["beat_id"], "path": str(output), "sha256": neighbor["selected_sha256"]})
            pending.append({
                "beat_id": row["beat_id"], "baseline_path": row["baseline_path"],
                "baseline_sha256": row["baseline_sha256"], "source_context": row.get("source_context"),
                "candidates": candidates,
                "selected_neighbors": neighbors,
                "preliminary_recommendations": self._compatible_recommendations(
                    row["beat_id"], row, candidates, neighbors, queued
                ),
            })
            if len(pending) == count:
                break
        return pending

    def scheduled_batches(self, count: int = MAX_SCHEDULED_COMPARISONS) -> dict[str, Any]:
        """Plan up to 48 comparisons as ordered groups of at most six visual reviews."""
        if type(count) is not int or not 1 <= count <= MAX_SCHEDULED_COMPARISONS:
            raise ValueError("scheduled comparison count must be between 1 and 48")
        sources = {row["beat_id"]: row for row in load_pilot_review(self.project_id)["beats"]}
        rows = sorted(
            (row for row in self._manifest()["beats"] if row["comparison_status"] == "pending"
             or len(self._candidates(sources[row["beat_id"]])) != row.get("registered_candidate_count", 0)),
            key=lambda row: (row.get("beat_order") or 0, row["beat_id"]),
        )[:count]
        beat_ids = [row["beat_id"] for row in rows]
        return {
            "scheduled_count": len(beat_ids),
            "visual_batch_size": MAX_COMPARATIVE_BATCH,
            "batches": [
                beat_ids[index:index + MAX_COMPARATIVE_BATCH]
                for index in range(0, len(beat_ids), MAX_COMPARATIVE_BATCH)
            ],
            "mutated": False,
        }

    def select(
        self,
        beat_id: str,
        report_path: Path,
        *,
        run_id: str,
        revision: bool = False,
    ) -> dict[str, Any]:
        """Apply one immutable comparison while preserving every strict outcome."""
        payload = Path(report_path).read_bytes()
        report = json.loads(payload)
        review_digest = __import__("hashlib").sha256(payload).hexdigest()
        with _pilot_lock(self.pilot_root):
            self._assert_lease(run_id)
            data, strict = self._manifest(), load_pilot_review(self.project_id)
            row = next(item for item in data["beats"] if item["beat_id"] == beat_id)
            source = next(item for item in strict["beats"] if item["beat_id"] == beat_id)
            candidates = self._candidates(source)
            baseline = Path(row["baseline_path"])
            if (
                row["baseline_path"] != source["baseline_path"]
                or row["baseline_sha256"] != source["baseline_sha256"]
                or baseline.is_symlink() or sha256_file(baseline) != row["baseline_sha256"]
            ):
                raise ValueError("immutable baseline source changed")
            journal_path = self.export / ".selection_pending.json"
            pending = json.loads(journal_path.read_text(encoding="utf-8")) if journal_path.exists() else None
            if pending and (pending.get("beat_id") != beat_id or pending.get("review_sha256") != review_digest):
                raise ValueError("finish the pending comparative selection with its exact report")
            output = self.export / row["output"]
            output_digest = sha256_file(output)
            recovering = bool(
                pending
                and pending.get("previous_sha256") == row["selected_sha256"]
                and pending.get("selected_sha256") == output_digest
            )
            if output.is_symlink() or (output_digest != row["selected_sha256"] and not recovering):
                raise ValueError("best-available raster changed outside comparative selection")
            if not candidates:
                raise ValueError("a beat without registered candidates cannot be marked reviewed")
            if row["reviewed"]:
                prior_report = Path(str(row.get("review_report") or ""))
                if prior_report.is_symlink() or not prior_report.is_file() or sha256_file(prior_report) != row.get("review_sha256"):
                    raise ValueError("saved comparative review evidence changed")
                if row.get("review_sha256") == review_digest:
                    if row["selection"] == "candidate":
                        self._registered_candidate(beat_id, row["selected_path"], source, strict)
                    if pending:
                        journal_path.unlink()
                    return {**self.status(data), "idempotent": True}
                if not revision:
                    raise ValueError("a reviewed comparison requires an explicit revision")
                prior_report = Path(str(row.get("review_report") or ""))
                if (
                    not prior_report.is_file()
                    or sha256_file(prior_report) != row.get("review_sha256")
                ):
                    raise ValueError("saved comparative review evidence changed")
            required = ("run_id", "decision", "selected_path", "selected_sha256", "improvement", "reviewer")
            if any(not isinstance(report.get(key), str) or not report[key].strip() for key in required):
                raise ValueError("comparative report has missing required fields")
            resuming_original = bool(pending and pending.get("review_owner") == report["run_id"])
            report_beat = report.get("beat_id", report.get("beat"))
            beat_matches = report_beat == beat_id
            if isinstance(report_beat, int) and beat_id.rsplit("_", 1)[-1].isdigit():
                beat_matches = report_beat == int(beat_id.rsplit("_", 1)[-1])
            if not beat_matches or (report["run_id"] != run_id and not resuming_original):
                raise ValueError("comparative report must match the beat and lease owner")
            if report.get("source_and_neighbors_reviewed") is not True:
                raise ValueError("source, baseline, and every existing adjacent beat must be reviewed")
            reported_baseline_path = report.get("baseline_path", report.get("v2_path"))
            reported_baseline_hash = report.get("baseline_sha256", report.get("v2_sha256"))
            if reported_baseline_path != row["baseline_path"] or reported_baseline_hash != row["baseline_sha256"]:
                raise ValueError("comparative report must identify the exact immutable baseline")
            central_evidence = any(
                field in report for field in (
                    "source_action", "source_dialogue", "source_prompt", "source_prompt_reviewed",
                    "v2_feedback_reviewed", "central_review_note",
                )
            )
            referenced_evidence = "review_evidence" in report
            embedded_review_reference = (
                referenced_evidence
                and isinstance(report.get("review_evidence"), dict)
                and "preliminary_evidence_path" in report["review_evidence"]
            )
            preliminary_reference = "preliminary_evidence" in report
            preliminary_review_reference = "preliminary_review" in report
            preliminary_payload: dict[str, Any] | None = None
            structured_evidence = (
                "source_evidence" in report or "source" in report
                or central_evidence or referenced_evidence or preliminary_reference
                or preliminary_review_reference
            )
            if structured_evidence:
                if embedded_review_reference:
                    reference = report["review_evidence"]
                    for field in (
                        "preliminary_evidence_path", "preliminary_evidence_sha256",
                        "preliminary_reviewer", "preliminary_evidence_timestamp",
                    ):
                        if not isinstance(reference.get(field), str) or not reference[field].strip():
                            raise ValueError(f"embedded review_evidence requires non-empty {field}")
                    source_field = (
                        "source_action" if isinstance(reference.get("source_action"), str)
                        and reference["source_action"].strip() else "source_dialogue"
                    )
                    if not isinstance(reference.get(source_field), str) or not reference[source_field].strip():
                        raise ValueError("embedded review_evidence requires source action or dialogue")
                    if reference.get("central_review_timestamp") is not None and (
                        not isinstance(reference["central_review_timestamp"], str)
                        or _parse_utc(reference["central_review_timestamp"]).tzinfo is None
                    ):
                        raise ValueError("central_review_timestamp must be timezone-aware")
                    reference_path = Path(reference["preliminary_evidence_path"])
                    if (
                        reference_path.is_symlink() or not reference_path.is_file()
                        or sha256_file(reference_path) != reference["preliminary_evidence_sha256"]
                    ):
                        raise ValueError("embedded preliminary review evidence changed")
                    reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
                    packet_candidates = reference_payload.get(
                        "candidate_comparisons",
                        reference_payload.get("compared_candidates", reference_payload.get("candidates")),
                    )
                    packet_map = {
                        item.get("path"): item.get("sha256")
                        for item in packet_candidates or [] if isinstance(item, dict)
                    }
                    expected_map = {item["path"]: item["sha256"] for item in candidates}
                    packet_source = reference_payload.get(
                        "source_evidence", reference_payload.get("source_reviewed")
                    )
                    if (
                        reference_payload.get("reviewer") != reference["preliminary_reviewer"]
                        or reference_payload.get("evidence_timestamp")
                        != reference["preliminary_evidence_timestamp"]
                        or reference_payload.get("v2_path", reference_payload.get("baseline_path"))
                        != row["baseline_path"]
                        or reference_payload.get("v2_sha256", reference_payload.get("baseline_sha256"))
                        != row["baseline_sha256"]
                        or not isinstance(packet_candidates, list)
                        or len(packet_candidates) != len(expected_map)
                        or packet_map != expected_map
                        or reference_payload.get("proposed_winner_path") != report["selected_path"]
                        or reference_payload.get("proposed_winner_sha256") != report["selected_sha256"]
                        or not isinstance(packet_source, dict)
                        or not isinstance(packet_source.get("manifest"), str)
                        or not packet_source["manifest"].strip()
                        or not isinstance(packet_source.get("v2_feedback"), str)
                        or not packet_source["v2_feedback"].strip()
                        or reference.get(source_field) != packet_source.get(
                            "action" if source_field == "source_action" else "dialogue"
                        )
                    ):
                        raise ValueError("embedded review_evidence does not preserve exact comparison evidence")
                elif referenced_evidence:
                    if not any(
                        isinstance(report.get(field), str) and report[field].strip()
                        for field in ("source_action", "source_dialogue")
                    ):
                        raise ValueError("referenced review evidence requires source action or dialogue")
                    reference = report.get("review_evidence")
                    if not isinstance(reference, dict) or reference.get("all_registered_candidates_reviewed") is not True:
                        raise ValueError("review_evidence must confirm all registered candidates were reviewed")
                    for field in ("path", "sha256", "reviewer", "evidence_timestamp"):
                        if not isinstance(reference.get(field), str) or not reference[field].strip():
                            raise ValueError(f"review_evidence requires non-empty {field}")
                    reference_path = Path(reference["path"])
                    if (
                        reference_path.is_symlink() or not reference_path.is_file()
                        or sha256_file(reference_path) != reference["sha256"]
                    ):
                        raise ValueError("referenced review evidence changed")
                    reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
                    if (
                        reference_payload.get("source_and_neighbors_reviewed") is not True
                        or reference_payload.get("reviewer") != reference["reviewer"]
                        or reference_payload.get("evidence_timestamp") != reference["evidence_timestamp"]
                    ):
                        raise ValueError("review_evidence does not preserve the exact reviewed source")
                    source_reviewed = reference_payload.get("source_reviewed")
                    if isinstance(source_reviewed, dict):
                        compared_rows = reference_payload.get("compared_candidates")
                        compared_map = {
                            item.get("path"): item.get("sha256")
                            for item in compared_rows or [] if isinstance(item, dict)
                        }
                        expected_map = {item["path"]: item["sha256"] for item in candidates}
                        if (
                            reference.get("proposed_winner_recovered_from_named_candidate_comparison") is not True
                            or not isinstance(source_reviewed.get("prompt"), str)
                            or not source_reviewed["prompt"].strip()
                            or source_reviewed.get("action") != report.get("source_action")
                            or source_reviewed.get("dialogue") != report.get("source_dialogue")
                            or not isinstance(reference_payload.get("v2_feedback_reviewed"), str)
                            or not reference_payload["v2_feedback_reviewed"].strip()
                            or not isinstance(compared_rows, list)
                            or len(compared_rows) != len(expected_map)
                            or compared_map != expected_map
                            or reference_payload.get("proposed_path") != report["selected_path"]
                            or reference_payload.get("proposed_sha256") != report["selected_sha256"]
                        ):
                            raise ValueError("review_evidence does not preserve the exact reviewed source")
                    elif (
                        reference_payload.get("all_candidates_reviewed") is not True
                        or not isinstance(reference_payload.get("source_prompt"), str)
                        or not reference_payload["source_prompt"].strip()
                        or reference_payload.get("source_action") != report.get("source_action")
                        or reference_payload.get("source_dialogue") != report.get("source_dialogue")
                        or not isinstance(report.get("v2_feedback"), str)
                        or not report["v2_feedback"].strip()
                        or reference_payload.get("v2_feedback") != report["v2_feedback"]
                    ):
                        raise ValueError("review_evidence does not preserve the exact reviewed source")
                elif central_evidence and not preliminary_reference and not preliminary_review_reference:
                    if not any(
                        isinstance(report.get(field), str) and report[field].strip()
                        for field in ("source_action", "source_dialogue")
                    ):
                        raise ValueError("central source evidence requires source action or dialogue")
                    if "source_prompt_reviewed" in report:
                        if report.get("source_prompt_reviewed") is not True:
                            raise ValueError("source_prompt_reviewed must be true")
                        if report.get("v2_feedback_reviewed") is not True:
                            raise ValueError("v2_feedback_reviewed must be true")
                        if (
                            not isinstance(report.get("reviewer_evidence_path"), str)
                            or not report["reviewer_evidence_path"].strip()
                        ):
                            raise ValueError("marker-based central evidence requires reviewer_evidence_path")
                    else:
                        for field in ("source_prompt", "v2_feedback_reviewed"):
                            if not isinstance(report.get(field), str) or not report[field].strip():
                                raise ValueError(f"central source evidence requires non-empty {field}")
                    if not isinstance(report.get("central_review_note"), str) or not report["central_review_note"].strip():
                        raise ValueError("central source evidence requires non-empty central_review_note")
                else:
                    source_evidence = report.get("source_evidence", report.get("source"))
                    if source_evidence is None and preliminary_reference:
                        source_evidence = {
                            "action": report.get("source_action"),
                            "dialogue": report.get("source_dialogue", ""),
                        }
                    if not isinstance(source_evidence, dict) or not any(
                        isinstance(source_evidence.get(field), str) and source_evidence[field].strip()
                        for field in ("action", "dialogue", "prompt_summary")
                    ):
                        raise ValueError("structured source evidence requires action, dialogue, or prompt summary")
                    if "v2_feedback" in report and (
                        not isinstance(report["v2_feedback"], str) or not report["v2_feedback"].strip()
                    ):
                        raise ValueError("v2_feedback must be a non-empty string when supplied")
                    if preliminary_reference:
                        reference = report.get("preliminary_evidence")
                        if not isinstance(reference, dict):
                            raise ValueError("preliminary_evidence must identify immutable evidence")
                        for field in ("path", "sha256", "reviewer", "evidence_timestamp"):
                            if not isinstance(reference.get(field), str) or not reference[field].strip():
                                raise ValueError(f"preliminary_evidence requires non-empty {field}")
                        reference_path = Path(reference["path"])
                        if (
                            reference_path.is_symlink() or not reference_path.is_file()
                            or sha256_file(reference_path) != reference["sha256"]
                        ):
                            raise ValueError("preliminary review evidence changed")
                        preliminary_payload = json.loads(reference_path.read_text(encoding="utf-8"))
                        reviewed_source = preliminary_payload.get("source_reviewed")
                        compared_rows = preliminary_payload.get("compared_candidates")
                        compared_map = {
                            item.get("path"): item.get("sha256")
                            for item in compared_rows or [] if isinstance(item, dict)
                        }
                        expected_map = {item["path"]: item["sha256"] for item in candidates}
                        packet_limitations = preliminary_payload.get(
                            "provenance_limitations", report.get("provenance_limitations")
                        )
                        if (
                            preliminary_payload.get("reviewer") != reference["reviewer"]
                            or preliminary_payload.get("evidence_timestamp") != reference["evidence_timestamp"]
                            or preliminary_payload.get("source_and_neighbors_reviewed") is not True
                            or not isinstance(reviewed_source, dict)
                            or not isinstance(reviewed_source.get("prompt"), str)
                            or not reviewed_source["prompt"].strip()
                            or not any(
                                isinstance(reviewed_source.get(field), str)
                                and reviewed_source[field].strip()
                                for field in ("action", "dialogue")
                            )
                            or not isinstance(preliminary_payload.get("v2_feedback_reviewed"), str)
                            or not preliminary_payload["v2_feedback_reviewed"].strip()
                            or not isinstance(compared_rows, list)
                            or len(compared_rows) != len(expected_map)
                            or compared_map != expected_map
                            or preliminary_payload.get("proposed_path") != report["selected_path"]
                            or preliminary_payload.get("proposed_sha256") != report["selected_sha256"]
                            or not isinstance(packet_limitations, list)
                            or any(
                                not isinstance(value, str) or not value.strip()
                                for value in packet_limitations
                            )
                        ):
                            raise ValueError("preliminary_evidence does not preserve the exact reviewed source")
                    elif preliminary_review_reference:
                        reference = report.get("preliminary_review")
                        if not isinstance(reference, dict):
                            raise ValueError("preliminary_review must identify immutable evidence")
                        for field in ("path", "sha256", "reviewer", "evidence_timestamp"):
                            if not isinstance(reference.get(field), str) or not reference[field].strip():
                                raise ValueError(f"preliminary_review requires non-empty {field}")
                        reference_path = Path(reference["path"])
                        if (
                            reference_path.is_symlink() or not reference_path.is_file()
                            or sha256_file(reference_path) != reference["sha256"]
                        ):
                            raise ValueError("preliminary review evidence changed")
                        preliminary_payload = json.loads(reference_path.read_text(encoding="utf-8"))
                        packet_candidates = preliminary_payload.get(
                            "candidate_comparisons",
                            preliminary_payload.get("compared_candidates", preliminary_payload.get("candidates")),
                        )
                        packet_map = {
                            item.get("path"): item.get("sha256")
                            for item in packet_candidates or [] if isinstance(item, dict)
                        }
                        expected_map = {item["path"]: item["sha256"] for item in candidates}
                        packet_winner = preliminary_payload.get("proposed_winner")
                        if not isinstance(packet_winner, dict):
                            packet_winner = {
                                "path": preliminary_payload.get(
                                    "proposed_selected_path",
                                    preliminary_payload.get(
                                        "proposed_path", preliminary_payload.get("proposed_winner_path")
                                    ),
                                ),
                                "sha256": preliminary_payload.get(
                                    "proposed_selected_sha256",
                                    preliminary_payload.get(
                                        "proposed_sha256", preliminary_payload.get("proposed_winner_sha256")
                                    ),
                                ),
                            }
                        report_source = report.get("source")
                        reviewed_feedback = report.get("v2_feedback_reviewed")
                        if reviewed_feedback is None and isinstance(report_source, dict):
                            reviewed_feedback = report_source.get("v2_feedback")
                        if (
                            preliminary_payload.get("reviewer") != reference["reviewer"]
                            or preliminary_payload.get("evidence_timestamp") != reference["evidence_timestamp"]
                            or preliminary_payload.get("source_and_neighbors_reviewed") is not True
                            or preliminary_payload.get(
                                "v2_path", preliminary_payload.get("baseline_path")
                            ) != row["baseline_path"]
                            or preliminary_payload.get(
                                "v2_sha256", preliminary_payload.get("baseline_sha256")
                            ) != row["baseline_sha256"]
                            or not isinstance(packet_candidates, list)
                            or len(packet_candidates) != len(expected_map)
                            or packet_map != expected_map
                            or packet_winner.get("path") != report["selected_path"]
                            or packet_winner.get("sha256") != report["selected_sha256"]
                            or not isinstance(reviewed_feedback, str)
                            or not reviewed_feedback.strip()
                            or not isinstance(report.get("central_recheck"), str)
                            or not report["central_recheck"].strip()
                            or not isinstance(report.get("reviewed_at"), str)
                            or _parse_utc(report["reviewed_at"]).tzinfo is None
                        ):
                            raise ValueError("preliminary_review does not preserve complete comparison evidence")
                limitations = report.get("provenance_limitations")
                if limitations is not None and (
                    not isinstance(limitations, list) or any(
                        not isinstance(value, str) or not value.strip() for value in limitations
                    )
                ):
                    raise ValueError("provenance_limitations must contain only non-empty strings")
            else:
                for field in (
                    "scope", "source_action_or_dialogue", "source_location", "source_sequence",
                    "source_user_feedback", "provenance_note",
                ):
                    if not isinstance(report.get(field), str) or not report[field].strip():
                        raise ValueError(f"comparative report requires non-empty {field}")
            ordered = sorted(data["beats"], key=lambda item: (item.get("beat_order") or 0, item["beat_id"]))
            row_index = next(index for index, item in enumerate(ordered) if item["beat_id"] == beat_id)
            expected_neighbors = ordered[max(0, row_index - 1):row_index] + ordered[row_index + 1:row_index + 2]
            inspected = report.get(
                "neighbor_evidence" if "neighbor_evidence" in report
                else "neighbors_reviewed" if "source" in report and "neighbors_reviewed" in report
                else "neighbors" if embedded_review_reference
                else "final_inspected_neighbors" if referenced_evidence
                else "inspected_neighbors" if "inspected_neighbors" in report
                else "neighbors_inspected"
            )
            if embedded_review_reference:
                inspected = report["review_evidence"].get("neighbors")
            if not isinstance(inspected, list) or len(inspected) != len(expected_neighbors):
                raise ValueError("neighbors_inspected must identify every existing adjacent beat")
            inspected_by_id: dict[str, dict[str, Any]] = {}
            for item in inspected:
                if not isinstance(item, dict):
                    continue
                neighbor_id = item.get("beat_id", item.get("beat"))
                if isinstance(neighbor_id, int):
                    neighbor_id = next(
                        (row["beat_id"] for row in expected_neighbors
                         if row["beat_id"].rsplit("_", 1)[-1].isdigit()
                         and int(row["beat_id"].rsplit("_", 1)[-1]) == neighbor_id),
                        str(neighbor_id),
                    )
                inspected_by_id[str(neighbor_id or "")] = item
            if set(inspected_by_id) != {item["beat_id"] for item in expected_neighbors}:
                raise ValueError("neighbors_inspected must identify every existing adjacent beat")
            for neighbor in expected_neighbors:
                evidence = inspected_by_id[neighbor["beat_id"]]
                neighbor_output = self.export / neighbor["output"]
                evidence_path = Path(str(evidence.get("selected_path", evidence.get("path")) or ""))
                allowed_paths = {neighbor_output.resolve(), Path(neighbor["selected_path"]).resolve()}
                if (
                    evidence_path.resolve() not in allowed_paths
                    or (evidence.get("selected_sha256") is not None
                        and evidence.get("selected_sha256") != neighbor["selected_sha256"])
                    or (evidence.get("sha256") is not None
                        and evidence.get("sha256") != neighbor["selected_sha256"])
                    or not evidence_path.is_file()
                    or sha256_file(evidence_path) != neighbor["selected_sha256"]
                    or ("neighbor_evidence" in report and (
                        not isinstance(evidence.get("note"), str) or not evidence["note"].strip()
                    ))
                ):
                    raise ValueError("neighbor evidence does not match the current selected raster")
            compared = report.get("compared_candidate_paths")
            expected_paths = [candidate["path"] for candidate in candidates]
            if not isinstance(compared, list) or len(compared) != len(set(compared)) or set(compared) != set(expected_paths):
                raise ValueError("every registered candidate must be compared exactly once")
            if structured_evidence:
                comparisons = report.get("candidate_comparisons")
                if comparisons is None and embedded_review_reference:
                    comparisons = report["review_evidence"].get("candidate_comparisons")
                if comparisons is None and preliminary_reference and preliminary_payload is not None:
                    comparisons = preliminary_payload.get("compared_candidates")
                if isinstance(comparisons, dict):
                    comparison_by_path = {}
                    for digest_prefix, assessment in comparisons.items():
                        matches = [
                            candidate for candidate in candidates
                            if isinstance(digest_prefix, str)
                            and len(digest_prefix) >= 16
                            and candidate["sha256"].startswith(digest_prefix)
                        ]
                        if len(matches) == 1:
                            comparison_by_path[matches[0]["path"]] = {"assessment": assessment}
                else:
                    if not isinstance(comparisons, list) or len(comparisons) != len(candidates):
                        raise ValueError("candidate_comparisons must explain every registered candidate")
                    comparison_by_path = {
                        item.get("path"): item for item in comparisons if isinstance(item, dict)
                    }
                if set(comparison_by_path) != set(expected_paths) or any(
                    not any(
                        isinstance(item.get(field), str) and item[field].strip()
                        for field in ("assessment", "visual_comparison", "finding", "observation")
                    )
                    for item in comparison_by_path.values()
                ):
                    raise ValueError("candidate_comparisons must explain every registered candidate")
                if (
                    limitations is None and not referenced_evidence
                    and not preliminary_reference and not preliminary_review_reference
                    and any(
                    not isinstance(item.get("provenance_notes"), str)
                    or not item["provenance_notes"].strip()
                    for item in comparison_by_path.values()
                    )
                ):
                    raise ValueError(
                        "candidate provenance_notes are required when provenance_limitations are omitted"
                    )
                if any(
                    item.get("sha256") is not None
                    and item.get("sha256") != next(
                        candidate["sha256"] for candidate in candidates if candidate["path"] == path
                    )
                    for path, item in comparison_by_path.items()
                ):
                    raise ValueError("candidate comparison hash does not match registered evidence")
            else:
                notes = report.get("comparison_notes")
                if (
                    not isinstance(notes, list) or len(notes) != len(candidates)
                    or any(not isinstance(note, str) or not note.strip() for note in notes)
                ):
                    raise ValueError("comparison_notes must explain every registered candidate")
            for field in ("residual_issues", "major_regressions"):
                if not isinstance(report.get(field), list) or any(not isinstance(v, str) or not v.strip() for v in report[field]):
                    raise ValueError(f"{field} must contain only non-empty strings")
            selected: dict[str, Any] | None = None
            if report["decision"] == "use_candidate":
                if report["major_regressions"]:
                    raise ValueError("a candidate with a major regression cannot be selected")
                matches = [candidate for candidate in candidates if candidate.get("path") == report["selected_path"]]
                if len(matches) != 1:
                    raise ValueError("selected candidate must be exact registered evidence")
                selected = self._registered_candidate(beat_id, report["selected_path"], source, strict)
                digest = selected.get("sha256")
                editorial = selected.get("kind") == "editorial_repair"
                if (
                    report.get("historical_strict_verdict") is not None
                    and report.get("historical_strict_verdict") != ("not_applicable" if editorial else selected.get("verdict"))
                ):
                    raise ValueError("historical strict verdict must be preserved exactly")
                if any(
                    other["beat_id"] != beat_id and any(c.get("sha256") == digest for c in other.get("candidates") or [])
                    for other in strict["beats"]
                ):
                    raise ValueError("candidate raster is registered for another beat")
                candidate_path = Path(selected["path"])
                if candidate_path.is_symlink() or sha256_file(candidate_path) != digest:
                    raise ValueError("registered candidate raster changed")
                strict_report = Path(str(selected.get("report") or ""))
                if selected.get("report_sha256") and sha256_file(strict_report) != selected["report_sha256"]:
                    raise ValueError("strict candidate report changed")
                strict_payload = json.loads(strict_report.read_text(encoding="utf-8"))
                if editorial:
                    if strict_payload.get("review_verdict") == "hold" or any(
                        value == "uncertain" for value in strict_payload["gates"].values()
                    ):
                        raise ValueError("uncertain or hold editorial evidence cannot be selected")
                    if report.get("editorial_gates") != strict_payload["gates"]:
                        raise ValueError("editorial gates must preserve exact immutable review findings")
                    if strict_payload["major_regressions"] or (
                        any(value == "fail" for value in strict_payload["gates"].values())
                        and not report["residual_issues"]
                    ):
                        raise ValueError("editorial failures require honest residual issues and no major regressions")
                    if not set(strict_payload["residual_issues"]).issubset(set(report["residual_issues"])):
                        raise ValueError("editorial residual issues cannot be concealed")
                    if (
                        report.get("current_path") != str(output)
                        or report.get("current_sha256") != (pending.get("previous_sha256") if pending else row["selected_sha256"])
                        or not isinstance(report.get("improvement_over_current"), str)
                        or not report["improvement_over_current"].strip()
                    ):
                        raise ValueError("editorial comparison must establish gain over exact current selection")
                if strict_payload.get("generation_status") in {"failed", "uncertain"}:
                    raise ValueError("candidate has conflicting or uncertain generation provenance")
                provenance = strict_payload.get("generation_provenance")
                if provenance is None:
                    provenance_status = "legacy_unrecorded"
                else:
                    required = {
                        "run_id": selected.get("run_id"), "beat_id": beat_id,
                        "tool_status": "completed", "explicit_tool_result": True,
                        "recovered_by_directory_scan": False, "tool_result_sha256": digest,
                    }
                    if not isinstance(provenance, dict) or any(
                        provenance.get(key) != value for key, value in required.items()
                    ):
                        raise ValueError("candidate has conflicting or uncertain generation provenance")
                    provenance_status = "verified"
            elif report["decision"] in {"retain_baseline", "retain_v2"}:
                digest = row["baseline_sha256"]
                provenance_status = "baseline"
                if report.get("historical_strict_verdict") not in {None, "not_selected"}:
                    raise ValueError("baseline retention cannot claim a selected strict verdict")
                if report["selected_path"] != row["baseline_path"]:
                    raise ValueError("retain_baseline must select the exact baseline")
            else:
                raise ValueError("decision must be use_candidate, retain_baseline, or retain_v2")
            if report["selected_sha256"] != digest:
                raise ValueError("selected hash does not match immutable evidence")
            evidence = self.export / "reviews" / f"{beat_id}_{review_digest[:16]}.json"
            if evidence.exists() and evidence.read_bytes() != payload:
                raise ValueError("comparative evidence digest collision")
            self._space(self.export, len(payload) + 1024 * 1024)
            if not evidence.exists():
                atomic_bytes(evidence, payload)
            if not pending:
                atomic_json(journal_path, {
                    "beat_id": beat_id, "review_sha256": review_digest,
                    "previous_sha256": row["selected_sha256"], "selected_sha256": digest,
                    "review_owner": report["run_id"], "created_at": utc_now(),
                })
            self._assert_lease(run_id)
            self._copy(Path(report["selected_path"]), output, digest, replace=True)
            if row.get("review_sha256"):
                row.setdefault("review_history", []).append({
                    "report": row["review_report"], "sha256": row["review_sha256"],
                    "selected_path": row["selected_path"],
                    "selected_sha256": row["selected_sha256"],
                })
            row.update({
                "selected_path": report["selected_path"], "selected_sha256": digest,
                "dimensions": _image_dimensions(Path(report["selected_path"])),
                "selection": "candidate" if selected else "baseline_fallback",
                "comparison_status": "reviewed", "reviewed": True, "reviewed_at": utc_now(),
                "strict_verdict": selected.get("verdict") if selected and selected.get("kind") != "editorial_repair" else None,
                "editorial_repair": bool(selected and selected.get("kind") == "editorial_repair"),
                "improvement": report["improvement"], "residual_issues": report["residual_issues"],
                "review_report": str(evidence), "review_sha256": review_digest,
                "reviewer": report["reviewer"], "comparative_run_id": run_id,
                "candidate_provenance_status": provenance_status,
                "registered_candidate_count": len(candidates),
            })
            data["updated_at"] = utc_now()
            self._assert_lease(run_id)
            atomic_json(self.export / "manifest.json", data)
            self._assert_lease(run_id)
            journal_path.unlink()
            return {**self.status(data), "idempotent": False}

    def verify(self) -> dict[str, Any]:
        """Read-only integrity verification; existence alone never means repair completion."""
        manifest_path = self.export / "manifest.json"
        signature = sha256_file(manifest_path)
        strict = load_pilot_review(self.project_id)
        data = self._manifest()
        if (self.export / ".selection_pending.json").exists():
            raise ValueError("pending selection transaction must be recovered before verification")
        sources = {row["beat_id"]: row for row in strict["beats"]}
        rows = data["beats"]
        if len(sources) != len(rows) or {row["beat_id"] for row in rows} != set(sources):
            raise ValueError("complete unique ordered output set is required")
        expected_order = [row["beat_id"] for row in sorted(strict["beats"], key=lambda item: (item.get("beat_order") or 0, item["beat_id"]))]
        if [row["beat_id"] for row in rows] != expected_order or len({row["output"] for row in rows}) != len(rows):
            raise ValueError("complete unique ordered output set is required")
        for row in rows:
            source = sources[row["beat_id"]]
            baseline = Path(row["baseline_path"])
            output = self.export / row["output"]
            if (
                row["baseline_path"] != source["baseline_path"] or row["baseline_sha256"] != source["baseline_sha256"]
                or baseline.is_symlink() or not baseline.is_file() or sha256_file(baseline) != row["baseline_sha256"]
            ):
                raise ValueError("immutable baseline source changed")
            if (
                output.is_symlink() or output.resolve() != output or self.export not in output.parents
                or not output.is_file() or sha256_file(output) != row["selected_sha256"]
                or _image_dimensions(output) != row["dimensions"]
            ):
                raise ValueError("selected export output hash or dimensions changed")
            if row["selection"] == "candidate":
                candidate = self._registered_candidate(row["beat_id"], row["selected_path"], source, strict)
                if candidate["sha256"] != row["selected_sha256"] or bool(row.get("editorial_repair")) != (candidate.get("kind") == "editorial_repair"):
                    raise ValueError("selected source registration disagrees with output")
                if candidate.get("kind") == "editorial_repair" and row.get("strict_verdict") is not None:
                    raise ValueError("editorial evidence cannot claim a strict pass")
            elif row["selection"] != "baseline_fallback" or row["selected_path"] != row["baseline_path"] or row["selected_sha256"] != row["baseline_sha256"]:
                raise ValueError("selected baseline source changed")
            if row["reviewed"]:
                evidence = Path(str(row.get("review_report") or ""))
                if evidence.is_symlink() or not evidence.is_file() or sha256_file(evidence) != row.get("review_sha256"):
                    raise ValueError("immutable comparative review evidence changed")
                review = json.loads(evidence.read_text(encoding="utf-8"))
                if review.get("selected_path") != row["selected_path"] or review.get("selected_sha256") != row["selected_sha256"]:
                    raise ValueError("immutable comparative review and selected source disagree")
        selected_paths = {row["selected_path"] for row in rows if row["selection"] == "candidate"}
        for candidate in self._editorial_registry()["repairs"]:
            # Rejected/uncertain history remains hash-verifiable evidence, not a
            # promotion-eligible source. Only actual selections require certainty.
            self._registered_candidate(
                candidate["beat_id"], candidate["path"], sources[candidate["beat_id"]], strict,
                historical=candidate["path"] not in selected_paths,
            )
        if sha256_file(manifest_path) != signature:
            raise ValueError("collection changed during read-only verification; verify again")
        return {"valid": True, "complete": True, "total_images": len(rows),
                "expected_total": len(sources), "ordered_beat_ids": expected_order, "verified_outputs": len(rows),
                "verified_selected_sources": len(rows), "verified_baselines": len(rows),
                "verified_editorial_reports": len(self._editorial_registry()["repairs"]),
                "pending_selection": False, "mutated": False}
