"""Disk-backed repair and checkpointing for resumable beat generation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from storyboard.generation_policy import atomic_bytes, atomic_json, utc_now
from storyboard.image_providers import is_stub_image_path
from storyboard.prepro_store import assets_dir


def _usable(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 1000 and not is_stub_image_path(path)
    except OSError:
        return False


def _newest_candidate(shot_root: Path) -> Path | None:
    folder = shot_root / "candidates"
    if not folder.is_dir():
        return None
    candidates = [path for path in folder.glob("attempt_*.png") if _usable(path)]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def build_generation_checkpoint(project_id: str, shots: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe exactly where a sequential run should safely resume."""
    root = assets_dir(project_id)
    rows: list[dict[str, Any]] = []
    next_pending: str | None = None
    for index, shot in enumerate(shots, start=1):
        sid = str(shot.get("id") or "")
        shot_root = root / "shots" / sid
        selected = _usable(shot_root / "selected.png")
        pending = _usable(shot_root / "pending.png")
        state = "accepted" if selected else "pending_review" if pending else "missing"
        if state != "accepted" and next_pending is None:
            next_pending = sid
        rows.append(
            {
                "beat_id": sid,
                "beat_order": shot.get("beat_order") or index,
                "sequence_id": shot.get("sequence_id"),
                "state": state,
            }
        )
    checkpoint = {
        "schema_version": "storyboard-generation-checkpoint-v1",
        "updated_at": utc_now(),
        "next_pending_beat": next_pending,
        "counts": {
            "total": len(rows),
            "accepted": sum(row["state"] == "accepted" for row in rows),
            "pending_review": sum(row["state"] == "pending_review" for row in rows),
            "missing": sum(row["state"] == "missing" for row in rows),
        },
        "beats": rows,
    }
    atomic_json(root / "generation_checkpoint.json", checkpoint)
    return checkpoint


def reconcile_generation_assets(
    project_id: str, bundle: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover finished image files without ever promoting them past human review.

    A crash can happen after a candidate is saved but before the bundle is updated.
    The newest candidate is recovered as ``pending.png`` so it remains visible and
    repairable; only an existing ``selected.png`` is considered accepted.
    """
    out = dict(bundle)
    shots = [dict(row) for row in ((out.get("shot_plan") or {}).get("shots") or [])]
    root = assets_dir(project_id)
    recovered: list[str] = []
    for shot in shots:
        sid = str(shot.get("id") or "")
        if not sid:
            continue
        shot_root = root / "shots" / sid
        selected = shot_root / "selected.png"
        pending = shot_root / "pending.png"
        if _usable(selected):
            shot["status"] = "accepted"
            continue
        if _usable(pending):
            shot["status"] = "pending_review"
            continue
        candidate = _newest_candidate(shot_root)
        if candidate:
            atomic_bytes(pending, candidate.read_bytes())
            shot["status"] = "pending_review_recovered"
            recovered.append(sid)
            continue
        if shot.get("status") in {
            "accepted",
            "pending_review",
            "pending_review_recovered",
            "verifying",
        }:
            shot["status"] = "missing_asset"
    out["shot_plan"] = {"shots": shots}
    checkpoint = build_generation_checkpoint(project_id, shots)
    return out, {"recovered_beats": recovered, "checkpoint": checkpoint}


def existing_repair_source(project_id: str, shot_id: str) -> tuple[Path, str] | None:
    """Return the best user-visible image to edit instead of regenerating blind."""
    root = assets_dir(project_id) / "shots" / shot_id
    candidates: list[tuple[float, Path, str]] = []
    for name, label in (("pending.png", "pending review still"), ("selected.png", "accepted still")):
        path = root / name
        if _usable(path):
            candidates.append((path.stat().st_mtime, path, label))
    newest = _newest_candidate(root)
    if newest:
        candidates.append((newest.stat().st_mtime, newest, "latest generated candidate"))
    if not candidates:
        return None
    _, path, label = max(candidates, key=lambda row: row[0])
    return path, label
