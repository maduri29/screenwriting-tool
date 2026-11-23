"""Cursor GenerateImage fallback queue (agent-fulfilled).

HTTP providers cannot call Cursor's chat GenerateImage tool. When they fail,
we enqueue beat jobs under the project assets dir. A Cursor agent fulfills
each job with GenerateImage and writes PNG bytes to the staging path; the next
Generate for that beat picks the staged image up via ``try_load_staging``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from storyboard.prepro_store import assets_dir

QUEUE_NAME = "cursor_generate_queue.json"
STAGING_DIRNAME = "cursor_staging"


class CursorGenerateImageNeeded(RuntimeError):
    """Raised when a beat must be fulfilled via Cursor GenerateImage."""

    def __init__(self, job: dict[str, Any]):
        self.job = job
        shot = job.get("shot_id") or "?"
        super().__init__(f"Cursor GenerateImage needed for {shot}")


def cursor_fallback_enabled(preferred: str | None = None) -> bool:
    pref = (preferred or "").strip().lower()
    if pref == "cursor":
        return True
    if pref and pref not in ("", "auto", "fallback"):
        # Explicit non-cursor provider: only use cursor if listed in chain env.
        chain = os.environ.get("PREPRO_IMAGE_FALLBACK_CHAIN", "")
        return "cursor" in [p.strip().lower() for p in chain.split(",") if p.strip()]
    disabled = os.environ.get("PREPRO_CURSOR_GENERATEIMAGE", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    )
    return not disabled


def queue_path(project_id: str) -> Path:
    return assets_dir(project_id) / QUEUE_NAME


def staging_dir(project_id: str) -> Path:
    return assets_dir(project_id) / STAGING_DIRNAME


def staging_path_for(project_id: str, shot_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", shot_id)[:80]
    return staging_dir(project_id) / f"{safe}.png"


def read_queue(project_id: str) -> dict[str, Any]:
    path = queue_path(project_id)
    if not path.is_file():
        return {"project_id": project_id, "jobs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"project_id": project_id, "jobs": []}
    if not isinstance(data, dict):
        return {"project_id": project_id, "jobs": []}
    data.setdefault("project_id", project_id)
    data.setdefault("jobs", [])
    return data


def write_queue(project_id: str, payload: dict[str, Any]) -> Path:
    path = queue_path(project_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def upsert_job(project_id: str, job: dict[str, Any]) -> dict[str, Any]:
    payload = read_queue(project_id)
    jobs = list(payload.get("jobs") or [])
    sid = str(job.get("shot_id") or "")
    jobs = [j for j in jobs if str(j.get("shot_id")) != sid]
    jobs.append(job)
    payload["jobs"] = jobs
    payload["project_id"] = project_id
    payload["instruction"] = (
        "For each pending job, call Cursor GenerateImage with description=prompt "
        "(MUST keep costume_compact / WARDROBE LOCK + EXPRESSION LOCK verbatim — "
        "never paraphrase away costumes; never copy likeness-photo smile into every frame), "
        "filename=filename, reference_image_paths=reference_image_paths, aspect_ratio=16:9. "
        "Save/copy the result to staging_path, then click Generate again for that "
        "beat in the storyboard UI."
    )
    write_queue(project_id, payload)
    return job


def remove_job(project_id: str, shot_id: str) -> None:
    payload = read_queue(project_id)
    jobs = [j for j in (payload.get("jobs") or []) if str(j.get("shot_id")) != shot_id]
    payload["jobs"] = jobs
    write_queue(project_id, payload)


def build_job(
    project_id: str,
    shot: dict[str, Any],
    *,
    prompt: str,
    reference_paths: list[str],
    api_errors: list[str] | None = None,
) -> dict[str, Any]:
    from storyboard.generation_policy import truncate_prompt_from_end

    shot_id = str(shot.get("id") or "")
    focus = str(shot.get("dialogue") or shot.get("action") or "").strip()
    full = (prompt or focus or "cinematic storyboard still").strip()
    # Extract early WARDROBE + EXPRESSION locks for agents even if they paraphrase action.
    costume_compact = ""
    expression_compact = ""
    lines = full.splitlines()
    for i, line in enumerate(lines):
        if "WARDROBE LOCK" in line:
            costume_compact = line.strip()
            if i + 1 < len(lines) and lines[i + 1].strip() and "WARDROBE LOCK" not in lines[i + 1]:
                costume_compact += "\n" + lines[i + 1].strip()
            break
    if not costume_compact:
        for line in lines:
            if "COSTUME LOCK" in line:
                costume_compact = line.strip()[:500]
                break
    for line in lines:
        if "EXPRESSION LOCK" in line:
            expression_compact = line.strip()
            break
    cast_compact = ""
    off_camera_compact = ""
    stage_compact = ""
    for line in lines:
        if line.startswith("CAST LOCK"):
            cast_compact = line.strip()
        if line.startswith("OFF-CAMERA ONLY"):
            off_camera_compact = line.strip()
        if line.startswith("STAGE LOCK"):
            stage_compact = line.strip()
    lock_prefix = "\n".join(
        p
        for p in (
            costume_compact,
            expression_compact,
            cast_compact,
            off_camera_compact,
            stage_compact,
        )
        if p
    )
    max_chars = int(os.environ.get("CURSOR_IMAGE_PROMPT_MAX_CHARS", "6000"))
    description = truncate_prompt_from_end(full, max_chars)
    if lock_prefix and (
        "WARDROBE LOCK" not in description[:900] or "EXPRESSION LOCK" not in description[:900]
    ):
        description = truncate_prompt_from_end(
            lock_prefix + "\n" + description, max_chars
        )
    staging = staging_path_for(project_id, shot_id)
    return {
        "project_id": project_id,
        "shot_id": shot_id,
        "beat_order": shot.get("beat_order"),
        "sequence_id": shot.get("sequence_id"),
        "action": shot.get("action") or "",
        "dialogue": shot.get("dialogue") or "",
        "prompt": description,
        "costume_compact": costume_compact,
        "expression_compact": expression_compact,
        "filename": f"{shot_id}.png",
        "aspect_ratio": "16:9",
        "reference_image_paths": reference_paths,
        "staging_path": str(staging),
        "status": "pending",
        "api_errors": list(api_errors or []),
        "instruction": (
            "GenerateImage description MUST include costume_compact / WARDROBE LOCK and "
            "EXPRESSION LOCK verbatim; do not paraphrase away costumes; do not copy "
            "likeness-photo smile/expression into every frame."
        ),
    }


def try_load_staging(project_id: str, shot_id: str) -> bytes | None:
    path = staging_path_for(project_id, shot_id)
    if not path.is_file() or path.stat().st_size < 1000:
        return None
    data = path.read_bytes()
    return data if data else None


def clear_staging(project_id: str, shot_id: str) -> None:
    """Drop the queue job and staged PNG once the image has been handed to the pipeline."""
    remove_job(project_id, shot_id)
    try:
        staging_path_for(project_id, shot_id).unlink(missing_ok=True)
    except OSError:
        pass
