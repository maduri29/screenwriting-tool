"""Image feedback APIs: per-beat verdicts and the repair-brief export. Same auth gate as the storyboard routes."""
from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from storyboard import image_feedback

router = APIRouter(tags=["feedback"])
logger = logging.getLogger(__name__)


class FeedbackBody(BaseModel):
    status: Literal["unreviewed", "ok", "fix"]
    categories: list[str] = Field(default_factory=list, max_length=len(image_feedback.CATEGORIES))
    note: str = Field(default="", max_length=image_feedback.MAX_NOTE)


class BulkOkBody(BaseModel):
    shot_ids: list[str] = Field(..., min_length=1, max_length=2000)


def _pid(project_id: str) -> str:
    from storyboard.routes import _require_project_id

    return _require_project_id(project_id)


def _title(pid: str) -> str:
    from writing.draft_store import read_draft

    return str((read_draft(pid) or {}).get("title") or pid)


def _refresh_brief(pid: str) -> str | None:
    try:
        return str(image_feedback.refresh_brief(pid, _title(pid)))
    except Exception:  # the verdict is already saved; a stale brief must not fail the save
        logger.exception("Could not refresh the repair brief for %s", pid)
        return None


def _errors(exc: Exception) -> HTTPException:
    if isinstance(exc, LookupError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/api/prepro/feedback")
def api_feedback(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    pulled = image_feedback.pull_repaired_stills(pid)
    if pulled:
        logger.info("Pulled %d repaired stills for %s: %s", len(pulled), pid, ", ".join(pulled))
    if pulled or not image_feedback.latest_brief_path(pid).is_file():
        _refresh_brief(pid)
    return image_feedback.review_payload(pid, _title(pid))


@router.put("/api/prepro/feedback/beat")
def api_feedback_beat(
    body: FeedbackBody,
    project_id: str = Query(..., min_length=8, max_length=64),
    shot_id: str = Query(..., min_length=1, max_length=64),
) -> dict[str, Any]:
    pid = _pid(project_id)
    try:
        entry = image_feedback.save_feedback(pid, shot_id, body.status, body.categories, body.note)
    except (ValueError, LookupError) as exc:
        raise _errors(exc) from exc
    return {"ok": True, "shot_id": shot_id, "entry": entry, "brief_path": _refresh_brief(pid)}


@router.post("/api/prepro/feedback/mark-ok")
def api_feedback_mark_ok(body: BulkOkBody, project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    changed = image_feedback.mark_unreviewed_ok(pid, body.shot_ids)
    return {"ok": True, "changed": changed, "feedback": image_feedback.read_feedback(pid), "brief_path": _refresh_brief(pid)}


@router.get("/api/prepro/feedback/thumb")
def api_feedback_thumb(
    project_id: str = Query(..., min_length=8, max_length=64),
    shot_id: str = Query(..., min_length=1, max_length=64),
    w: int = Query(640),
) -> FileResponse:
    pid = _pid(project_id)
    try:
        path = image_feedback.thumbnail(pid, shot_id, w)
    except (ValueError, LookupError) as exc:
        raise _errors(exc) from exc
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})


@router.post("/api/prepro/feedback/export")
def api_feedback_export(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _pid(project_id)
    brief, path = image_feedback.build_brief(pid, _title(pid))
    return {"ok": True, "path": str(path), "latest_path": str(image_feedback.latest_brief_path(pid)), "count": len(brief["beats"]), "brief": brief}
