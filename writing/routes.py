"""Writing APIs: draft CRUD, PDF import/export, versions."""
from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from writing.draft_store import (
    delete_draft,
    list_draft_summaries,
    list_versions,
    read_draft,
    restore_version_to_draft,
    save_version,
    validate_project_id,
    write_draft,
)
from writing.pdf_export import ExportBody, build_pdf
from writing.screenplay_import import import_pdf_bytes

class DraftSaveBody(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    title: str = ""
    author: str = ""
    editorEntered: bool = False
    beats: list[dict[str, Any]] = Field(default_factory=list)
    script_type: str = Field(default="", alias="scriptType")
    working_title_note: str = Field(default="", alias="workingTitleNote")
    contact_email: str = Field(default="", alias="contactEmail")
    copyright_line: str = Field(default="", alias="copyrightLine")
    production_company: str = Field(default="", alias="productionCompany")


class VersionSaveBody(DraftSaveBody):
    label: str = Field(default="", max_length=200)


class ImportReviewBody(BaseModel):
    beats: list[dict[str, Any]] = Field(default_factory=list, max_length=20000)


class ImportApplyBody(ImportReviewBody):
    ops: list[dict[str, Any]] = Field(default_factory=list, max_length=2000)


MAX_IMPORT_PDF_BYTES = 35 * 1024 * 1024

router = APIRouter(tags=["writing"])


def _require_project_id(project_id: str | None) -> str:
    if not project_id or not str(project_id).strip():
        raise HTTPException(
            status_code=400,
            detail="Missing project_id (query parameter).",
        )
    try:
        return validate_project_id(str(project_id).strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/api/import-pdf")
async def api_import_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    name = (file.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a .pdf file.",
        )
    data = await file.read()
    if len(data) > MAX_IMPORT_PDF_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"PDF too large (max {MAX_IMPORT_PDF_BYTES // (1024 * 1024)} MB).",
        )
    if len(data) < 64:
        raise HTTPException(status_code=400, detail="File is empty or too small.")
    try:
        return import_pdf_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"Could not read this PDF: {exc}",
        ) from exc


@router.get("/api/drafts")
def api_list_drafts() -> dict[str, Any]:
    """List autosaved projects on disk (for home page)."""
    return {"drafts": list_draft_summaries()}


@router.get("/api/draft")
def api_get_draft(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    data = read_draft(pid)
    if data is None:
        raise HTTPException(status_code=404, detail="No draft file for this project.")
    return data


@router.post("/api/draft")
def api_save_draft(
    body: DraftSaveBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    return write_draft(pid, body.model_dump())


@router.delete("/api/draft")
def api_delete_draft(project_id: str = Query(..., min_length=8, max_length=64)) -> dict[str, str]:
    pid = _require_project_id(project_id)
    delete_draft(pid)
    return {"ok": "true"}


@router.post("/api/draft/version")
def api_save_named_version(
    body: VersionSaveBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    data = body.model_dump()
    label = str(data.pop("label", "") or "")[:200]
    return save_version(pid, data, label=label)


@router.get("/api/draft/versions")
def api_list_named_versions(
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    return {"versions": list_versions(pid)}


@router.post("/api/draft/restore-version")
def api_restore_named_version(
    project_id: str = Query(..., min_length=8, max_length=64),
    version_id: str = Query(..., min_length=16, max_length=16),
) -> dict[str, Any]:
    pid = _require_project_id(project_id)
    out = restore_version_to_draft(pid, version_id)
    if out is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    return out


@router.post("/api/draft/import-review")
def api_import_review(
    body: ImportReviewBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    """Element-type repair suggestions for the editor's current beats (nothing is written)."""
    pid = _require_project_id(project_id)
    from writing.import_review import review_import

    return {"ok": True, **review_import(pid, body.beats)}


@router.post("/api/draft/import-review/apply")
def api_import_review_apply(
    body: ImportApplyBody,
    project_id: str = Query(..., min_length=8, max_length=64),
) -> dict[str, Any]:
    """Accepted suggestions applied to the posted beats; the editor saves the result as usual."""
    _require_project_id(project_id)
    from writing.import_review import apply_import_ops

    return {"ok": True, **apply_import_ops(body.beats, body.ops)}


@router.post("/api/export-pdf")
def api_export_pdf(body: ExportBody) -> Response:
    try:
        data = build_pdf(body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    safe = re.sub(r"[^\w\s-]", "", body.title or "scriptbox")[:60].strip() or "scriptbox"
    safe = re.sub(r"[-\s]+", "-", safe)
    filename = f"{safe}.pdf"
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


