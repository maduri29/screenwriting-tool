"""Opt-in execution dumps: every storyboard stage writes its inputs and outputs to disk.

Enable with ``SCRIPTBOX_EXECUTION_DUMPS=1``. Output goes to ``execution_dumps/`` at the
repo root (override with ``SCRIPTBOX_EXECUTION_DUMPS_DIR``). The folder holds full
screenplay text, prompts, and generated images, so it is gitignored, dockerignored,
and blocked by ``scripts/check_secrets.sh``.

Every stage folder has the same shape::

    execution_dumps/<project_id>/<run_id>/
        manifest.json                 ordered list of stages
        001_import_pdf/
            input.json                what the stage started from
            output.json               what it produced (missing = the stage failed)
            files/                    PDFs, images, video, prompt text referenced by path
        028_beat_001/
            input.json, output.json
            attempt_01/input.json, output.json, files/

Uploading a script (bootstrap) starts a new run; every later stage, including Recompute,
appends to the project's active run.
Dump failures are logged and never interrupt the pipeline.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from storyboard.offline_mode import offline_mode

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def dumps_enabled() -> bool:
    flag = (os.environ.get("SCRIPTBOX_EXECUTION_DUMPS") or "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def dumps_root() -> Path:
    override = (os.environ.get("SCRIPTBOX_EXECUTION_DUMPS_DIR") or "").strip()
    return Path(override).expanduser().resolve() if override else ROOT_DIR / "execution_dumps"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "")).strip("._")
    return cleaned[:120] or "item"


def _safe_relpath(name: str) -> Path:
    return Path(*[_safe(part) for part in str(name).replace("\\", "/").split("/") if part not in ("", ".", "..")])


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"omitted_bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


class DumpStage:
    """A stage folder; every method is a no-op when dumps are disabled.

    ``input()`` and ``output()`` merge named sections into ``input.json`` / ``output.json``
    and may be called several times as a stage progresses. Section values may be callables,
    evaluated only when dumps are on.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self._docs: dict[str, dict[str, Any]] = {"input": {}, "output": {}}

    def __bool__(self) -> bool:
        return self.path is not None

    def _merge(self, kind: str, sections: dict[str, Any]) -> None:
        if self.path is None:
            return
        try:
            doc = self._docs[kind]
            for key, value in sections.items():
                doc[key] = value() if callable(value) else value
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / f"{kind}.json").write_text(
                json.dumps(_jsonable(doc), indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("execution dump %s write failed: %s", kind, exc)

    def input(self, **sections: Any) -> None:
        self._merge("input", sections)

    def output(self, **sections: Any) -> None:
        self._merge("output", sections)

    def file(self, name: str, data: bytes | str | Callable[[], bytes | str]) -> str | None:
        """Write a binary/text artifact under ``files/``; returns its path relative to the stage."""
        if self.path is None:
            return None
        try:
            value = data() if callable(data) else data
            rel = Path("files") / _safe_relpath(name)
            target = self.path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, bytes):
                target.write_bytes(value)
            else:
                target.write_text(str(value), encoding="utf-8")
            return rel.as_posix()
        except Exception as exc:  # noqa: BLE001
            log.warning("execution dump file %s failed: %s", name, exc)
            return None

    def child(self, name: str) -> "DumpStage":
        if self.path is None:
            return self
        return DumpStage(self.path / _safe(name))


NULL_STAGE = DumpStage(None)


def _run_dir(project_id: str, *, new_run: bool) -> Path:
    project_dir = dumps_root() / _safe(project_id)
    pointer = project_dir / "ACTIVE_RUN"
    if not new_run and pointer.is_file():
        run_dir = project_dir / _safe(pointer.read_text(encoding="utf-8").strip())
        if (run_dir / "manifest.json").is_file():
            return run_dir
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    run_dir = project_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project_id": project_id,
        "run_id": run_id,
        "started_at": _utc_now(),
        "offline": offline_mode(),
        "steps": [],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pointer.write_text(run_id, encoding="utf-8")
    return run_dir


def begin_stage(
    project_id: str, stage: str, *, new_run: bool = False, meta: dict[str, Any] | None = None
) -> DumpStage:
    """Allocate the next numbered stage folder in the project's active run."""
    if not dumps_enabled() or not project_id:
        return NULL_STAGE
    try:
        with _LOCK:
            run_dir = _run_dir(project_id, new_run=new_run)
            manifest_path = run_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            steps = list(manifest.get("steps") or [])
            dirname = f"{len(steps) + 1:03d}_{_safe(stage)}"
            (run_dir / dirname).mkdir(parents=True, exist_ok=True)
            steps.append({"seq": len(steps) + 1, "stage": stage, "dir": dirname, "at": _utc_now(), **_jsonable(meta or {})})
            manifest["steps"] = steps
            manifest["updated_at"] = _utc_now()
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return DumpStage(run_dir / dirname)
    except Exception as exc:  # noqa: BLE001
        log.warning("execution dump stage %s failed: %s", stage, exc)
        return NULL_STAGE


def dump_stage(
    project_id: str,
    stage: str,
    *,
    input: dict[str, Any] | Callable[[], dict[str, Any]],
    output: dict[str, Any] | Callable[[], dict[str, Any]],
    new_run: bool = False,
) -> DumpStage:
    """Write a whole stage in one call; pass callables to skip building sections when dumps are off."""
    out = begin_stage(project_id, stage, new_run=new_run)
    if out:
        out.input(**(input() if callable(input) else input))
        out.output(**(output() if callable(output) else output))
    return out


def snapshot(bundle: dict[str, Any]) -> dict[str, Any]:
    """Deep copy for before/after diffs (steps may mutate in place); empty when dumps are off."""
    return copy.deepcopy(bundle) if dumps_enabled() else {}


def bundle_changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Output sections for a bundle step: which top-level sections changed and their new values."""
    before = before or {}
    after = after or {}
    changed = sorted(
        key for key in set(before) | set(after)
        if json.dumps(_jsonable(before.get(key)), sort_keys=True, default=str)
        != json.dumps(_jsonable(after.get(key)), sort_keys=True, default=str)
    )
    return {"changed_keys": changed, "changed_sections": {key: after.get(key) for key in changed}}


def dump_bundle_step(
    project_id: str,
    stage: str,
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    request: dict[str, Any] | None = None,
    with_prompt_texts: bool = False,
) -> DumpStage:
    """Stage that transforms the project bundle: input = bundle before, output = what changed."""
    out = begin_stage(project_id, stage)
    if out:
        sections: dict[str, Any] = {"request": request} if request is not None else {}
        out.input(**sections, bundle=before)
        extra = {"prompt_texts": write_prompt_texts(out, after)} if with_prompt_texts else {}
        out.output(**bundle_changes(before, after), **extra)
    return out


def write_prompt_texts(stage: DumpStage, bundle: dict[str, Any]) -> dict[str, str | None]:
    """Readable per-beat prompt text under ``files/prompts/``; returns beat id → file path."""
    shots = list(((bundle or {}).get("shot_plan") or {}).get("shots") or [])
    by_shot = (((bundle or {}).get("prompts") or {}).get("by_shot")) or {}
    paths: dict[str, str | None] = {}
    for index, shot in enumerate(shots, start=1):
        shot_id = str(shot.get("id") or "")
        name = f"{int(shot.get('beat_order') or index):03d}_{shot_id}.txt"
        paths[shot_id] = stage.file(f"prompts/{name}", str((by_shot.get(shot_id) or {}).get("prompt") or ""))
    return paths


def playbooks(names: list[str] | tuple[str, ...] | None = None) -> dict[str, Any]:
    """Playbooks as the app resolves them (shared base, then the project's story pack layers)."""
    from storyboard.prepro_store import PLAYBOOKS_DIR, list_style_templates, load_playbook

    wanted = names or [path.name for path in sorted(PLAYBOOKS_DIR.glob("*.json"))]
    resolved: dict[str, Any] = {name: load_playbook(name) for name in wanted}
    resolved["style_templates"] = list_style_templates()
    return resolved


def playbook_layers(names: list[str] | tuple[str, ...]) -> dict[str, list[str]]:
    """Which layers (base, generated, manual) each playbook was built from."""
    from storyboard.prepro_store import playbook_sources

    return {name: playbook_sources(name) for name in names}
