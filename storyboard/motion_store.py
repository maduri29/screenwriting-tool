"""``prepro/motion.json``: motion settings and per-beat clip records.

Kept out of the main bundle so the background worker's writes never race the UI's
whole-bundle saves. Every mutation goes through one per-project lock.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Callable

from storyboard.generation_policy import atomic_json, utc_now
from storyboard.prepro_store import prepro_dir
from storyboard.video_prompt_compiler import DEFAULT_MODE_CHOICES, DEFAULT_SETTINGS, LANGUAGE_NAMES

_LOCKS: dict[str, threading.RLock] = {}
_GUARD = threading.Lock()
RESOLUTIONS = ("480p", "720p")
SETTING_CHOICES = {"resolution": RESOLUTIONS, "default_audio_mode": ("auto", *DEFAULT_MODE_CHOICES)}


def _lock(project_id: str) -> threading.RLock:
    with _GUARD:
        return _LOCKS.setdefault(project_id, threading.RLock())


def project_lock(project_id: str) -> threading.RLock:
    """Hold while reading-then-writing a beat outside update_motion (e.g. a re-mix)."""
    return _lock(project_id)


def _path(project_id: str):
    return prepro_dir(project_id) / "motion.json"


def read_motion(project_id: str) -> dict[str, Any]:
    with _lock(project_id):
        path = _path(project_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        data.setdefault("settings", {})
        data["settings"] = {**DEFAULT_SETTINGS, **data["settings"]}
        data.setdefault("by_shot", {})
        return data


def update_motion(project_id: str, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    with _lock(project_id):
        data = read_motion(project_id)
        mutate(data)
        atomic_json(_path(project_id), data)
        return data


def settings(project_id: str) -> dict[str, Any]:
    return dict(read_motion(project_id)["settings"])


def update_settings(project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in changes.items():
        if value is None or key not in DEFAULT_SETTINGS:
            continue
        if key in SETTING_CHOICES and value not in SETTING_CHOICES[key]:
            raise ValueError(f"{key} must be one of {', '.join(SETTING_CHOICES[key])}")
        if key == "dialogue_language":
            value = str(value).strip().lower()
            if value not in LANGUAGE_NAMES:
                raise ValueError("Pick a dialogue language from the list.")
        if key == "subtitles":
            value = bool(value)
        clean[key] = value

    def apply(data: dict[str, Any]) -> None:
        data["settings"] = {**data["settings"], **clean}

    return update_motion(project_id, apply)["settings"]


def shot_record(project_id: str, shot_id: str) -> dict[str, Any]:
    return dict(read_motion(project_id)["by_shot"].get(shot_id) or {})


def update_shot(project_id: str, shot_id: str, **fields: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def apply(data: dict[str, Any]) -> None:
        row = dict(data["by_shot"].get(shot_id) or {})
        row.update(fields)
        row["updated_at"] = utc_now()
        data["by_shot"][shot_id] = row
        out.update(row)

    update_motion(project_id, apply)
    return out
