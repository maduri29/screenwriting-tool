"""Per-beat image feedback: persist reviewer verdicts and export one repair brief for an image editor."""
from __future__ import annotations

import json
import os
import filecmp
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from storyboard.prepro_store import assets_dir, read_bundle

SCHEMA = "storyboard-image-feedback-v1"
BRIEF_SCHEMA = "storyboard-image-repair-brief-v1"
STATUSES = ("unreviewed", "ok", "fix")
MAX_NOTE = 4000
THUMB_WIDTHS = (320, 640, 960)
SHOT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

CATEGORIES: list[dict[str, str]] = [
    {"id": "likeness", "label": "Likeness", "hint": "Face or identity doesn't match the character's reference."},
    {"id": "wardrobe", "label": "Wardrobe", "hint": "Costume, hair or makeup is wrong, or changes within the scene."},
    {"id": "continuity", "label": "Continuity", "hint": "Doesn't match the neighbouring beats: positions, props, screen direction, time of day."},
    {"id": "action", "label": "Wrong action", "hint": "Doesn't show what the screenplay line describes."},
    {"id": "cast", "label": "Wrong people", "hint": "A character is missing or extra, or the wrong person is shown."},
    {"id": "expression", "label": "Expression", "hint": "Emotion or performance doesn't fit the moment."},
    {"id": "anatomy", "label": "Anatomy", "hint": "Extra or missing limbs or fingers, distorted bodies, impossible poses."},
    {"id": "location", "label": "Location", "hint": "Set doesn't match the scene heading or earlier beats in the scene."},
    {"id": "framing", "label": "Framing", "hint": "Shot size, angle or composition doesn't work for the beat."},
    {"id": "lighting", "label": "Lighting / look", "hint": "Lighting, colour or time of day is off."},
    {"id": "props", "label": "Props", "hint": "A prop is missing or wrong, or behaves unrealistically."},
    {"id": "artifacts", "label": "Text / artefacts", "hint": "Unwanted captions, text, watermarks or visual glitches."},
    {"id": "other", "label": "Other", "hint": "Anything else; the note explains it."},
]
CATEGORY_IDS = {c["id"] for c in CATEGORIES}

BRIEF_INSTRUCTIONS = (
    "Repair only the beats listed in `beats`. For each beat, edit the existing image at `image_path` so it fixes "
    "every point in `feedback` (the categories and the reviewer's note) while staying true to the `screenplay` text "
    "and `original_prompt`. Keep everything the feedback does not mention unchanged: composition, character "
    "identities, wardrobe, location, lighting, and continuity with the `neighbours` images. Save the repaired image "
    "back to `image_path` (same file name, 16:9 PNG, no captions or overlaid text), then list the beat ids you repaired."
)

_LOCKS: dict[str, threading.Lock] = {}
_BRIEF_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock(project_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(project_id, threading.Lock())


def _brief_lock(project_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _BRIEF_LOCKS.setdefault(project_id, threading.Lock())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def review_dir(project_id: str) -> Path:
    d = assets_dir(project_id) / "review"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_feedback(project_id: str) -> dict[str, dict[str, Any]]:
    path = review_dir(project_id) / "feedback.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    beats = data.get("beats") if isinstance(data, dict) else None
    return beats if isinstance(beats, dict) else {}


def _store(project_id: str, beats: dict[str, dict[str, Any]]) -> None:
    _write_json(review_dir(project_id) / "feedback.json", {"schema": SCHEMA, "updated_at": _now(), "beats": beats})


def _shots(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    shots = (bundle.get("shot_plan") or {}).get("shots") or []
    return sorted(shots, key=lambda s: int(s.get("beat_order") or 0))


def _clean_entry(status: str, categories: list[str], note: str) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    unknown = [c for c in categories if c not in CATEGORY_IDS]
    if unknown:
        raise ValueError(f"Unknown feedback categories: {', '.join(unknown)}")
    note = (note or "").strip()
    if len(note) > MAX_NOTE:
        raise ValueError(f"Note is longer than {MAX_NOTE} characters")
    ordered = [c["id"] for c in CATEGORIES if c["id"] in set(categories)]
    return {"status": status, "categories": ordered, "note": note, "updated_at": _now()}


def save_feedback(project_id: str, shot_id: str, status: str, categories: list[str], note: str) -> dict[str, Any]:
    """Save one beat's verdict. Returns the stored entry ({} when cleared back to unreviewed)."""
    if not SHOT_ID.fullmatch(shot_id or ""):
        raise ValueError("Invalid shot id")
    entry = _clean_entry(status, categories, note)
    known = {s["id"] for s in _shots(read_bundle(project_id))}
    if shot_id not in known:
        raise LookupError(f"Unknown beat: {shot_id}")
    with _lock(project_id):
        beats = read_feedback(project_id)
        if entry["status"] == "unreviewed" and not entry["categories"] and not entry["note"]:
            beats.pop(shot_id, None)
            entry = {}
        else:
            beats[shot_id] = entry
        _store(project_id, beats)
    return entry


def mark_unreviewed_ok(project_id: str, shot_ids: list[str]) -> int:
    """Mark the given beats "ok" when nobody has reviewed them yet. Returns how many changed."""
    known = {s["id"] for s in _shots(read_bundle(project_id))}
    changed = 0
    with _lock(project_id):
        beats = read_feedback(project_id)
        for sid in shot_ids:
            if sid in known and (beats.get(sid) or {}).get("status", "unreviewed") == "unreviewed":
                prev = beats.get(sid) or {}
                beats[sid] = {**_clean_entry("ok", prev.get("categories") or [], prev.get("note") or "")}
                changed += 1
        if changed:
            _store(project_id, beats)
    return changed


def summary(shots: list[dict[str, Any]], feedback: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts = {"total": len(shots), "ok": 0, "fix": 0, "unreviewed": 0}
    for shot in shots:
        counts[(feedback.get(shot["id"]) or {}).get("status", "unreviewed")] += 1
    counts["reviewed"] = counts["ok"] + counts["fix"]
    return counts


def still_path(project_id: str, shot_id: str) -> Path:
    return assets_dir(project_id) / "shots" / shot_id / "selected.png"


def image_source_dir(project_id: str) -> Path | None:
    """Folder the stills were synced from (the editor works on those originals), if recorded."""
    for name in ("STORYBOARD_REPAIR_SYNC.json", "STORYBOARD_SYNC.json"):
        path = assets_dir(project_id) / name
        try:
            source = json.loads(path.read_text(encoding="utf-8")).get("source")
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if source and Path(source).is_dir():
            return Path(source)
    return None


def pull_repaired_stills(project_id: str) -> list[str]:
    """Adopt images edited in the source folder since they were synced; the replaced stills go to the stash."""
    source = image_source_dir(project_id)
    if not source:
        return []
    root = assets_dir(project_id)
    pulled = []
    with _lock(project_id):
        for still in sorted((root / "shots").glob("*/selected.png")):
            sid = still.parent.name
            new = source / f"{sid}.png"
            if not SHOT_ID.fullmatch(sid) or not new.is_file() or os.path.samefile(new, still):
                continue
            if new.stat().st_mtime <= still.stat().st_mtime or filecmp.cmp(new, still, shallow=False):
                continue
            stash = root / "_pre_repair_stash"
            stash.mkdir(exist_ok=True)
            target = stash / f"{sid}.png"
            if target.exists():
                target = stash / f"{sid}.{datetime.now().strftime('%Y%m%dT%H%M%S')}.png"
            os.replace(still, target)
            try:
                os.link(new, still)
            except OSError:
                shutil.copy2(new, still)
            for thumb in (review_dir(project_id) / "thumbs").glob(f"{sid}_*.jpg"):
                thumb.unlink(missing_ok=True)
            pulled.append(sid)
    return pulled


def _image_version(project_id: str, shot_id: str) -> int:
    try:
        return int(still_path(project_id, shot_id).stat().st_mtime)
    except OSError:
        return 0


def _image_newer_than_feedback(project_id: str, shot_id: str, entry: dict[str, Any]) -> bool:
    try:
        reviewed = datetime.fromisoformat(entry["updated_at"]).timestamp()
        return still_path(project_id, shot_id).stat().st_mtime > reviewed
    except (KeyError, TypeError, ValueError, OSError):
        return False


def thumbnail(project_id: str, shot_id: str, width: int) -> Path:
    """JPEG thumbnail of a beat's still, cached until the still changes."""
    from PIL import Image

    if not SHOT_ID.fullmatch(shot_id or ""):
        raise ValueError("Invalid shot id")
    if width not in THUMB_WIDTHS:
        raise ValueError(f"width must be one of {THUMB_WIDTHS}")
    still = still_path(project_id, shot_id)
    if not still.is_file():
        raise LookupError(f"No still for {shot_id}")
    thumbs = review_dir(project_id) / "thumbs"
    thumbs.mkdir(exist_ok=True)
    out = thumbs / f"{shot_id}_{width}.jpg"
    if not out.is_file() or out.stat().st_mtime < still.stat().st_mtime:
        with Image.open(still) as im:
            im = im.convert("RGB")
            im.thumbnail((width, width))
            tmp = out.with_name(f".{out.name}.tmp")
            im.save(tmp, format="JPEG", quality=85)
            os.replace(tmp, out)
    return out


def review_payload(project_id: str, title: str) -> dict[str, Any]:
    bundle = read_bundle(project_id)
    shots = _shots(bundle)
    names = {c.get("id"): c.get("name") or c.get("id") for c in (bundle.get("bible") or {}).get("characters") or []}
    scenes = []
    for number, seq in enumerate((bundle.get("sequences") or {}).get("sequences") or [], start=1):
        scenes.append({"id": seq.get("id"), "number": number, "heading": seq.get("scene_heading") or seq.get("id")})
    feedback = read_feedback(project_id)
    latest = latest_brief_path(project_id)
    return {
        "ok": True,
        "project_id": project_id,
        "title": title,
        "scenes": scenes,
        "beats": [
            {
                "id": s["id"],
                "beat_order": s.get("beat_order"),
                "sequence_id": s.get("sequence_id"),
                "beat_kind": s.get("beat_kind") or ("dialogue" if s.get("dialogue") else "action"),
                "speaker": s.get("speaker") or "",
                "dialogue": s.get("dialogue") or "",
                "action": s.get("action") or "",
                "characters": [names.get(c, c) for c in s.get("character_ids") or []],
                "has_still": still_path(project_id, s["id"]).is_file(),
                "image_version": _image_version(project_id, s["id"]),
                "repaired_since_feedback": s["id"] in feedback and _image_newer_than_feedback(project_id, s["id"], feedback[s["id"]]),
            }
            for s in shots
        ],
        "feedback": feedback,
        "categories": CATEGORIES,
        "summary": summary(shots, feedback),
        "brief_path": str(latest),
    }


def _screenplay(shot: dict[str, Any]) -> dict[str, str]:
    text = {"speaker": shot.get("speaker") or "", "dialogue": shot.get("dialogue") or "", "action": shot.get("action") or ""}
    return {k: v for k, v in text.items() if v}


LATEST_BRIEF = "codex_repair_brief.json"


def latest_brief_path(project_id: str) -> Path:
    return review_dir(project_id) / LATEST_BRIEF


def refresh_brief(project_id: str, title: str) -> Path:
    """Rewrite the latest repair brief so it always mirrors the saved feedback."""
    with _brief_lock(project_id):
        path = latest_brief_path(project_id)
        _write_json(path, compose_brief(project_id, title))
    return path


def build_brief(project_id: str, title: str) -> tuple[dict[str, Any], Path]:
    """Write the latest brief plus a timestamped snapshot of it."""
    with _brief_lock(project_id):
        brief = compose_brief(project_id, title)
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        path = review_dir(project_id) / f"codex_repair_brief_{stamp}.json"
        _write_json(path, brief)
        _write_json(latest_brief_path(project_id), brief)
    return brief, path


def compose_brief(project_id: str, title: str) -> dict[str, Any]:
    """Collect every beat marked "fix" into one repair brief, skipping beats repaired since that feedback."""
    bundle = read_bundle(project_id)
    shots = _shots(bundle)
    feedback = read_feedback(project_id)
    prompts = (bundle.get("prompts") or {}).get("by_shot") or {}
    names = {c.get("id"): c.get("name") or c.get("id") for c in (bundle.get("bible") or {}).get("characters") or []}
    scenes = {
        seq.get("id"): {"number": n, "sequence_id": seq.get("id"), "heading": seq.get("scene_heading") or ""}
        for n, seq in enumerate((bundle.get("sequences") or {}).get("sequences") or [], start=1)
    }
    source = image_source_dir(project_id)
    by_cat = {c["id"]: c for c in CATEGORIES}

    def image_for(shot_id: str) -> str:
        if source and (source / f"{shot_id}.png").is_file():
            return str(source / f"{shot_id}.png")
        return str(still_path(project_id, shot_id).resolve())

    def neighbour(shot: dict[str, Any] | None) -> dict[str, Any] | None:
        if not shot:
            return None
        return {"id": shot["id"], "image_path": image_for(shot["id"]), "screenplay": _screenplay(shot)}

    beats = []
    for i, shot in enumerate(shots):
        entry = feedback.get(shot["id"]) or {}
        if entry.get("status") != "fix" or _image_newer_than_feedback(project_id, shot["id"], entry):
            continue
        seq = shot.get("sequence_id")
        prev = shots[i - 1] if i > 0 and shots[i - 1].get("sequence_id") == seq else None
        nxt = shots[i + 1] if i + 1 < len(shots) and shots[i + 1].get("sequence_id") == seq else None
        beats.append({
            "id": shot["id"],
            "beat_order": shot.get("beat_order"),
            "scene": scenes.get(seq) or {"sequence_id": seq},
            "beat_kind": shot.get("beat_kind") or ("dialogue" if shot.get("dialogue") else "action"),
            "screenplay": _screenplay(shot),
            "characters": [names.get(c, c) for c in shot.get("character_ids") or []],
            "image_path": image_for(shot["id"]),
            "project_image_path": str(still_path(project_id, shot["id"]).resolve()),
            "feedback": {
                "categories": [{"id": c, "label": by_cat[c]["label"], "meaning": by_cat[c]["hint"]} for c in entry.get("categories") or [] if c in by_cat],
                "note": entry.get("note") or "",
                "reviewed_at": entry.get("updated_at"),
            },
            "original_prompt": (prompts.get(shot["id"]) or {}).get("prompt") or None,
            "neighbours": {"previous": neighbour(prev), "next": neighbour(nxt)},
        })

    return {
        "schema": BRIEF_SCHEMA,
        "project_id": project_id,
        "project_title": title,
        "exported_at": _now(),
        "instructions": BRIEF_INSTRUCTIONS,
        "image_source_dir": str(source) if source else None,
        "review_summary": summary(shots, feedback),
        "beats": beats,
    }
