#!/usr/bin/env python3
"""Sync a Codex beat manifest and accepted images into the pre-production UI."""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from storyboard.prepro_store import assets_dir, read_bundle, write_bundle  # noqa: E402

ACCEPTED = {"complete", "completed", "accepted"}


def parse_shot(prompt: str) -> tuple[str, str, str, str, int]:
    match = re.search(
        r"^Shot:\s*([^/]+)\s*/\s*([^/]+)\s*/\s*([^/]+)\s*/\s*([^/]+)\s*/\s*(\d+)mm",
        prompt,
        re.MULTILINE,
    )
    if not match:
        return "MS", "eye-level", "static", "single", 50
    return tuple(value.strip() for value in match.groups()[:4]) + (int(match.group(5)),)  # type: ignore[return-value]


def checklist(beat: dict) -> list[dict]:
    from storyboard.generation_policy import TEXT_FREE_CATEGORY, framing_criterion, load_operational_policy, text_free_criterion

    criteria = dict(load_operational_policy().get("checklist") or {})
    rows = [
        ("physics", str(criteria.get("physics") or "Natural anatomy and real-world physics")),
        ("continuity", str(criteria.get("continuity") or "Continuity matches adjacent accepted beats")),
        ("likeness", str(criteria.get("likeness") or "Characters match identity references")),
        ("framing", framing_criterion()),
    ]
    prompt = str(beat.get("prompt") or "")
    if beat.get("dialogue") and ("Text (verbatim)" in prompt or "lower-third" in prompt.lower()):
        rows.append(("dialogue_text", f"Drawn lower-third dialogue: {beat.get('speaker') or ''}: {beat.get('dialogue') or ''}"))
    elif beat.get("dialogue"):
        rows.append((TEXT_FREE_CATEGORY, text_free_criterion(beat.get("speaker") or "")))
    return [
        {
            "id": f"v_{category}",
            "category": category,
            "required": True,
            "criterion": text,
            "pass": True,
            "notes": "Accepted by source manifest",
        }
        for category, text in rows
    ]


def sync_codex_board(
    project_id: str,
    source: Path,
    *,
    manifest_name: str = "BEAT_MANIFEST.json",
    mode: str = "hardlink",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Import Codex accepted stills into the live project. Returns sync summary."""
    source = source.expanduser().resolve()
    manifest_path = source / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    beats = list(data.get("beats") or [])
    bundle = read_bundle(project_id)
    old_shots = {
        shot.get("id"): shot
        for shot in (bundle.get("shot_plan") or {}).get("shots") or []
    }
    old_verify = (bundle.get("verify") or {}).get("by_shot") or {}
    shots: list[dict] = []
    prompts: dict[str, dict] = {}
    verify: dict[str, dict] = {}
    linked = missing = 0
    root = assets_dir(project_id)

    for index, beat in enumerate(beats, start=1):
        shot_id = str(beat.get("id") or f"beat_{index:04d}")
        prompt = str(beat.get("prompt") or "")
        size, angle, movement, coverage, lens = parse_shot(prompt)
        output = source / str(beat.get("output") or f"{shot_id}.png")
        accepted = str(beat.get("status") or "").lower() in ACCEPTED and output.is_file()
        previous = dict(old_shots.get(shot_id) or {})
        previous.pop("source_beat_index", None)
        shot = {
            **previous,
            "id": shot_id,
            "beat_order": int(beat.get("order") or index),
            "sequence_id": beat.get("sequence_id") or "",
            "location_id": beat.get("location_id") or "",
            "source_block_index": int(beat.get("order") or index) - 1,
            "beat_kind": beat.get("beat_kind") or ("dialogue" if beat.get("dialogue") else "action"),
            "shot_size": size,
            "angle": angle,
            "movement": movement,
            "coverage": coverage,
            "lens_mm": lens,
            "blocking": previous.get("blocking")
            or "Preserve geography, screen direction, eyelines, and motivated physical action.",
            "action": beat.get("action") or "",
            "speaker": beat.get("speaker") or "",
            "dialogue": beat.get("dialogue") or "",
            "character_ids": beat.get("character_ids") or [],
            "continuity_lock_ids": previous.get("continuity_lock_ids") or [],
            "duration_s": previous.get("duration_s") or (4.0 if beat.get("dialogue") else 3.5),
            "status": "accepted" if accepted else "pending",
        }
        shots.append(shot)
        checks = checklist(beat)
        prompts[shot_id] = {"prompt": prompt, "checklist": checks}
        verify[shot_id] = old_verify.get(shot_id) or {"checklist": checks, "attempts": []}

        if accepted:
            selected = root / "shots" / shot_id / "selected.png"
            if not dry_run:
                selected.parent.mkdir(parents=True, exist_ok=True)
                if selected.is_symlink() or selected.exists():
                    same = False
                    try:
                        same = os.path.samefile(output, selected)
                    except OSError:
                        same = False
                    if not same and selected.is_file():
                        same = filecmp.cmp(output, selected, shallow=False)
                    if not same:
                        raise FileExistsError(
                            f"Refusing to replace different existing UI asset: {selected}"
                        )
                elif mode == "copy":
                    shutil.copy2(output, selected)
                elif mode == "symlink":
                    selected.symlink_to(output)
                else:
                    os.link(output, selected)
            linked += 1
        else:
            missing += 1

    state = {
        "source": str(source),
        "manifest": str(manifest_path),
        "mode": mode,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "total": len(beats),
        "accepted": linked,
        "pending": missing,
    }
    if not dry_run:
        bundle["shot_plan"] = {"shots": shots}
        bundle["prompts"] = {"by_shot": prompts}
        bundle["verify"] = {"by_shot": verify}
        write_bundle(project_id, bundle)
        (root / "STORYBOARD_SYNC.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )
    return state


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_id")
    parser.add_argument("source", type=Path)
    parser.add_argument("--manifest", default="BEAT_MANIFEST.json")
    parser.add_argument(
        "--mode", choices=("hardlink", "symlink", "copy"), default="hardlink"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    options = args()
    state = sync_codex_board(
        options.project_id,
        options.source,
        manifest_name=options.manifest,
        mode=options.mode,
        dry_run=options.dry_run,
    )
    print(
        f"Storyboard sync: total={state['total']} accepted={state['accepted']} "
        f"pending={state['pending']} mode={state['mode']} dry_run={options.dry_run}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
