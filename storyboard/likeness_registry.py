"""Seed exact known likeness mappings into newly uploaded screenplay projects."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from storyboard.prepro_store import assets_dir, load_playbook_shared, read_bundle


def _library_projects() -> list[str]:
    """Trusted pitch-deck projects to copy likenesses from (story pack ``likeness_library_projects``)."""
    rows = load_playbook_shared("story_rules.json").get("likeness_library_projects") or []
    return [str(pid).strip() for pid in rows if str(pid).strip()]


def _key(value: Any) -> str:
    return " ".join(str(value or "").upper().split())


def seed_known_likenesses(project_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Copy only exact character-name matches from trusted pitch-deck mappings."""
    library: dict[str, tuple[dict[str, Any], Path]] = {}
    for source_id in _library_projects():
        source_bundle = read_bundle(source_id)
        source_assets = assets_dir(source_id)
        for character in (source_bundle.get("bible") or {}).get("characters") or []:
            if character.get("likeness_paths"):
                library.setdefault(_key(character.get("name")), (character, source_assets))

    bible = dict(bundle.get("bible") or {})
    characters = list(bible.get("characters") or [])
    destination_assets = assets_dir(project_id)
    for character in characters:
        known = library.get(_key(character.get("name")))
        if not known:
            continue
        source_character, source_assets = known
        copied: list[str] = []
        for index, relative in enumerate(source_character.get("likeness_paths") or [], start=1):
            source = source_assets / str(relative)
            if not source.is_file():
                continue
            suffix = source.suffix.lower() or ".png"
            relative_out = f"likeness/{character['id']}/pitch_{index:02d}{suffix}"
            destination = destination_assets / relative_out
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(relative_out)
        if copied:
            character["likeness_paths"] = copied
            character["likeness_actor"] = source_character.get("likeness_actor")
            character["actor_name"] = source_character.get("actor_name")
    bible["characters"] = characters
    bundle["bible"] = bible
    return bundle
