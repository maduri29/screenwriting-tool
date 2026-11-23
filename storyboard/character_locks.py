"""Reusable character-level visual locks shared by prompt and verification paths."""
from __future__ import annotations

from typing import Any


_VISIBLE_FACE_DEFAULT = (
    "show the canonical face clearly and recognizably at the planned shot size, with "
    "enough natural frontal or three-quarter facial geometry to verify identity"
)


def resolve_face_visibility_lock(
    character: dict[str, Any],
    shot: dict[str, Any],
    sequence: dict[str, Any] | None,
) -> tuple[str, str]:
    """Resolve an explicit face-visibility requirement at its narrowest scope.

    Beat and sequence maps let a human rejection or continuity decision override an
    otherwise valid rear/obscured staging choice without changing the character's
    project-wide baseline. A boolean ``True`` is shorthand for the standard
    recognizable-face requirement; a non-empty string can make that requirement more
    specific. False or missing values do not create a lock.
    """
    character_id = str(character.get("id") or "")
    character_name = str(character.get("name") or "")
    keys = [key for key in (character_id, character_name, character_name.upper()) if key]

    def value_from(scope: dict[str, Any]) -> str:
        mapping = scope.get("face_visibility_lock_by_character") or scope.get(
            "face_visibility_by_character"
        )
        if isinstance(mapping, dict):
            for key in keys:
                value = mapping.get(key)
                if value is True:
                    return _VISIBLE_FACE_DEFAULT
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    for scope_name, scope in (("beat", shot), ("scene", sequence or {})):
        value = value_from(scope)
        if value:
            return value, scope_name

    baseline = character.get("face_visibility_lock")
    if baseline is True:
        return _VISIBLE_FACE_DEFAULT, "character"
    if isinstance(baseline, str) and baseline.strip():
        return baseline.strip(), "character"
    return "", ""
