"""Import repair: suggest element-type fixes for a parsed screenplay without touching its words.

Two operations only: ``retype`` (change an element's type) and ``split_cue`` (a character cue
glued to its dialogue becomes cue + optional parenthetical + dialogue). The text is carried over
verbatim; the only normalisation is dropping a cue's trailing colon and a parenthetical's
outer brackets, which the editor adds back when it formats the line.
"""
from __future__ import annotations

import contextvars
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator

from writing.screenplay_import import (
    SCENE_RE,
    looks_like_action_prose,
    looks_like_character,
    looks_like_transition,
    split_inline_character_dialogue,
)

TYPES = ("scene", "action", "character", "parenthetical", "dialogue", "transition")
SPEECH = ("character", "parenthetical", "dialogue")
CHUNK = 300
MAX_SUGGESTIONS = 400
_PAREN_RE = re.compile(r"^\(([^()\n]{1,80})\)\s*(.*)$", re.S)
_SCENE_LIKE_RE = re.compile(r"^(TITLES?|MONTAGE|FLASHBACK|INTERCUT|SERIES OF SHOTS|BACK TO|LATER|DREAM)\b", re.I)

SYSTEM_PROMPT = """You check a screenplay that was imported from a PDF for element-type mistakes.
Each element has an id, the type the parser guessed (scene, action, character, parenthetical, dialogue,
transition) and its text. Typical parser mistakes: a scene heading typed as action; a character cue typed
as action; dialogue swallowed into action; action typed as dialogue after a cue; a transition typed as
action; a cue glued to its line ("MAYA: Not tonight." or "MAYA" + newline + line inside one element).

Return only real mistakes. For each, either:
- op "retype" with "to" set to the correct type and "name" empty, or
- op "split_cue" with "name" set to the cue exactly as it appears at the start of the text and "to" empty.
Never propose new wording; the text must stay exactly as written. Leave correct elements alone.
Scripts may mix languages or romanised dialogue; lowercase lines under a cue are usually dialogue.
Give a one-line reason per op and a short overall analysis."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def normalize_beats(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Legacy six-field beats or ``{elements}`` beats -> ``{elements: [{type, text}]}``."""
    out = []
    for beat in beats or []:
        if isinstance(beat, dict) and isinstance(beat.get("elements"), list):
            elements = [
                {"type": e.get("type") if e.get("type") in TYPES else "action", "text": str(e.get("text") or "")}
                for e in beat["elements"]
                if isinstance(e, dict)
            ]
        elif isinstance(beat, dict):
            elements = [{"type": k, "text": str(beat[k])} for k in TYPES if str(beat.get(k) or "").strip()]
        else:
            elements = []
        out.append({"elements": elements})
    return out


def _flat(beats: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for bi, beat in enumerate(beats):
        for ei, el in enumerate(beat["elements"]):
            if el["text"].strip():
                yield {"beat": bi, "element": ei, "type": el["type"], "text": el["text"]}


def _cue_name(text: str) -> str:
    return re.sub(r"\s*\(.*?\)\s*", " ", text.strip().rstrip(":")).strip().upper()


def split_cue(text: str, name: str) -> list[dict[str, str]] | None:
    """``NAME: line`` / ``NAME\\n(beat) line`` -> cue, optional parenthetical, dialogue; None if it does not fit."""
    s, name = text.strip(), (name or "").strip().rstrip(":").strip()
    if not name or not looks_like_character(name) or not s.upper().startswith(name.upper()):
        return None
    rest = s[len(name):]
    if not rest or rest[0] not in ": \t\n":
        return None
    rest = rest.lstrip(" :\t\n")
    parts = [{"type": "character", "text": s[: len(name)]}]
    m = _PAREN_RE.match(rest)
    if m and m.group(2).strip():
        parts.append({"type": "parenthetical", "text": m.group(1).strip()})
        rest = m.group(2).strip()
    if not rest:
        return None
    parts.append({"type": "dialogue", "text": rest})
    return parts


def _retype_text(text: str, to: str) -> str:
    s = text.strip()
    if to == "character":
        return s.rstrip(":").strip()
    if to == "parenthetical" and s.startswith("(") and s.endswith(")"):
        return s[1:-1].strip()
    return text


def _retype_ok(text: str, to: str) -> bool:
    s = text.strip()
    single = "\n" not in s
    if to == "scene":
        return single and len(s) <= 140
    if to == "character":
        return single and looks_like_character(s)
    if to == "transition":
        return single and len(s) <= 48
    if to == "parenthetical":
        return single and len(s) <= 120
    return to in TYPES


def _glued_cue(text: str, known: set[str]) -> str | None:
    s = text.strip()
    inline = split_inline_character_dialogue(s.split("\n", 1)[0])
    if inline and _cue_name(inline[0]) in known:
        return inline[0]
    head, _, tail = s.partition("\n")
    if tail.strip() and looks_like_character(head) and _cue_name(head) in known and not looks_like_action_prose(tail.strip()):
        return head.strip()
    return None


def heuristic_suggestions(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Offline rules over the parser's own detectors; conservative by design."""
    flat = list(_flat(beats))
    known = {_cue_name(e["text"]) for e in flat if e["type"] == "character" and looks_like_character(e["text"])}
    out = []
    for i, el in enumerate(flat):
        text, kind = el["text"].strip(), el["type"]
        prev = flat[i - 1]["type"] if i else ""
        nxt = flat[i + 1] if i + 1 < len(flat) else None
        single = "\n" not in text
        to, name, reason = "", "", ""
        if kind != "scene" and single and SCENE_RE.match(text):
            to, reason = "scene", "Starts with INT./EXT. — a scene heading."
        elif kind == "scene" and not SCENE_RE.match(text) and not _SCENE_LIKE_RE.match(text) and looks_like_action_prose(text):
            to, reason = "action", "Reads as narrative, not a scene heading."
        elif kind == "action" and single and looks_like_transition(text):
            to, reason = "transition", "Transition wording (… TO:, FADE OUT)."
        elif kind == "action" and (cue := _glued_cue(text, known)):
            name, reason = cue, f"Cue {cue.rstrip(':').strip()} is glued to its line."
        elif (
            kind == "action" and single and looks_like_character(text) and _cue_name(text) in known
            and nxt and nxt["type"] in ("action", "dialogue", "parenthetical")
        ):
            to, reason = "character", f"{_cue_name(text)} is a speaking character elsewhere in the script."
        elif kind in ("action", "dialogue") and single and prev in ("character", "dialogue") \
                and text.startswith("(") and text.endswith(")") and len(text) <= 80:
            to, reason = "parenthetical", "Bracketed direction inside a speech."
        elif kind == "action" and prev == "character" and not looks_like_action_prose(text):
            to, reason = "dialogue", "Follows a cue and does not read as action."
        elif kind == "character" and not looks_like_character(text) and looks_like_action_prose(text):
            to, reason = "action", "Too long / mixed case for a character cue."
        elif kind == "dialogue" and prev not in SPEECH and looks_like_action_prose(text):
            to, reason = "action", "Dialogue with no cue before it that reads as action."
        if to and to != kind and _retype_ok(text, to):
            out.append(_suggestion(el, "retype", to=to, reason=reason, source="heuristic"))
            flat[i] = {**el, "type": to}
        elif name and split_cue(text, name):
            out.append(_suggestion(el, "split_cue", name=name, reason=reason, source="heuristic"))
            flat[i] = {**el, "type": "dialogue"}
    return _dedupe(out)


def _suggestion(el: dict[str, Any], op: str, *, to: str = "", name: str = "", reason: str = "", source: str) -> dict[str, Any]:
    return {
        "id": f"{op}:{el['beat']}.{el['element']}",
        "op": op,
        "beat": el["beat"],
        "element": el["element"],
        "from": el["type"],
        "to": to,
        "name": name.strip(),
        "text": el["text"][:240],
        "text_sha": _sha(el["text"]),
        "reason": reason[:240],
        "source": source,
    }


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for row in rows:
        key = (row["beat"], row["element"])
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out[:MAX_SUGGESTIONS]


# --- LLM -------------------------------------------------------------------------------------

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "ops"],
    "properties": {
        "analysis": {"type": "string"},
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["element", "op", "to", "name", "reason"],
                "properties": {
                    "element": {"type": "string"},
                    "op": {"type": "string", "enum": ["retype", "split_cue"]},
                    "to": {"type": "string", "enum": [*TYPES, ""]},
                    "name": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


def _chunks(flat: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    return [flat[i: i + CHUNK] for i in range(0, len(flat), CHUNK)]


def import_review_request(chunk: list[dict[str, Any]], known: list[str]) -> dict[str, Any]:
    return {
        "system_prompt": SYSTEM_PROMPT,
        "payload": {
            "known_cues": known[:200],
            "elements": [
                {"id": f"{e['beat']}.{e['element']}", "type": e["type"], "text": e["text"][:400]} for e in chunk
            ],
        },
    }


def normalize_llm_ops(raw: dict[str, Any], flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {f"{e['beat']}.{e['element']}": e for e in flat}
    out = []
    for row in raw.get("ops") or []:
        el = by_id.get(str(row.get("element") or ""))
        if not el:
            continue
        reason = re.sub(r"\s+", " ", str(row.get("reason") or "")).strip()
        if row.get("op") == "retype":
            to = row.get("to")
            if to in TYPES and to != el["type"] and _retype_ok(el["text"], to):
                out.append(_suggestion(el, "retype", to=to, reason=reason, source="llm"))
        elif row.get("op") == "split_cue":
            name = str(row.get("name") or "")
            if split_cue(el["text"], name):
                out.append(_suggestion(el, "split_cue", name=name, reason=reason, source="llm"))
    return out


def _llm_status() -> tuple[bool, str]:
    from storyboard.story_analysis import story_llm_status

    if (os.environ.get("PREPRO_IMPORT_REVIEW_LLM") or "auto").strip().lower() in {"0", "false", "no", "off"}:
        return False, "disabled (PREPRO_IMPORT_REVIEW_LLM)"
    return story_llm_status()


def review_import(project_id: str, beats: list[dict[str, Any]]) -> dict[str, Any]:
    """Suggestions for the current editor beats: LLM ops first, heuristic fills the rest."""
    beats = normalize_beats(beats)
    flat = list(_flat(beats))
    heuristic = heuristic_suggestions(beats)
    llm_on, llm_reason = _llm_status()
    if not llm_on or not flat:
        return {"source": "heuristic", "llm": llm_reason, "analysis": "", "elements": len(flat), "suggestions": heuristic}

    from storyboard.cost_audit import audit_scope, finish_run, start_run
    from storyboard.story_analysis import _chat_json, _parsed

    known = sorted({_cue_name(e["text"]) for e in flat if e["type"] == "character"})
    run_id = start_run(project_id, {"label": "import review", "scope": "import_review"})["run_id"]
    status = "failed"
    try:
        with audit_scope(project_id=project_id, run_id=run_id, operation="import_review"):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(
                    lambda chunk: contextvars.copy_context().run(
                        _chat_json, project_id, "import_review", import_review_request(chunk, known), SCHEMA
                    ),
                    _chunks(flat),
                ))
        status = "completed"
    finally:
        finish_run(project_id, run_id, status)
    parsed = [p for p in (_parsed(r) for r in results) if p]
    if not parsed:
        error = next((r.get("error") for r in results if r.get("error")), "no usable response")
        return {"source": "heuristic", "llm": f"failed: {error}"[:300], "analysis": "", "elements": len(flat),
                "suggestions": heuristic, "audit_run_id": run_id}
    llm_ops = [op for p in parsed for op in normalize_llm_ops(p, flat)]
    analysis = " ".join(str(p.get("analysis") or "").strip() for p in parsed).strip()[:1200]
    return {"source": "llm", "llm": llm_reason, "analysis": analysis, "elements": len(flat),
            "suggestions": _dedupe(llm_ops + heuristic), "audit_run_id": run_id}


# --- apply -----------------------------------------------------------------------------------


def apply_import_ops(beats: list[dict[str, Any]], ops: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply accepted suggestions; an op is skipped unless its element still has the reviewed type and text."""
    beats = normalize_beats(beats)
    applied, skipped = 0, 0
    by_beat: dict[int, list[dict[str, Any]]] = {}
    for op in ops or []:
        if isinstance(op, dict) and isinstance(op.get("beat"), int) and isinstance(op.get("element"), int):
            by_beat.setdefault(op["beat"], []).append(op)
        else:
            skipped += 1
    for bi, rows in by_beat.items():
        if not 0 <= bi < len(beats):
            skipped += len(rows)
            continue
        elements = beats[bi]["elements"]
        done: set[int] = set()
        for op in sorted(rows, key=lambda r: r["element"], reverse=True):
            ei = op["element"]
            el = elements[ei] if 0 <= ei < len(elements) else None
            if el is None or ei in done or el["type"] != op.get("from") or _sha(el["text"]) != op.get("text_sha"):
                skipped += 1
                continue
            if op.get("op") == "retype" and op.get("to") in TYPES and _retype_ok(el["text"], op["to"]):
                elements[ei] = {"type": op["to"], "text": _retype_text(el["text"], op["to"])}
            elif op.get("op") == "split_cue" and (parts := split_cue(el["text"], str(op.get("name") or ""))):
                elements[ei: ei + 1] = parts
            else:
                skipped += 1
                continue
            done.add(ei)
            applied += 1
    return {"beats": beats, "applied": applied, "skipped": skipped}
