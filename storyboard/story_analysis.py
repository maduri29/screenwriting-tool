"""Pre-process a screenplay into its project's story pack.

The storyboard rules need story-specific knowledge: what each place is, who the
characters are, and how each scene is staged. This module derives that from the script
and writes it to ``drafts/<project>/story_pack/generated/``, layered over the shared
playbooks; hand edits in ``drafts/<project>/story_pack/`` still win.

Every step has a deterministic heuristic, so it works offline. With an OpenAI key (and
``SCRIPTBOX_OFFLINE`` off) LLM calls refine it; each reasons first in an ``analysis`` field.
LLM results are cached by request content and the whole pack by script content, so
recompute costs nothing until the script changes.

Stages (each written to execution dumps when enabled):
    story_facts     scenes, places, characters and compute's own beat list, from the draft
    story_bible     world, canonical locations and layouts, cast sheets and aliases, recurring props
    story_timeline  story days, real time of day for CONTINUOUS/LATER, scene types, weather
    scene_staging   per scene: layout and moves, per-beat cast/addressee, state changes,
                    extras, breakdown, summary; then the beat plan (shot, lens, performance,
                    must/must-not show) for every beat
    story_review    one pass over the whole plan that flags contradictions for review
    story_pack      the playbook files written for compute to use
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from storyboard.cost_audit import audit_scope, finish_run, start_run, usage_dict
from storyboard.execution_dump import begin_stage
from storyboard.offline_mode import offline_mode
from storyboard.prepro_compute import (
    AMBIGUOUS_TODS,
    _clean_character,
    _is_real_character_name,
    _kw_norm,
    attach_orphan_dialogue_cues,
    flatten_draft,
    parse_heading,
    script_scene_beats,
)
from storyboard.prepro_store import _write_json, generated_story_pack_dir, load_base_playbook

ANALYZER_ID = "story-analysis-v3"
PACK_FILES = (
    "location_identity.json",
    "story_rules.json",
    "blocking.json",
    "continuity_locks.json",
    "cinematic_aesthetic.json",
    "beat_rules.json",
    "scene_plan.json",
)
META_FILE = "analysis_meta.json"
REVIEW_FILE = "review.json"
TODS = ("DAY", "NIGHT", "MORNING", "AFTERNOON", "EVENING", "DAWN", "DUSK")
SCENE_TYPES = ("present", "flashback", "flash_forward", "dream", "fantasy", "montage", "intercut", "insert", "title_card")
TIERS = ("principal", "featured", "extra")
SEVERITIES = ("info", "warning", "error")
SIDES = ("left", "center", "right", "background")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
CAPS_RE = re.compile(r"\b[A-Z][A-Z'’.\-]*[A-Z](?:[ \t]+[A-Z][A-Z'’.\-]*[A-Z])*\b")
SUBJECT_PRONOUN_RE = re.compile(r"\b(he|himself|she|herself)\b", re.I)
_LLM_OFF = {"0", "false", "no", "off", "disabled"}


def _clean(value: Any, limit: int = 400) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(_clean(text, 100_000)) if s.strip()]


def _name_re(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", re.I)


def _tag(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")[:32]


def _unique(values: list[Any]) -> list[Any]:
    return list(dict.fromkeys(v for v in values if v))


# --- story_facts -----------------------------------------------------------------------


def _place_key(place_raw: str, strip_patterns: list[str]) -> str:
    cleaned = place_raw
    for pattern in strip_patterns:
        cleaned = re.sub(pattern, " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—").upper()
    return cleaned or place_raw.strip().upper()


def _caps_candidates(phrase: str, stop: set[str]) -> list[str]:
    """Split a run of capitalised words at stop words ("MAYA AND LEO" → MAYA, LEO)."""
    out: list[str] = []
    current: list[str] = []
    for raw in phrase.split():
        word = re.sub(r"['’]S$", "", raw.strip(".-'’"))
        if not word or word in stop or word.rstrip(".") in stop:
            if current:
                out.append(" ".join(current))
            current = []
            continue
        current.append(word)
    if current:
        out.append(" ".join(current))
    return [c for c in out if len(c.replace(" ", "")) >= 3]


def extract_story_facts(draft: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Scenes (heading, lines, cast), places, and characters, read straight from the draft.

    Scene ``index`` follows the same rule as compute (only headings that parse), so rules
    keyed by ``scene_indexes`` land on the right sequence.
    """
    stop = {str(w).upper() for w in config.get("caps_stopwords") or []}
    strip_patterns = list(load_base_playbook("location_identity.json").get("strip_patterns") or [])
    scenes: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    speaker = ""
    for el in attach_orphan_dialogue_cues(flatten_draft(draft)):
        kind = el.get("type")
        text = str(el.get("text") or "").strip()
        if kind == "scene":
            parsed = parse_heading(text)
            if not parsed:
                continue
            current = {
                "index": len(scenes) + 1,
                "heading": _clean(text, 200),
                "ie": parsed["ie"],
                "tod": parsed["tod"],
                "place_key": _place_key(parsed["place_raw"], strip_patterns),
                "place_raw": parsed["place_raw"].strip().upper(),
                "lines": [],
            }
            scenes.append(current)
            speaker = ""
            continue
        if current is None or not text:
            continue
        if kind == "character":
            speaker = _clean_character(text) if _is_real_character_name(text) else ""
        elif kind in ("dialogue", "parenthetical"):
            current["lines"].append({"type": kind, "speaker": speaker, "text": _clean(text, 4000)})
        elif kind == "action":
            current["lines"].append({"type": "action", "text": _clean(text, 8000)})
            speaker = ""

    action_text = " ".join(
        line["text"] for scene in scenes for line in scene["lines"] if line["type"] == "action"
    )
    characters: dict[str, dict[str, Any]] = {}

    def add(name: str, scene_index: int, source: str) -> None:
        row = characters.setdefault(
            name, {"name": name, "source": source, "dialogue_lines": 0, "scene_indexes": []}
        )
        if scene_index not in row["scene_indexes"]:
            row["scene_indexes"].append(scene_index)

    for scene in scenes:
        for line in scene["lines"]:
            if line["type"] == "dialogue" and line.get("speaker"):
                add(line["speaker"], scene["index"], "cue")
                characters[line["speaker"]]["dialogue_lines"] += 1
    # Screenplays introduce people in capitals; keep capitalised names that recur (any case),
    # which drops one-off sound effects and emphasis.
    for scene in scenes:
        for line in scene["lines"]:
            if line["type"] != "action":
                continue
            for match in CAPS_RE.finditer(line["text"]):
                for name in _caps_candidates(match.group(0), stop):
                    if name in characters or len(_name_re(name).findall(action_text)) >= 2:
                        add(name, scene["index"], "action")

    names = sorted(characters, key=len, reverse=True)
    patterns = {name: _name_re(name) for name in names}
    for scene in scenes:
        cast: list[str] = []
        for line in scene["lines"]:
            if line["type"] == "dialogue" and line.get("speaker"):
                cast.append(line["speaker"])
            elif line["type"] == "action":
                # Longest names first; a shorter name inside a longer match is the same person.
                hits: list[tuple[int, int, str]] = []
                for name in names:
                    m = patterns[name].search(line["text"])
                    if m and not any(s <= m.start() and m.end() <= e for s, e, _ in hits):
                        hits.append((m.start(), m.end(), name))
                cast.extend(name for _, _, name in sorted(hits))
        scene["cast"] = _unique(cast)
        for name in scene["cast"]:
            add(name, scene["index"], characters.get(name, {}).get("source") or "action")

    for row in characters.values():
        rx = patterns.get(row["name"]) or _name_re(row["name"])
        row["samples"] = [s for s in _sentences(action_text) if rx.search(s)][:3]
        row["scene_indexes"].sort()

    places: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        place = places.setdefault(
            scene["place_key"],
            {"key": scene["place_key"], "variants": [], "ie": [], "tods": [], "scene_indexes": [], "sample": ""},
        )
        place["variants"] = _unique([*place["variants"], scene["place_raw"]])
        place["ie"] = _unique([*place["ie"], scene["ie"]])
        place["tods"] = _unique([*place["tods"], scene["tod"]])
        place["scene_indexes"].append(scene["index"])
        if not place["sample"]:
            for line in scene["lines"]:
                if line["type"] != "action":
                    continue
                for sentence in _sentences(line["text"]):
                    if len(sentence) <= 220 and not any(patterns[n].search(sentence) for n in names):
                        place["sample"] = sentence
                        break
                if place["sample"]:
                    break

    beats_by_index = {s["scene_index"]: s["beats"] for s in script_scene_beats(draft)}
    for scene in scenes:
        scene["beats"] = beats_by_index.get(scene["index"], [])
    return {"scenes": scenes, "characters": list(characters.values()), "places": list(places.values())}


# --- story_bible -----------------------------------------------------------------------


def _vocab_match(key: str, base_identity: dict[str, Any]) -> tuple[list[str], str, bool]:
    """Space tags and description borrowed from the shared place vocabulary."""
    tags: list[str] = []
    desc = ""
    exact = False
    for group in base_identity.get("alias_groups") or []:
        aliases = [str(a).upper() for a in [group.get("canonical"), *(group.get("aliases") or [])] if a]
        hit = [a for a in aliases if re.search(rf"(?<![A-Z]){re.escape(a)}(?![A-Z])", key)]
        if not hit:
            continue
        tags.extend(t for t in group.get("space_tags") or [] if t not in ("interior", "exterior"))
        if key in aliases:
            exact = True
            desc = str(group.get("visual_desc") or "")
        elif not desc:
            desc = str(group.get("visual_desc") or "")
    return _unique(tags), desc, exact


def _ie_tags(ie_values: list[str]) -> list[str]:
    tags = []
    for ie in ie_values:
        ie = str(ie).upper()
        if ie.startswith("INT") or ie == "I/E":
            tags.append("interior")
        if ie.startswith("EXT") or ie == "I/E":
            tags.append("exterior")
    return _unique(tags)


def _pronoun_gender(word: str) -> str:
    return "male" if word.lower() in ("he", "himself") else "female"


def guess_genders(facts: dict[str, Any], config: dict[str, Any]) -> dict[str, str]:
    """Gender from role words in the name, else subject pronouns in action lines.

    A pronoun opening a sentence refers to the first person named in the previous
    sentence; a pronoun inside a sentence counts only when that sentence names one person.
    """
    roles = config.get("role_gender_words") or {}
    female_roles = {str(w).upper() for w in roles.get("female") or []}
    male_roles = {str(w).upper() for w in roles.get("male") or []}
    names = sorted((c["name"] for c in facts["characters"]), key=len, reverse=True)
    patterns = {name: _name_re(name) for name in names}
    votes: dict[str, Counter[str]] = {name: Counter() for name in names}
    for scene in facts["scenes"]:
        sentences = [s for line in scene["lines"] if line["type"] == "action" for s in _sentences(line["text"])]
        for i, sentence in enumerate(sentences):
            hits: list[tuple[int, int, str]] = []
            for name in names:
                m = patterns[name].search(sentence)
                if m and not any(s <= m.start() and m.end() <= e for s, e, _ in hits):
                    hits.append((m.start(), m.end(), name))
            if not hits:
                continue
            hits.sort()
            subject = hits[0][2]
            if len({h[2] for h in hits}) == 1:
                for pronoun in SUBJECT_PRONOUN_RE.finditer(sentence[hits[0][1]:]):
                    votes[subject][_pronoun_gender(pronoun.group(1))] += 1
            if i + 1 < len(sentences):
                opener = re.match(r"(he|she)\b", sentences[i + 1], re.I)
                if opener:
                    votes[subject][_pronoun_gender(opener.group(1))] += 1
    out = {}
    for name in names:
        words = set(re.split(r"[\s\-]+", name.upper()))
        v = votes[name]
        if words & female_roles:
            out[name] = "female"
        elif words & male_roles:
            out[name] = "male"
        elif v["female"] != v["male"]:
            out[name] = "female" if v["female"] > v["male"] else "male"
        else:
            out[name] = "unknown"
    return out


def heuristic_bible(facts: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    base_identity = load_base_playbook("location_identity.json")
    locations = []
    for place in facts["places"]:
        tags, vocab_desc, exact = _vocab_match(place["key"], base_identity)
        title = place["key"].title()
        if exact and vocab_desc:
            desc = vocab_desc
        elif place["sample"]:
            desc = place["sample"]
        elif vocab_desc:
            desc = f"{title} ({vocab_desc})"
        else:
            desc = title
        locations.append(
            {
                "key": place["key"],
                "canonical": place["key"],
                "variants": place["variants"],
                "space_tags": _unique([*tags, *_ie_tags(place["ie"])]),
                "visual_desc": desc,
                "layout": "",
            }
        )
    genders = guess_genders(facts, config)
    characters = [
        {
            "name": c["name"], "is_character": True, "gender": genders.get(c["name"], "unknown"),
            "relationships": "", "age_range": "", "look": "", "physical_notes": "",
            "tier": "principal" if c["dialogue_lines"] else "featured",
        }
        for c in facts["characters"]
    ]
    return {"world": {}, "locations": locations, "characters": characters, "aliases": {}, "props": [], "crowd_words": []}


def _scene_opening(scene: dict[str, Any], limit: int = 300) -> str:
    return _clean(" ".join(line["text"] for line in scene["lines"] if line["type"] == "action"), limit)


def _style_options() -> list[dict[str, Any]]:
    from storyboard.prepro_store import list_style_templates

    return [
        {"id": s.get("id"), "name": s.get("name") or s.get("movie_name"), "look": (s.get("prompt_clauses") or [])[:3]}
        for s in list_style_templates()
        if s.get("id")
    ]


def bible_request(facts: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    return {
        "system_prompt": str(config.get("bible_system_prompt") or ""),
        "payload": {
            "scenes": [
                {"index": s["index"], "heading": s["heading"], "cast": s["cast"], "opening": _scene_opening(s)}
                for s in facts["scenes"]
            ],
            "style_templates": _style_options(),
            "locations": [
                {k: place[k] for k in ("key", "variants", "ie", "tods", "sample")} for place in facts["places"]
            ],
            "characters": [
                {k: c[k] for k in ("name", "source", "dialogue_lines", "samples")} for c in facts["characters"]
            ],
        },
    }


BIBLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "world", "locations", "characters", "props", "crowd_words"],
    "properties": {
        "analysis": {"type": "string"},
        "world": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "era", "region", "culture", "genre", "tone", "dialogue_language",
                "production_design", "style_template_id", "style_reason",
            ],
            "properties": {
                k: {"type": "string"}
                for k in (
                    "era", "region", "culture", "genre", "tone", "dialogue_language",
                    "production_design", "style_template_id", "style_reason",
                )
            },
        },
        "props": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "description", "scene_indexes"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "scene_indexes": {"type": "array", "items": {"type": "integer"}},
                },
            },
        },
        "locations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["key", "canonical", "space_tags", "visual_desc", "layout"],
                "properties": {
                    "key": {"type": "string"},
                    "canonical": {"type": "string"},
                    "space_tags": {"type": "array", "items": {"type": "string"}},
                    "visual_desc": {"type": "string"},
                    "layout": {"type": "string"},
                },
            },
        },
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name", "is_character", "gender", "relationships", "age_range", "look",
                    "physical_notes", "tier", "aliases",
                ],
                "properties": {
                    "name": {"type": "string"},
                    "is_character": {"type": "boolean"},
                    "gender": {"type": "string", "enum": ["female", "male", "unknown"]},
                    "relationships": {"type": "string"},
                    "age_range": {"type": "string"},
                    "look": {"type": "string"},
                    "physical_notes": {"type": "string"},
                    "tier": {"type": "string", "enum": list(TIERS)},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "crowd_words": {"type": "array", "items": {"type": "string"}},
    },
}


def merge_bible(heuristic: dict[str, Any], llm: dict[str, Any] | None, facts: dict[str, Any]) -> dict[str, Any]:
    """LLM refinements over the heuristic bible, limited to known keys and names."""
    if not llm:
        return heuristic
    places = {p["key"]: p for p in facts["places"]}
    locations = {loc["key"]: dict(loc) for loc in heuristic["locations"]}
    for row in llm.get("locations") or []:
        loc = locations.get(str(row.get("key") or ""))
        if not loc:
            continue
        canonical = re.sub(r"[^A-Z0-9 '&/\-]", "", _clean(row.get("canonical"), 60).upper()).strip()
        tags = [_tag(t) for t in row.get("space_tags") or [] if _tag(t) and _tag(t) not in ("interior", "exterior")]
        loc["canonical"] = canonical or loc["canonical"]
        loc["space_tags"] = _unique([*tags[:8], *_ie_tags(places[loc["key"]]["ie"])]) if tags else loc["space_tags"]
        loc["visual_desc"] = _clean(row.get("visual_desc"), 300) or loc["visual_desc"]
        loc["layout"] = _clean(row.get("layout"), 400) or loc.get("layout", "")
    speakers = {c["name"] for c in facts["characters"] if c["dialogue_lines"]}
    llm_chars = {str(r.get("name") or ""): r for r in llm.get("characters") or []}
    characters = []
    for row in heuristic["characters"]:
        refined = llm_chars.get(row["name"])
        if refined and refined.get("is_character") is False and row["name"] not in speakers:
            continue
        gender = str((refined or {}).get("gender") or "unknown")
        refined = refined or {}
        characters.append(
            {
                **row,
                "gender": gender if gender != "unknown" else row["gender"],
                "relationships": _clean(refined.get("relationships"), 160) or row.get("relationships", ""),
                "age_range": _clean(refined.get("age_range"), 40),
                "look": _clean(refined.get("look"), 240),
                "physical_notes": _clean(refined.get("physical_notes"), 160),
                "tier": refined.get("tier") if refined.get("tier") in TIERS else row.get("tier", ""),
            }
        )
    aliases = _merge_aliases(llm, facts, {c["name"] for c in characters})
    crowd = _unique([_clean(w, 40).lower() for w in llm.get("crowd_words") or []])
    scene_count = len(facts["scenes"])
    props = []
    for row in llm.get("props") or []:
        name, desc = _clean(row.get("name"), 60), _clean(row.get("description"), 240)
        indexes = sorted({int(i) for i in row.get("scene_indexes") or [] if isinstance(i, int) and 1 <= i <= scene_count})
        if name and desc and indexes:
            props.append({"name": name, "description": desc, "scene_indexes": indexes})
    return {
        "world": _merge_world(llm.get("world") or {}),
        "locations": list(locations.values()),
        "characters": [c for c in characters if c["name"] not in aliases],
        "aliases": aliases,
        "props": props[:20],
        "crowd_words": crowd[:30],
        "analysis": _clean(llm.get("analysis"), 3000),
    }


def _merge_world(raw: dict[str, Any]) -> dict[str, str]:
    world = {
        k: _clean(raw.get(k), 120)
        for k in ("era", "region", "culture", "genre", "tone", "dialogue_language", "style_reason")
    }
    world["production_design"] = _clean(raw.get("production_design"), 400)
    style = str(raw.get("style_template_id") or "")
    world["style_template_id"] = style if style in {s["id"] for s in _style_options()} else ""
    return {k: v for k, v in world.items() if v}


def _merge_aliases(llm: dict[str, Any], facts: dict[str, Any], known: set[str]) -> dict[str, str]:
    """ALIAS -> NAME for supplied names only; two names that talk in one scene stay two people."""
    speakers_by_scene = [
        {line.get("speaker") for line in scene["lines"] if line["type"] == "dialogue"} for scene in facts["scenes"]
    ]
    aliases: dict[str, str] = {}
    for row in llm.get("characters") or []:
        canonical = str(row.get("name") or "")
        if canonical not in known:
            continue
        for alias in row.get("aliases") or []:
            alias = _clean_character(str(alias))
            if (
                alias in known and alias != canonical and alias not in aliases
                and not any(alias in s and canonical in s for s in speakers_by_scene)
            ):
                aliases[alias] = canonical
    return {a: c for a, c in aliases.items() if c not in aliases}


# --- story_timeline --------------------------------------------------------------------

_HEADING_TYPES = (
    (re.compile(r"\bFLASH[\s-]?BACK\b", re.I), "flashback"),
    (re.compile(r"\bFLASH[\s-]?FORWARD\b", re.I), "flash_forward"),
    (re.compile(r"\bDREAM\b", re.I), "dream"),
    (re.compile(r"\b(?:MONTAGE|SERIES OF SHOTS)\b", re.I), "montage"),
    (re.compile(r"\bINTERCUT\b", re.I), "intercut"),
    (re.compile(r"\bINSERT\b", re.I), "insert"),
)


def heuristic_timeline(facts: dict[str, Any]) -> dict[str, Any]:
    """Relative times inherit the previous scene's time; scene types come from heading words."""
    scenes, previous = [], ""
    for scene in facts["scenes"]:
        heading_tod = str(scene.get("tod") or "").upper()
        tod, note = heading_tod, ""
        if heading_tod in AMBIGUOUS_TODS:
            tod, note = (previous, "time taken from the previous scene") if previous else ("", "")
        scene_type = next((kind for rx, kind in _HEADING_TYPES if rx.search(scene["heading"])), "present")
        scenes.append({"scene_index": scene["index"], "tod": tod if tod in TODS else "", "scene_type": scene_type,
                       "weather": "", "time_note": note})
        previous = tod if tod in TODS else previous
    return {"story_days": [], "scenes": scenes}


def timeline_request(facts: dict[str, Any], bible: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    canonical = {loc["key"]: loc["canonical"] for loc in bible["locations"]}
    return {
        "system_prompt": str(config.get("timeline_system_prompt") or ""),
        "payload": {
            "world": bible.get("world") or {},
            "characters": [{"name": c["name"], "relationships": c.get("relationships") or ""} for c in bible["characters"]],
            "scenes": [
                {
                    "index": s["index"], "heading": s["heading"], "heading_tod": s["tod"],
                    "location": canonical.get(s["place_key"], s["place_key"]), "cast": s["cast"],
                    "opening": _scene_opening(s, 400),
                }
                for s in facts["scenes"]
            ],
        },
    }


TIMELINE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "story_days", "scenes"],
    "properties": {
        "analysis": {"type": "string"},
        "story_days": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "note", "scene_indexes"],
                "properties": {
                    "label": {"type": "string"},
                    "note": {"type": "string"},
                    "scene_indexes": {"type": "array", "items": {"type": "integer"}},
                },
            },
        },
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["scene_index", "tod", "scene_type", "weather", "time_note"],
                "properties": {
                    "scene_index": {"type": "integer"},
                    "tod": {"type": "string", "enum": list(TODS)},
                    "scene_type": {"type": "string", "enum": list(SCENE_TYPES)},
                    "weather": {"type": "string"},
                    "time_note": {"type": "string"},
                },
            },
        },
    },
}


def merge_timeline(heuristic: dict[str, Any], llm: dict[str, Any] | None, facts: dict[str, Any]) -> dict[str, Any]:
    """LLM timeline over the heuristic; a scene type named in the heading always stands."""
    if not llm:
        return heuristic
    count = len(facts["scenes"])
    days, placed = [], set()
    for row in llm.get("story_days") or []:
        indexes = [i for i in row.get("scene_indexes") or [] if isinstance(i, int) and 1 <= i <= count and i not in placed]
        label = _clean(row.get("label"), 40)
        if label and indexes:
            placed.update(indexes)
            days.append({"label": label, "note": _clean(row.get("note"), 120), "scene_indexes": sorted(indexes)})
    by_index = {r.get("scene_index"): r for r in llm.get("scenes") or [] if isinstance(r, dict)}
    scenes = []
    for base in heuristic["scenes"]:
        row = by_index.get(base["scene_index"]) or {}
        scene_type = base["scene_type"]
        if scene_type == "present" and row.get("scene_type") in SCENE_TYPES:
            scene_type = row["scene_type"]
        scenes.append({
            "scene_index": base["scene_index"],
            "tod": row.get("tod") if row.get("tod") in TODS else base["tod"],
            "scene_type": scene_type,
            "weather": _clean(row.get("weather"), 60),
            "time_note": _clean(row.get("time_note"), 160) or base["time_note"],
        })
    return {"story_days": days, "scenes": scenes, "analysis": _clean(llm.get("analysis"), 3000)}


# --- scene_staging ---------------------------------------------------------------------


def _pick_situation(config: dict[str, Any], tags: set[str], text: str) -> dict[str, Any]:
    """Vehicle locations decide outright; otherwise keyword hits in the scene outweigh the place type."""
    situations = list(config.get("situations") or [])
    if not situations:
        return {"id": "standing", "description": "", "posture": "standing"}
    best, best_score = situations[-1], 0
    for situation in situations:
        tag_hit = bool(tags & set(situation.get("space_tags") or []))
        if tag_hit and situation.get("id") == "vehicle":
            return situation
        score = int(tag_hit) + sum(
            1 for k in situation.get("keywords") or [] if re.search(rf"\b{re.escape(k)}\b", text)
        )
        if score > best_score:
            best, best_score = situation, score
    return best


def _driver(scene: dict[str, Any], cast: list[str], config: dict[str, Any]) -> str | None:
    words = [str(k).lower() for k in config.get("driver_keywords") or []]
    for line in scene["lines"]:
        if line["type"] != "action":
            continue
        for sentence in _sentences(line["text"]):
            low = sentence.lower()
            if any(w in low for w in words):
                for name in cast:
                    if _name_re(name).search(sentence):
                        return name
    return None


def _side_label(position: dict[str, Any]) -> str:
    side = position.get("side")
    if side in ("left", "right"):
        return f"{position['name']} frame-{side}"
    if side == "center":
        return f"{position['name']} center"
    return f"{position['name']} in the background"


def heuristic_staging(
    scene: dict[str, Any], location: dict[str, Any], cast: list[str], config: dict[str, Any]
) -> dict[str, Any]:
    text = " ".join(line["text"] for line in scene["lines"] if line["type"] == "action").lower()
    situation = _pick_situation(config, set(location.get("space_tags") or []), text)
    speakers = _unique([line.get("speaker") for line in scene["lines"] if line["type"] == "dialogue"])
    principals = [n for n in speakers if n in cast] + [n for n in cast if n not in speakers]
    record: dict[str, Any] = {
        "situation": situation.get("id") or "",
        "positions": [],
        "staging": "",
        "moves": [],
        "camera": "",
        "fixed_props": [],
        "mood": [],
        "performances": [],
        "crowd_words": [],
        "summary": "",
        "beats": {},
        "state_changes": [],
        "background": {},
        "breakdown": {},
    }
    if not principals:
        return record
    if situation.get("id") == "vehicle":
        driver = _driver(scene, principals, config) or principals[0]
        others = [n for n in principals if n != driver]
        record["positions"] = [{"name": driver, "side": "center", "posture": "driving", "facing": "the road"}]
        record["positions"] += [
            {"name": n, "side": "center" if i == 0 else "background", "posture": "passenger seat" if i == 0 else "rear seat", "facing": driver}
            for i, n in enumerate(others)
        ]
        passenger = f", {others[0]} in the passenger seat" if others else ""
        record["staging"] = (
            f"{driver} at the wheel{passenger} — {situation.get('description')}; the driver seat is on the side "
            "that matches the setting's traffic and never swaps between beats."
        )
        return record
    sides = ["left", "right", "center"]
    for i, name in enumerate(principals[:6]):
        side = sides[i] if i < len(sides) else "background"
        facing = principals[1] if i == 0 and len(principals) > 1 else principals[0] if i > 0 else ""
        record["positions"].append(
            {"name": name, "side": side, "posture": situation.get("posture") or "standing", "facing": facing}
        )
    if len(principals) == 1:
        record["staging"] = f"{principals[0]}: {situation.get('posture') or 'standing'}, {situation.get('description')}."
    else:
        a, b = principals[0], principals[1]
        record["staging"] = (
            f"{', '.join(_side_label(p) for p in record['positions'])} — {situation.get('description')}. "
            f"In singles {a} looks frame-right toward {b} and {b} looks frame-left toward {a}."
        )
    return record


def _beats_payload(scene: dict[str, Any], aliases: dict[str, str], limit: int = 14000) -> list[dict[str, Any]]:
    rows, used = [], 0
    for beat in scene.get("beats") or []:
        row = {"id": beat["id"], "kind": beat["kind"], "text": _clean(beat["text"], 600)}
        if beat.get("speaker"):
            row["speaker"] = aliases.get(beat["speaker"], beat["speaker"])
        if beat.get("parenthetical"):
            row["parenthetical"] = _clean(beat["parenthetical"], 120)
        used += len(row["text"]) + 40
        if used > limit:
            break
        rows.append(row)
    return rows


def staging_request(
    scene: dict[str, Any],
    location: dict[str, Any],
    cast: list[dict[str, Any]],
    config: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``context`` carries the story world, this scene's timing, and the alias map."""
    context = context or {}
    return {
        "system_prompt": str(config.get("staging_system_prompt") or ""),
        "payload": {
            "scene_index": scene["index"],
            "heading": scene["heading"],
            "world": context.get("world") or {},
            "timing": context.get("timing") or {},
            "location": {k: location.get(k) for k in ("canonical", "space_tags", "visual_desc", "layout")},
            "cast": cast,
            "beats": _beats_payload(scene, context.get("aliases") or {}),
        },
    }


_POSITIONS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "side", "posture", "facing"],
        "properties": {
            "name": {"type": "string"},
            "side": {"type": "string", "enum": list(SIDES)},
            "posture": {"type": "string"},
            "facing": {"type": "string"},
        },
    },
}

STAGING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "analysis", "summary", "situation", "positions", "staging", "moves", "beats", "state_changes",
        "background", "breakdown", "camera", "fixed_props", "mood", "performances", "crowd_words",
    ],
    "properties": {
        "analysis": {"type": "string"},
        "summary": {"type": "string"},
        "beats": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["beat", "on_screen", "off_screen", "addressee", "background"],
                "properties": {
                    "beat": {"type": "string"},
                    "on_screen": {"type": "array", "items": {"type": "string"}},
                    "off_screen": {"type": "array", "items": {"type": "string"}},
                    "addressee": {"type": "string"},
                    "background": {"type": "string"},
                },
            },
        },
        "state_changes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["beat", "subject", "state"],
                "properties": {"beat": {"type": "string"}, "subject": {"type": "string"}, "state": {"type": "string"}},
            },
        },
        "background": {
            "type": "object",
            "additionalProperties": False,
            "required": ["people", "description"],
            "properties": {
                "people": {"type": "string", "enum": ["none", "few", "crowd"]},
                "description": {"type": "string"},
            },
        },
        "breakdown": {
            "type": "object",
            "additionalProperties": False,
            "required": ["props", "vehicles", "extras", "stunts_fx", "makeup_hair"],
            "properties": {
                "props": {"type": "array", "items": {"type": "string"}},
                "vehicles": {"type": "array", "items": {"type": "string"}},
                "extras": {"type": "string"},
                "stunts_fx": {"type": "array", "items": {"type": "string"}},
                "makeup_hair": {"type": "array", "items": {"type": "string"}},
            },
        },
        "situation": {"type": "string"},
        "positions": _POSITIONS_SCHEMA,
        "staging": {"type": "string"},
        "moves": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["cue", "positions", "blocking"],
                "properties": {"cue": {"type": "string"}, "positions": _POSITIONS_SCHEMA, "blocking": {"type": "string"}},
            },
        },
        "camera": {"type": "string"},
        "fixed_props": {"type": "array", "items": {"type": "string"}},
        "mood": {"type": "array", "items": {"type": "string"}},
        "performances": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "note"],
                "properties": {"name": {"type": "string"}, "note": {"type": "string"}},
            },
        },
        "crowd_words": {"type": "array", "items": {"type": "string"}},
    },
}


def _normalize_positions(rows: Any, allowed: set[str]) -> list[dict[str, Any]]:
    return [
        {
            "name": str(p.get("name")),
            "side": p.get("side") if p.get("side") in SIDES else "background",
            "posture": _clean(p.get("posture"), 60),
            "facing": _clean(p.get("facing"), 80),
        }
        for p in rows or []
        if isinstance(p, dict) and str(p.get("name") or "") in allowed
    ]


def _action_text_norm(scene: dict[str, Any] | None) -> str:
    return _kw_norm(" ".join(line["text"] for line in (scene or {}).get("lines") or [] if line["type"] == "action"))


def _strings(values: Any, limit: int, count: int) -> list[str]:
    return [_clean(v, limit) for v in values or [] if _clean(v)][:count]


def _normalize_beats(raw: dict[str, Any], scene: dict[str, Any] | None, allowed: set[str], known: set[str]) -> dict[str, Any]:
    ids = {b["id"] for b in (scene or {}).get("beats") or []}
    beats: dict[str, Any] = {}
    for row in raw.get("beats") or []:
        beat = str(row.get("beat") or "")
        if beat not in ids or beat in beats:
            continue
        addressee = _clean_character(str(row.get("addressee") or ""))
        beats[beat] = {
            "on_screen": _unique([str(n) for n in row.get("on_screen") or [] if str(n) in allowed]),
            "off_screen": _unique([str(n) for n in row.get("off_screen") or [] if str(n) in known]),
            "addressee": addressee if addressee in known else ("group" if addressee == "GROUP" else ""),
            "background": _clean(row.get("background"), 120),
        }
    return beats


def normalize_staging(
    raw: dict[str, Any], cast: list[str], scene: dict[str, Any] | None = None, known: list[str] | None = None
) -> dict[str, Any] | None:
    """Validated LLM staging; None when it names nobody from the cast or has no layout.

    A move is kept only when its cue is found verbatim in the scene's action lines, so
    compute can switch layouts at the right beat; moves are ordered by where the cue falls.
    Per-beat entries and state changes must name a beat id from the scene; ``known`` is
    every character name (for people mentioned off screen).
    """
    allowed = set(cast)
    known_names = set(known or []) | allowed
    beat_ids = {b["id"] for b in (scene or {}).get("beats") or []}
    positions = _normalize_positions(raw.get("positions"), allowed)
    staging = _clean(raw.get("staging"), 700)
    if not staging or (cast and not positions):
        return None
    action = _action_text_norm(scene)
    moves = []
    for move in raw.get("moves") or []:
        cue = _clean(move.get("cue"), 80)
        at = action.find(_kw_norm(cue)) if cue and scene else -1
        blocking = _clean(move.get("blocking"), 300)
        if at < 0 or not blocking:
            continue
        moves.append((at, {"cue": cue, "positions": _normalize_positions(move.get("positions"), allowed), "blocking": blocking}))
    moves.sort(key=lambda item: item[0])
    return {
        "situation": _clean(raw.get("situation"), 80),
        "positions": positions,
        "staging": staging,
        "moves": [move for _, move in moves][:8],
        "analysis": _clean(raw.get("analysis"), 2000),
        "camera": _clean(raw.get("camera"), 200),
        "fixed_props": [_clean(p, 120) for p in raw.get("fixed_props") or [] if _clean(p)][:6],
        "mood": [_clean(m, 160) for m in raw.get("mood") or [] if _clean(m)][:2],
        "performances": [
            {"name": str(p.get("name")), "note": _clean(p.get("note"), 160)}
            for p in raw.get("performances") or []
            if str(p.get("name") or "") in allowed and _clean(p.get("note"))
        ][:6],
        "crowd_words": [_clean(w, 40).lower() for w in raw.get("crowd_words") or [] if _clean(w)][:10],
        "summary": _clean(raw.get("summary"), 80),
        "beats": _normalize_beats(raw, scene, allowed, known_names),
        "state_changes": [
            {"beat": str(c.get("beat")), "subject": _clean(c.get("subject"), 60), "state": _clean(c.get("state"), 160)}
            for c in raw.get("state_changes") or []
            if str(c.get("beat") or "") in beat_ids and _clean(c.get("subject")) and _clean(c.get("state"))
        ][:12],
        "background": {
            "people": (raw.get("background") or {}).get("people") if (raw.get("background") or {}).get("people") in ("none", "few", "crowd") else "",
            "description": _clean((raw.get("background") or {}).get("description"), 200),
        },
        "breakdown": {
            "props": _strings((raw.get("breakdown") or {}).get("props"), 80, 12),
            "vehicles": _strings((raw.get("breakdown") or {}).get("vehicles"), 80, 6),
            "extras": _clean((raw.get("breakdown") or {}).get("extras"), 80),
            "stunts_fx": _strings((raw.get("breakdown") or {}).get("stunts_fx"), 80, 8),
            "makeup_hair": _strings((raw.get("breakdown") or {}).get("makeup_hair"), 80, 8),
        },
    }


# --- beat plan -------------------------------------------------------------------------


def beat_plan_request(
    scene: dict[str, Any],
    location: dict[str, Any],
    cast: list[dict[str, Any]],
    staging: dict[str, Any],
    config: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context = context or {}
    vocab = load_base_playbook("cinematic_shot_vocab.json")
    per_beat = staging.get("beats") or {}
    beats = []
    for row in _beats_payload(scene, context.get("aliases") or {}):
        planned = per_beat.get(row["id"]) or {}
        beats.append({**row, **{k: planned[k] for k in ("on_screen", "addressee") if planned.get(k) not in (None, "")}})
    return {
        "system_prompt": str(config.get("beat_plan_system_prompt") or ""),
        "payload": {
            "scene_index": scene["index"],
            "heading": scene["heading"],
            "world": context.get("world") or {},
            "timing": context.get("timing") or {},
            "location": {k: location.get(k) for k in ("canonical", "space_tags", "layout")},
            "cast": cast,
            "staging": {k: staging.get(k) for k in ("situation", "positions", "staging", "moves", "camera")},
            "vocabulary": {k: vocab.get(k) or [] for k in ("shot_sizes", "angles", "movements", "coverage")},
            "lenses_mm": (load_base_playbook("lenses.json").get("defaults") or {}),
            "beats": beats,
        },
    }


def beat_plan_schema() -> dict[str, Any]:
    vocab = load_base_playbook("cinematic_shot_vocab.json")

    def enum(key: str) -> dict[str, Any]:
        return {"type": "string", "enum": list(vocab.get(key) or [])}

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["analysis", "axis", "shots"],
        "properties": {
            "analysis": {"type": "string"},
            "axis": {"type": "string"},
            "shots": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "beat", "shot_size", "angle", "coverage", "movement", "lens_mm", "composition",
                        "reason", "performances", "must_show", "must_not_show",
                    ],
                    "properties": {
                        "beat": {"type": "string"},
                        "shot_size": enum("shot_sizes"),
                        "angle": enum("angles"),
                        "coverage": enum("coverage"),
                        "movement": enum("movements"),
                        "lens_mm": {"type": "integer"},
                        "composition": {"type": "string"},
                        "reason": {"type": "string"},
                        "performances": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["name", "expression", "posture", "eyeline", "hands"],
                                "properties": {k: {"type": "string"} for k in ("name", "expression", "posture", "eyeline", "hands")},
                            },
                        },
                        "must_show": {"type": "array", "items": {"type": "string"}},
                        "must_not_show": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
        },
    }


def normalize_beat_plan(raw: dict[str, Any], scene: dict[str, Any], cast: list[str]) -> dict[str, Any] | None:
    """Per-beat shots keyed by beat id; values outside the shot vocabulary are dropped."""
    vocab = load_base_playbook("cinematic_shot_vocab.json")
    allowed = {k: set(vocab.get(v) or []) for k, v in (
        ("shot_size", "shot_sizes"), ("angle", "angles"), ("coverage", "coverage"), ("movement", "movements"))}
    ids = {b["id"] for b in scene.get("beats") or []}
    names = set(cast)
    shots: dict[str, Any] = {}
    for row in raw.get("shots") or []:
        beat = str(row.get("beat") or "")
        if beat not in ids or beat in shots:
            continue
        shot = {k: row[k] for k in allowed if row.get(k) in allowed[k]}
        lens = row.get("lens_mm")
        if isinstance(lens, int) and 10 <= lens <= 300:
            shot["lens_mm"] = lens
        for k, limit in (("composition", 200), ("reason", 200)):
            if _clean(row.get(k)):
                shot[k] = _clean(row.get(k), limit)
        shots[beat] = {
            "shot": shot,
            "performances": [
                {k: (str(p.get("name")) if k == "name" else _clean(p.get(k), 120)) for k in ("name", "expression", "posture", "eyeline", "hands")}
                for p in row.get("performances") or []
                if isinstance(p, dict) and str(p.get("name") or "") in names
            ][:6],
            "must_show": _strings(row.get("must_show"), 120, 6),
            "must_not_show": _strings(row.get("must_not_show"), 120, 6),
        }
    if not shots:
        return None
    return {"axis": _clean(raw.get("axis"), 240), "analysis": _clean(raw.get("analysis"), 3000), "shots": shots}


# --- story_review ----------------------------------------------------------------------


def review_request(
    facts: dict[str, Any], bible: dict[str, Any], timeline: dict[str, Any], stagings: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    layouts = {loc["key"]: loc.get("layout") or "" for loc in bible["locations"]}
    times = {s["scene_index"]: s for s in timeline["scenes"]}
    by_index = {s["scene_index"]: s for s in stagings}
    scenes = []
    for scene in facts["scenes"]:
        record = (by_index.get(scene["index"]) or {}).get("staging") or {}
        per_beat = record.get("beats") or {}
        scenes.append({
            "scene_index": scene["index"],
            "heading": scene["heading"],
            "timing": {k: times.get(scene["index"], {}).get(k) for k in ("tod", "scene_type", "weather")},
            "location_layout": layouts.get(scene["place_key"], ""),
            "positions": record.get("positions") or [],
            "moves": [{"cue": m["cue"], "blocking": m["blocking"]} for m in record.get("moves") or []],
            "state_changes": record.get("state_changes") or [],
            "beats": [
                {"id": b["id"], "kind": b["kind"], "speaker": b.get("speaker") or "", "text": _clean(b["text"], 160),
                 **({"on_screen": per_beat[b["id"]]["on_screen"]} if b["id"] in per_beat else {})}
                for b in scene.get("beats") or []
            ][:80],
        })
    return {
        "system_prompt": str(config.get("review_system_prompt") or ""),
        "payload": {
            "world": bible.get("world") or {},
            "aliases": bible.get("aliases") or {},
            "story_days": timeline.get("story_days") or [],
            "scenes": scenes,
        },
    }


REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["analysis", "issues"],
    "properties": {
        "analysis": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["scene_index", "beat", "severity", "kind", "message"],
                "properties": {
                    "scene_index": {"type": "integer"},
                    "beat": {"type": "string"},
                    "severity": {"type": "string", "enum": list(SEVERITIES)},
                    "kind": {"type": "string"},
                    "message": {"type": "string"},
                },
            },
        },
    },
}


def normalize_review(raw: dict[str, Any], facts: dict[str, Any]) -> list[dict[str, Any]]:
    beats = {s["index"]: {b["id"] for b in s.get("beats") or []} for s in facts["scenes"]}
    headings = {s["index"]: s.get("heading") or "" for s in facts["scenes"]}
    issues = []
    for row in raw.get("issues") or []:
        index = row.get("scene_index")
        if not isinstance(index, int) or (index and index not in beats):
            continue
        beat = str(row.get("beat") or "")
        message = _clean(row.get("message"), 400)
        if not message:
            continue
        issues.append({
            "scene_index": index,
            "heading": headings.get(index, ""),
            "beat": beat if index and beat in beats[index] else "",
            "severity": row.get("severity") if row.get("severity") in SEVERITIES else "warning",
            "kind": _tag(row.get("kind")) or "other",
            "message": message,
        })
    return issues[:60]


# --- LLM -------------------------------------------------------------------------------


def story_llm_status() -> tuple[bool, str]:
    flag = (os.environ.get("PREPRO_STORY_ANALYSIS_LLM") or "auto").strip().lower()
    if flag in _LLM_OFF:
        return False, "disabled (PREPRO_STORY_ANALYSIS_LLM)"
    if offline_mode():
        return False, "offline (SCRIPTBOX_OFFLINE=1)"
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        return False, "OPENAI_API_KEY is not configured"
    return True, "enabled"


def story_llm_model() -> str:
    from storyboard.llm_storyboard_planner import planner_model

    return os.environ.get("OPENAI_STORY_ANALYSIS_MODEL") or planner_model()


def _reasoning_effort() -> str:
    return (os.environ.get("OPENAI_STORY_ANALYSIS_REASONING_EFFORT") or "").strip().lower()


def _chat_json(project_id: str, kind: str, request: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """One schema-validated chat call, cached under the project's generated story pack."""
    from storyboard.cost_audit import AuditPersistenceError, record_call

    model = story_llm_model()
    effort = _reasoning_effort()
    digest = _sha({"analyzer": ANALYZER_ID, "model": model, "effort": effort, "request": request, "schema": schema})
    cache = generated_story_pack_dir(project_id) / "cache" / f"{kind}_{digest[:24]}.json"
    if cache.is_file():
        try:
            return {**json.loads(cache.read_text(encoding="utf-8")), "status": "cached"}
        except (OSError, json.JSONDecodeError):
            pass
    base = {"model": model, "request_sha256": digest}
    recorded = False
    try:
        from openai import OpenAI

        response = OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip()).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": request["system_prompt"]},
                {"role": "user", "content": json.dumps(request["payload"], ensure_ascii=False)},
            ],
            response_format={"type": "json_schema", "json_schema": {"name": kind, "strict": True, "schema": schema}},
            max_completion_tokens=int(os.environ.get("OPENAI_STORY_ANALYSIS_MAX_TOKENS", "8000")),
            **({"reasoning_effort": effort} if effort else {}),
        )
        record_call(provider="openai", endpoint="chat.completions", model=model, status="completed",
                    response=response, request={"story_analysis": kind, "request_sha256": digest})
        recorded = True
        raw = (response.choices[0].message.content or "{}").strip()
        result = {**base, "status": "completed", "raw_response": raw, "parsed": json.loads(raw),
                  "usage": usage_dict(response), "completed_at": _utc_now()}
        _write_json(cache, result)
        return result
    except AuditPersistenceError:
        raise
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        if not recorded:
            record_call(provider="openai", endpoint="chat.completions", model=model, status="error",
                        error=error, request={"story_analysis": kind, "request_sha256": digest})
        return {**base, "status": "error", "error": error}


# --- story_pack ------------------------------------------------------------------------


def _performance_text(record: dict[str, Any]) -> str:
    return "; ".join(f"{p['name']} — {p['note']}" for p in record.get("performances") or [])


def _staging_phases(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Opening layout plus one phase per move, each bounded by the next move's cue."""
    moves = record.get("moves") or []
    phases = [{"n": 0, "text": record["staging"], "positions": record.get("positions") or []}]
    for n, move in enumerate(moves, start=1):
        phases.append(
            {"n": n, "text": move["blocking"], "positions": move.get("positions") or [], "after_cue": move["cue"]}
        )
    for phase, nxt in zip(phases, phases[1:]):
        phase["until_cue"] = nxt["after_cue"]
    return phases


def _stage_lock(positions: list[dict[str, Any]], situation: str | None, has_moves: bool) -> dict[str, str] | None:
    if len(positions) < 2:
        return None
    hold = "until the script moves someone" if has_moves else "between beats"
    if situation == "vehicle":
        layout = ", ".join(f"{p['name']} ({p['posture']})" for p in positions)
        clause = f"STAGE LOCK (this scene): {layout}; nobody swaps seats {hold}"
    else:
        layout = ", ".join(_side_label(p) for p in positions)
        postures = _unique([p.get("posture") for p in positions])
        clause = (
            f"STAGE LOCK (this scene): {layout}"
            + (f" — {', '.join(postures)}" if postures else "")
            + f"; never swap sides {hold} unless OTS/POV coverage motivates a reverse"
        )
    return {"rule": f"Scene staging: {layout}", "prompt_clause": clause}


def _scene_by_index(facts: dict[str, Any], index: int) -> dict[str, Any]:
    return next((s for s in facts["scenes"] if s["index"] == index), {"beats": [], "heading": ""})


def _story_locks(
    facts: dict[str, Any], bible: dict[str, Any], timeline: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """World, recurring props, scene type and weather as continuity locks."""
    locks = []
    world = bible.get("world") or {}
    setting = ", ".join(x for x in (world.get("era"), world.get("region"), world.get("culture")) if x)
    if setting or world.get("production_design"):
        text = "; ".join(x for x in (setting, world.get("production_design")) if x)
        locks.append({"id": "story_world", "label": "Story world", "rule": f"World: {text}",
                      "prompt_clause": f"WORLD: {text} — sets, vehicles, signage and clothing fit this setting",
                      "source": "llm"})
    for prop in bible.get("props") or []:
        locks.append({"id": f"prop_{_tag(prop['name'])}", "label": prop["name"], "scene_indexes": prop["scene_indexes"],
                      "rule": f"{prop['name']}: {prop['description']}",
                      "prompt_clause": f"PROP IDENTITY ({prop['name']}): {prop['description']} — identical in every scene",
                      "source": "llm"})
    clauses = config.get("scene_type_clauses") or {}
    for row in timeline.get("scenes") or []:
        index = row["scene_index"]
        heading = _scene_by_index(facts, index)["heading"]
        if row.get("scene_type") not in (None, "", "present") and clauses.get(row["scene_type"]):
            locks.append({"id": f"scene_{index:03d}_type", "label": heading, "scene_indexes": [index],
                          "rule": f"Scene type: {row['scene_type']}", "prompt_clause": clauses[row["scene_type"]],
                          "source": "timeline"})
        if row.get("weather"):
            locks.append({"id": f"scene_{index:03d}_weather", "label": heading, "scene_indexes": [index],
                          "rule": f"Weather: {row['weather']}",
                          "prompt_clause": f"WEATHER (this scene): {row['weather']} — the same on every beat",
                          "source": "timeline"})
    return locks


def _state_locks(staging: dict[str, Any], facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Each lasting change applies from its beat until the same subject changes again.

    The beat's own text is the cue, so it must not already appear earlier in the scene.
    """
    index = staging["scene_index"]
    beats = _scene_by_index(facts, index)["beats"]
    position = {b["id"]: n for n, b in enumerate(beats)}
    usable = []
    for change in staging["staging"].get("state_changes") or []:
        n = position.get(change["beat"])
        if n is None:
            continue
        key = beats[n]["key"]
        earlier = " ".join(b["key"] for b in beats[:n])
        if len(key.split()) >= 2 and key not in earlier:
            usable.append((n, key, change))
    usable.sort(key=lambda item: item[0])
    locks = []
    for i, (n, key, change) in enumerate(usable, start=1):
        subject = change["subject"].lower()
        until = next((k for m, k, c in usable if m > n and c["subject"].lower() == subject), "")
        locks.append({
            "id": f"scene_{index:03d}_state_{i:02d}",
            "label": staging["heading"],
            "scene_indexes": [index],
            "after_cue": key,
            **({"until_cue": until} if until else {}),
            "rule": f"{change['subject']}: {change['state']}",
            "prompt_clause": f"STATE (this scene, from this beat on): {change['subject']} — {change['state']}",
            "source": staging["source"],
        })
    return locks


def _scene_plan_entry(staging: dict[str, Any], facts: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any]:
    """Scene notes plus one entry per beat, found in compute by the beat's text and occurrence."""
    index = staging["scene_index"]
    record = staging["staging"]
    timing = next((s for s in timeline.get("scenes") or [] if s["scene_index"] == index), {})
    day = next((d["label"] for d in timeline.get("story_days") or [] if index in d["scene_indexes"]), "")
    per_beat = record.get("beats") or {}
    shots = (staging.get("beat_plan") or {}).get("shots") or {}
    beats = []
    for beat in _scene_by_index(facts, index)["beats"]:
        entry: dict[str, Any] = {}
        if beat["id"] in per_beat:
            planned = per_beat[beat["id"]]
            entry.update({k: v for k, v in planned.items() if v or k == "on_screen"})
            # An empty frame on a spoken line only when the speaker is explicitly off screen.
            if beat["kind"] == "dialogue" and not planned["on_screen"] and beat["speaker"] not in planned["off_screen"]:
                entry.pop("on_screen", None)
        if beat["id"] in shots:
            entry.update({k: v for k, v in shots[beat["id"]].items() if v})
        if entry:
            beats.append({"key": beat["key"], "occurrence": beat["occurrence"], "beat": beat["id"], **entry})
    background = record.get("background") or {}
    notes = {
        "summary": record.get("summary") or "",
        "story_day": day,
        "scene_type": timing.get("scene_type") if timing.get("scene_type") not in (None, "present") else "",
        "weather": timing.get("weather") or "",
        "background": background.get("description") or ("no extras" if background.get("people") == "none" else ""),
        "breakdown": {k: v for k, v in (record.get("breakdown") or {}).items() if v},
        "axis": (staging.get("beat_plan") or {}).get("axis") or "",
    }
    entry = {k: v for k, v in notes.items() if v}
    if beats:
        entry["beats"] = beats
    return entry


def build_story_pack(
    facts: dict[str, Any],
    bible: dict[str, Any],
    stagings: list[dict[str, Any]],
    timeline: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Playbook files for this script: generated entries first, then the shared ones."""
    base = {name: load_base_playbook(name) for name in PACK_FILES}
    timeline = timeline or heuristic_timeline(facts)
    config = config or {}
    files: dict[str, dict[str, Any]] = {}

    groups: dict[str, dict[str, Any]] = {}
    for loc in bible["locations"]:
        group = groups.setdefault(
            loc["canonical"],
            {"canonical": loc["canonical"], "aliases": [], "space_tags": [], "visual_desc": loc["visual_desc"]},
        )
        group["aliases"] = _unique([*group["aliases"], loc["canonical"], loc["key"], *(loc.get("variants") or [])])
        group["space_tags"] = _unique([*group["space_tags"], *loc["space_tags"]])
    scenes_at = {p["key"]: p["scene_indexes"] for p in facts["places"]}
    layout_locks: dict[str, dict[str, Any]] = {}
    for loc in bible["locations"]:
        if not loc.get("layout"):
            continue
        lock = layout_locks.setdefault(
            loc["canonical"],
            {
                "id": f"location_{_tag(loc['canonical'])}_layout",
                "label": loc["canonical"],
                "scene_indexes": [],
                "rule": f"{loc['canonical']} geography: {loc['layout']}",
                "prompt_clause": f"LOCATION LAYOUT ({loc['canonical']}, same in every scene here): {loc['layout']}",
                "source": "llm",
            },
        )
        lock["scene_indexes"] = sorted({*lock["scene_indexes"], *scenes_at.get(loc["key"], [])})
    identity = base["location_identity.json"]
    files["location_identity.json"] = {
        "alias_groups": [*groups.values(), *(identity.get("alias_groups") or [])],
        "strip_patterns": identity.get("strip_patterns") or [],
    }

    all_action = " ".join(
        line["text"] for scene in facts["scenes"] for line in scene["lines"] if line["type"] == "action"
    )
    names = [c["name"] for c in bible["characters"]]
    aliases = bible.get("aliases") or {}
    # Proper names never appear in lower case; common nouns ("the watchman") do.
    private = [
        n.lower() for n in [*names, *aliases]
        if not re.search(rf"(?<![A-Za-z]){re.escape(n.lower())}(?![A-Za-z])", all_action)
        and len(n) >= 3
        and not re.search(r"\d", n)
    ]
    heading_tods = {s["index"]: s["tod"] for s in facts["scenes"]}
    sheets = {}
    for c in bible["characters"]:
        description = "; ".join(x for x in (c.get("age_range"), c.get("look"), c.get("physical_notes")) if x)
        if description or c.get("tier"):
            sheets[c["name"]] = {"description": description, "tier": c.get("tier") or ""}
    world = bible.get("world") or {}
    files["story_rules.json"] = {
        "action_mention_characters": names,
        "name_gender_hints": {
            "female": [c["name"] for c in bible["characters"] if c["gender"] == "female"],
            "male": [c["name"] for c in bible["characters"] if c["gender"] == "male"],
        },
        "private_terms": sorted(set(private)),
        "character_aliases": aliases,
        "character_sheets": sheets,
        "scene_times": {
            str(s["scene_index"]): s["tod"]
            for s in timeline["scenes"]
            if s.get("tod") and heading_tods.get(s["scene_index"]) in AMBIGUOUS_TODS
        },
        "world": world,
    }

    templates, packs = [], []
    locks = [lock for lock in layout_locks.values() if lock["scene_indexes"]]
    locks.extend(_story_locks(facts, bible, timeline, config))
    scene_plan: dict[str, Any] = {}
    crowd = list(bible.get("crowd_words") or [])
    for staging in stagings:
        record = staging["staging"]
        crowd.extend(record.get("crowd_words") or [])
        if not record.get("staging"):
            continue
        index = staging["scene_index"]
        extras = []
        if record.get("camera"):
            extras.append(f"Camera: {record['camera']}.")
        if record.get("fixed_props"):
            extras.append(f"Fixed props: {', '.join(record['fixed_props'])}.")
        if record.get("performances"):
            extras.append(f"Performance: {_performance_text(record)}.")
        background = record.get("background") or {}
        if background.get("description"):
            extras.append(f"Background: {background['description'].rstrip('.')}.")
        elif background.get("people") == "none":
            extras.append("Background: no extras, only the scripted cast.")
        for phase in _staging_phases(record):
            suffix = "" if phase["n"] == 0 else f"_move{phase['n']:02d}"
            window = {k: phase[k] for k in ("after_cue", "until_cue") if phase.get(k)}
            if phase["n"] == 0:
                lead = "SCENE STAGING (same on every beat of this scene"
                lead += f" until “{phase['until_cue']}”): " if phase.get("until_cue") else "): "
            else:
                lead = f"SCENE STAGING (from “{phase['after_cue']}”"
                lead += f" until “{phase['until_cue']}”): " if phase.get("until_cue") else " onward): "
            templates.append(
                {
                    "id": f"scene_{index:03d}_staging{suffix}",
                    "label": staging["heading"],
                    "scene_indexes": [index],
                    **window,
                    "scene_wide": True,
                    "skip_car_cabin_beats": record.get("situation") != "vehicle",
                    "text": " ".join([lead + phase["text"], *extras]),
                    "source": staging["source"],
                }
            )
            lock = _stage_lock(phase["positions"], record.get("situation"), bool(record.get("moves")))
            if lock:
                locks.append(
                    {
                        "id": f"scene_{index:03d}_stage{suffix}",
                        "label": staging["heading"],
                        "scene_indexes": [index],
                        **window,
                        "promote_as_stage_lock": True,
                        "supersedes_generic": True,
                        **lock,
                        "source": staging["source"],
                    }
                )
        if record.get("fixed_props"):
            locks.append(
                {
                    "id": f"scene_{index:03d}_props",
                    "label": staging["heading"],
                    "scene_indexes": [index],
                    "rule": f"Fixed props stay in place: {', '.join(record['fixed_props'])}",
                    "prompt_clause": f"PROPS (this scene): {', '.join(record['fixed_props'])} stay in the same place on every beat",
                    "source": staging["source"],
                }
            )
        locks.extend(_state_locks(staging, facts))
        if record.get("mood"):
            packs.append(
                {
                    "id": f"scene_{index:03d}_mood",
                    "label": staging["heading"],
                    "scene_indexes": [index],
                    "prompt_clauses": record["mood"],
                    "source": staging["source"],
                }
            )
    for staging in stagings:
        entry = _scene_plan_entry(staging, facts, timeline)
        if entry:
            scene_plan[str(staging["scene_index"])] = entry
    if scene_plan:
        files["scene_plan.json"] = {"scenes": scene_plan}
    files["blocking.json"] = {"templates": [*templates, *(base["blocking.json"].get("templates") or [])]}
    files["continuity_locks.json"] = {"locks": [*locks, *(base["continuity_locks.json"].get("locks") or [])]}
    if packs:
        files["cinematic_aesthetic.json"] = {"packs": [*packs, *(base["cinematic_aesthetic.json"].get("packs") or [])]}
    crowd = _unique([w for w in crowd if w])
    if crowd:
        files["beat_rules.json"] = {
            "extra_crowd_keywords": _unique([*(base["beat_rules.json"].get("extra_crowd_keywords") or []), *crowd])
        }
    return files


def _input_digest(draft: dict[str, Any], config: dict[str, Any], llm_model: str | None) -> str:
    return _sha(
        {
            "analyzer": ANALYZER_ID,
            "beats": draft.get("beats") or [],
            "config": config,
            "base": {name: load_base_playbook(name) for name in PACK_FILES},
            "llm_model": llm_model,
            "reasoning_effort": _reasoning_effort() if llm_model else "",
        }
    )


def _step_on(name: str) -> bool:
    """Optional LLM steps (PREPRO_STORY_TIMELINE / _BEAT_PLAN / _REVIEW), on by default."""
    return (os.environ.get(f"PREPRO_STORY_{name}") or "auto").strip().lower() not in _LLM_OFF


def _parsed(result: dict[str, Any] | None) -> dict[str, Any] | None:
    return (result or {}).get("parsed") if (result or {}).get("status") in ("completed", "cached") else None


def _scene_job(project_id: str, job: dict[str, Any], config: dict[str, Any], llm_on: bool) -> dict[str, Any]:
    """Staging, then the beat plan built on that staging, for one scene."""
    scene, location, cast = job["scene"], job["location"], job["cast"]
    fallback = heuristic_staging(scene, location, cast, config)
    result = _chat_json(project_id, "scene_staging", job["request"], STAGING_SCHEMA) if llm_on and cast else None
    parsed = _parsed(result)
    refined = normalize_staging(parsed, cast, scene, job["known"]) if parsed else None
    record = refined or fallback
    plan_result = plan = None
    if llm_on and cast and scene.get("beats") and _step_on("BEAT_PLAN"):
        plan_request = beat_plan_request(scene, location, job["members"], record, config, job["context"])
        plan_result = _chat_json(project_id, "scene_beat_plan", plan_request, beat_plan_schema())
        plan_parsed = _parsed(plan_result)
        plan = normalize_beat_plan(plan_parsed, scene, cast) if plan_parsed else None
    return {
        "scene_index": scene["index"],
        "heading": scene["heading"],
        "cast": cast,
        "source": "llm" if refined else "heuristic",
        "heuristic": fallback,
        "llm": result,
        "staging": record,
        "beat_plan_llm": plan_result,
        "beat_plan": plan,
    }


def _analyze(project_id: str, draft: dict[str, Any], config: dict[str, Any], llm_on: bool, llm_reason: str) -> dict[str, Any]:
    stage = begin_stage(project_id, "story_facts")
    stage.input(draft=draft, config={k: config.get(k) for k in ("caps_stopwords",)})
    facts = extract_story_facts(draft, config)
    stage.output(facts=facts)

    stage = begin_stage(project_id, "story_bible")
    request = bible_request(facts, config)
    stage.input(facts={k: facts[k] for k in ("places", "characters")}, llm_status=llm_reason,
                llm_request=request if llm_on else None)
    heuristic = heuristic_bible(facts, config)
    llm_result = _chat_json(project_id, "story_bible", request, BIBLE_SCHEMA) if llm_on and facts["scenes"] else None
    parsed = _parsed(llm_result)
    bible = merge_bible(heuristic, parsed, facts)
    stage.output(heuristic=heuristic, llm=llm_result, bible=bible, source="llm" if parsed else "heuristic")

    stage = begin_stage(project_id, "story_timeline")
    timeline_on = llm_on and _step_on("TIMELINE") and bool(facts["scenes"])
    request = timeline_request(facts, bible, config)
    stage.input(llm_status=llm_reason, llm_request=request if timeline_on else None)
    heuristic_times = heuristic_timeline(facts)
    timeline_result = _chat_json(project_id, "story_timeline", request, TIMELINE_SCHEMA) if timeline_on else None
    timeline_parsed = _parsed(timeline_result)
    timeline = merge_timeline(heuristic_times, timeline_parsed, facts)
    stage.output(heuristic=heuristic_times, llm=timeline_result, timeline=timeline,
                 source="llm" if timeline_parsed else "heuristic")

    stage = begin_stage(project_id, "scene_staging")
    aliases = bible.get("aliases") or {}
    locations = {loc["key"]: loc for loc in bible["locations"]}
    people = {c["name"]: c for c in bible["characters"]}
    times = {s["scene_index"]: s for s in timeline["scenes"]}
    jobs = []
    for scene in facts["scenes"]:
        cast = _unique([aliases.get(n, n) for n in scene["cast"] if aliases.get(n, n) in people])
        location = locations.get(scene["place_key"]) or {"canonical": scene["place_key"], "space_tags": [], "visual_desc": ""}
        members = [
            {
                "name": n, "gender": people[n]["gender"], "relationships": people[n].get("relationships") or "",
                "look": "; ".join(x for x in (people[n].get("age_range"), people[n].get("look"), people[n].get("physical_notes")) if x),
            }
            for n in cast
        ]
        timing = {k: times.get(scene["index"], {}).get(k) for k in ("tod", "scene_type", "weather")}
        context = {"world": bible.get("world") or {}, "timing": timing, "aliases": aliases}
        jobs.append({
            "scene": scene, "location": location, "cast": cast, "members": members, "context": context,
            "known": list(people), "request": staging_request(scene, location, members, config, context),
        })
    stage.input(
        llm_status=llm_reason,
        system_prompt=config.get("staging_system_prompt") if llm_on else None,
        beat_plan_system_prompt=config.get("beat_plan_system_prompt") if llm_on and _step_on("BEAT_PLAN") else None,
        scenes=[job["request"]["payload"] for job in jobs],
    )
    workers = max(1, int(os.environ.get("PREPRO_STORY_ANALYSIS_WORKERS", "6")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, _scene_job, project_id, job, config, llm_on) for job in jobs
        ]
        stagings = [f.result() for f in futures]
    stage.output(scenes=stagings)

    review: dict[str, Any] = {"source": "none", "issues": []}
    if llm_on and _step_on("REVIEW") and facts["scenes"]:
        stage = begin_stage(project_id, "story_review")
        request = review_request(facts, bible, timeline, stagings, config)
        stage.input(llm_request=request)
        review_result = _chat_json(project_id, "story_review", request, REVIEW_SCHEMA)
        review_parsed = _parsed(review_result)
        if review_parsed:
            review = {"source": "llm", "issues": normalize_review(review_parsed, facts),
                      "analysis": _clean(review_parsed.get("analysis"), 3000)}
        stage.output(llm=review_result, review=review)

    return {
        "facts": facts, "bible": bible, "timeline": timeline, "stagings": stagings, "review": review,
        "sources": {"bible": "llm" if parsed else "heuristic", "timeline": "llm" if timeline_parsed else "heuristic"},
    }


def ensure_story_pack(project_id: str, draft: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Analyse the script (unless unchanged) and write the project's generated story pack."""
    config = load_base_playbook("story_analysis.json")
    llm_on, llm_reason = story_llm_status()
    llm_model = story_llm_model() if llm_on else None
    digest = _input_digest(draft, config, llm_model)
    out_dir = generated_story_pack_dir(project_id)
    meta_path = out_dir / META_FILE

    if not force and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get("input_sha256") == digest and all((out_dir / n).is_file() for n in meta.get("files") or []):
            stage = begin_stage(project_id, "story_pack")
            stage.input(reason="script and shared playbooks unchanged since the last analysis", input_sha256=digest)
            stage.output(
                cached=True,
                meta=meta,
                files=lambda: {n: json.loads((out_dir / n).read_text(encoding="utf-8")) for n in meta.get("files") or []},
            )
            return meta

    audit_run = start_run(project_id, {"label": "story analysis", "scope": "story_analysis"}) if llm_on else None
    run_id = audit_run["run_id"] if audit_run else None
    status = "failed"
    try:
        with audit_scope(project_id=project_id, run_id=run_id, operation="story_analysis"):
            result = _analyze(project_id, draft, config, llm_on, llm_reason)
        status = "completed"
    finally:
        audit = finish_run(project_id, run_id, status) if run_id else None

    facts, bible, timeline, stagings, review = (
        result[k] for k in ("facts", "bible", "timeline", "stagings", "review")
    )
    stage = begin_stage(project_id, "story_pack")
    stage.input(
        bible=bible,
        timeline=timeline,
        staging=[{k: s[k] for k in ("scene_index", "heading", "source", "staging", "beat_plan")} for s in stagings],
    )
    files = build_story_pack(facts, bible, stagings, timeline, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in PACK_FILES:
        path = out_dir / name
        if name in files:
            _write_json(path, files[name])
        elif path.is_file():
            path.unlink()
    meta = {
        "analyzer": ANALYZER_ID,
        "input_sha256": digest,
        "created_at": _utc_now(),
        "llm": llm_reason,
        "llm_model": llm_model,
        "bible_source": result["sources"]["bible"],
        "timeline_source": result["sources"]["timeline"],
        "scenes": len(stagings),
        "scenes_staged_by_llm": sum(1 for s in stagings if s["source"] == "llm"),
        "scenes_with_beat_plan": sum(1 for s in stagings if s.get("beat_plan")),
        "review": {
            "source": review["source"],
            "issues": len(review["issues"]),
            "by_severity": dict(Counter(i["severity"] for i in review["issues"])),
        },
        "files": sorted(files),
        "audit_run_id": run_id,
        "audit_totals": (audit or {}).get("totals"),
    }
    _write_json(out_dir / REVIEW_FILE, {**review, "input_sha256": digest, "created_at": meta["created_at"]})
    _write_json(meta_path, meta)
    stage.output(files=files, written_to=str(out_dir), meta=meta, review=review, cost_audit=audit)
    return meta


def story_review(project_id: str) -> dict[str, Any] | None:
    """The last analysis summary and its consistency review, or None before the first analysis."""
    out_dir = generated_story_pack_dir(project_id)
    try:
        meta = json.loads((out_dir / META_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        review = json.loads((out_dir / REVIEW_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        review = {}
    if review.get("input_sha256") != meta.get("input_sha256"):
        review = {}
    keep = (
        "analyzer", "created_at", "llm", "llm_model", "bible_source", "timeline_source",
        "scenes", "scenes_staged_by_llm", "scenes_with_beat_plan", "audit_run_id", "audit_totals",
    )
    return {
        "meta": {k: meta.get(k) for k in keep},
        "source": review.get("source") or "none",
        "analysis": review.get("analysis") or "",
        "issues": review.get("issues") or [],
    }
