"""ML (and heuristic) scene summaries for default scene headings."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from storyboard.offline_mode import offline_mode

try:
    from dotenv import load_dotenv

    _app = Path(__file__).resolve().parents[1]
    load_dotenv(_app / ".env")
except Exception:
    pass

_SUMMARY_SYSTEM = """You write ultra-short scene titles for a Hollywood storyboard tool.
For each scene, return one plain summary of what happens.
Rules:
- 4 to 8 words
- Present tense
- Simple everyday language
- No INT/EXT, no day/night, no camera terms
- Do not start with "This scene" or "The scene"
- Do not list character names only — say what they do or feel
Return ONLY valid JSON: {"summaries": {"<scene_id>": "<summary>", ...}}"""


def scene_summary_enabled() -> bool:
    flag = (os.environ.get("PREPRO_SCENE_SUMMARY") or "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def scene_excerpt(elements: list[dict[str, Any]], *, max_chars: int = 1200) -> str:
    """Compact beat transcript used as summarizer input / cache key material."""
    lines: list[str] = []
    for el in elements or []:
        kind = str(el.get("type") or "").lower()
        text = _clean_ws(str(el.get("text") or ""))
        if not text:
            continue
        if kind == "action":
            lines.append(text)
        elif kind == "character":
            lines.append(f"{text}:")
        elif kind == "parenthetical":
            lines.append(text)
        elif kind == "dialogue":
            lines.append(f'"{text}"')
        if sum(len(x) + 1 for x in lines) >= max_chars:
            break
    out = " ".join(lines)
    return out[:max_chars]


def scene_content_hash(excerpt: str) -> str:
    return hashlib.sha256((excerpt or "").encode("utf-8")).hexdigest()[:24]


def heuristic_scene_summary(elements: list[dict[str, Any]]) -> str:
    """Deterministic fallback when OpenAI is unavailable — keep it short and plain."""
    actions = [
        _clean_ws(str(el.get("text") or ""))
        for el in (elements or [])
        if el.get("type") == "action" and str(el.get("text") or "").strip()
    ]
    skip_prefixes = (
        "title appears",
        "cut to",
        "super:",
        "superimpose",
        "fade in",
        "fade out",
    )
    pick = ""
    for action in actions:
        for sent in re.split(r"(?<=[.!?])\s+", action):
            sent = _clean_ws(sent).rstrip(" .")
            low = sent.lower()
            if len(sent) < 20:
                continue
            if any(low.startswith(p) for p in skip_prefixes):
                continue
            if " " not in sent:
                continue
            pick = sent
            break
        if pick:
            break

    if not pick:
        speaker = ""
        for el in elements or []:
            kind = str(el.get("type") or "").lower()
            text = _clean_ws(str(el.get("text") or ""))
            if kind == "character" and text:
                speaker = text.title()
            elif kind == "dialogue" and text and len(text) >= 8:
                pick = f"{speaker} speaks" if speaker else "A tense exchange"
                break
        if not pick:
            pick = "Key story moment"

    # Compress to a short title-like phrase
    words = re.findall(r"[A-Za-z0-9']+", pick)
    while words and words[0].lower() in (
        "the", "a", "an", "of", "to", "and", "as", "on", "in", "at", "for", "with"
    ):
        words = words[1:]
    if len(words) > 6:
        words = words[:6]
    if not words:
        summary = "Key story moment"
    else:
        # Simple title case, keep ALLCAPS names as-is if already upper in source
        summary = " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
        summary = summary[:1].upper() + summary[1:]
    return summary[:70]


def _summary_model() -> str:
    return (
        os.environ.get("OPENAI_SCENE_SUMMARY_MODEL")
        or os.environ.get("OPENAI_VERIFY_MODEL")
        or "gpt-4o-mini"
    )


def _summary_user_message(items: list[dict[str, str]]) -> str:
    payload = [
        {
            "id": it["id"],
            "setting": it.get("base") or "",
            "beats": it.get("excerpt") or "",
        }
        for it in items
    ]
    return (
        "Summarize each scene from its beats.\n"
        + json.dumps({"scenes": payload}, ensure_ascii=False)
    )


def summary_request_preview(sequences: list[dict[str, Any]]) -> dict[str, Any]:
    """The exact summary requests an online run would send for these sequences."""
    items = []
    for seq in sequences:
        excerpt = scene_excerpt(list(seq.get("elements") or []))
        if excerpt:
            items.append({
                "id": str(seq.get("id") or ""),
                "base": str(seq.get("scene_heading_base") or ""),
                "excerpt": excerpt,
            })
    return {
        "model": _summary_model(),
        "enabled": scene_summary_enabled() and not offline_mode(),
        "system": _SUMMARY_SYSTEM,
        "batches": [
            _summary_user_message(items[i : i + 12]) for i in range(0, len(items), 12)
        ],
    }


def _openai_summarize_batch(items: list[dict[str, str]]) -> dict[str, str]:
    """items: [{id, base, excerpt}] -> {id: summary}"""
    if not items or offline_mode():
        return {}
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        return {}
    model = _summary_model()
    user = _summary_user_message(items)
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=model,
            temperature=0.3,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user", "content": user},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        data = json.loads(raw)
        summaries = data.get("summaries") if isinstance(data, dict) else None
        if not isinstance(summaries, dict):
            summaries = {
                k: v
                for k, v in (data or {}).items()
                if isinstance(k, str) and isinstance(v, str) and k != "summaries"
            }
        out: dict[str, str] = {}
        for it in items:
            sid = it["id"]
            val = summaries.get(sid) if isinstance(summaries, dict) else None
            if isinstance(val, str) and val.strip():
                out[sid] = _clean_ws(val)[:140]
        return out
    except Exception as exc:
        # Surface once per batch in server logs; callers keep heuristic fallback.
        print(f"[scene_summary] OpenAI summarize failed: {exc}")
        return {}


def format_heading_with_summary(base: str, summary: str) -> str:
    """Display heading is the summary alone (slug kept separately as scene_heading_base)."""
    s = _clean_ws(summary)
    if s:
        return s[:180]
    b = _clean_ws(base)
    return b[:180] if b else "Scene"



def enrich_sequences_with_summaries(
    sequences: list[dict[str, Any]],
    *,
    prior_sequences: list[dict[str, Any]] | None = None,
    use_ml: bool | None = None,
) -> list[dict[str, Any]]:
    """Fill scene_summary + default_scene_heading on each sequence.

    Reuses prior ML summaries when the beat excerpt hash matches.
    """
    if use_ml is None:
        use_ml = scene_summary_enabled()

    prior_by_id = {
        str(s.get("id")): s for s in (prior_sequences or []) if s.get("id")
    }
    need_ml: list[dict[str, str]] = []
    pending: list[dict[str, Any]] = []

    for seq in sequences:
        row = dict(seq)
        base = (
            row.get("scene_heading_base")
            or row.get("source_scene_heading")
            or "SCENE"
        )
        base = _clean_ws(str(base))
        if " — " in base:
            base = _clean_ws(base.split(" — ", 1)[0])

        excerpt = scene_excerpt(list(row.get("elements") or []))
        content_hash = scene_content_hash(excerpt)
        row["scene_summary_hash"] = content_hash
        row["scene_heading_base"] = base

        if row.get("scene_summary_status") == "story_pack" and row.get("scene_summary"):
            row["default_scene_heading"] = format_heading_with_summary(base, str(row["scene_summary"]))
            pending.append(row)
            continue

        prior = prior_by_id.get(str(row.get("id")))
        cached = ""
        prior_status = ""
        if prior and str(prior.get("scene_summary_hash") or "") == content_hash:
            prior_status = str(prior.get("scene_summary_status") or "")
            # Only trust prior ML summaries when ML is enabled; always reuse when ML is off.
            if (not use_ml) or prior_status in ("ml", "cached"):
                cached = _clean_ws(str(prior.get("scene_summary") or ""))

        if cached:
            row["scene_summary"] = cached
            row["scene_summary_status"] = (
                "cached" if prior_status in ("ml", "cached") else prior_status or "cached"
            )
            row["default_scene_heading"] = format_heading_with_summary(base, cached)
            pending.append(row)
            continue

        heuristic = heuristic_scene_summary(list(row.get("elements") or []))
        row["scene_summary"] = heuristic
        row["scene_summary_status"] = "heuristic"
        row["default_scene_heading"] = format_heading_with_summary(base, heuristic)
        pending.append(row)
        if use_ml and excerpt:
            need_ml.append(
                {
                    "id": str(row.get("id") or ""),
                    "base": base,
                    "excerpt": excerpt,
                }
            )

    if need_ml:
        ml_map: dict[str, str] = {}
        for i in range(0, len(need_ml), 12):
            ml_map.update(_openai_summarize_batch(need_ml[i : i + 12]))
        if ml_map:
            for row in pending:
                sid = str(row.get("id") or "")
                if sid in ml_map:
                    row["scene_summary"] = ml_map[sid]
                    row["scene_summary_status"] = "ml"
                    row["default_scene_heading"] = format_heading_with_summary(
                        str(row.get("scene_heading_base") or ""),
                        ml_map[sid],
                    )

    for row in pending:
        row["scene_heading"] = row.get("default_scene_heading") or row.get(
            "scene_heading"
        )

    return pending


def apply_scene_heading_summaries(
    bundle: dict[str, Any],
    *,
    prior_bundle: dict[str, Any] | None = None,
    use_ml: bool | None = None,
) -> dict[str, Any]:
    """Upgrade sequence headings with ML/heuristic summaries (shallow-copy bundle)."""
    out = dict(bundle)
    seqs = list((out.get("sequences") or {}).get("sequences") or [])
    prior = list(((prior_bundle or {}).get("sequences") or {}).get("sequences") or [])
    enriched = enrich_sequences_with_summaries(
        seqs, prior_sequences=prior, use_ml=use_ml
    )
    out["sequences"] = {"sequences": enriched}
    return out
