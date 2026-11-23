"""Capture aesthetic look-reference frames from a YouTube URL (yt-dlp + ffmpeg)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from storyboard.offline_mode import offline_mode, require_online

try:
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import download_range_func
except ImportError:  # pragma: no cover
    YoutubeDL = None  # type: ignore[misc, assignment]
    download_range_func = None  # type: ignore[misc, assignment]

YOUTUBE_REFERER = "https://www.youtube.com/"
_CLIENT_USER_AGENTS = {
    "ANDROID_VR": (
        "com.google.android.apps.youtube.vr.oculus/1.65.10 "
        "(Linux; U; Android 12L; eureka-user Build/SQ3A.220605.009.A1) gzip"
    ),
    "ANDROID": "com.google.android.youtube/20.10.38 (Linux; U; Android 11) gzip",
}

MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "cinematic": {
        "id": "mood_cinematic",
        "name": "Cinematic drama",
        "prompt_clauses": [
            "photoreal cinematic production still, motivated lighting",
            "expressive performance, filmic contrast and shallow depth of field",
        ],
    },
    "noir": {
        "id": "mood_noir",
        "name": "Noir",
        "prompt_clauses": [
            "high-contrast noir lighting, deep shadows, practical street lamps",
            "moody desaturated palette with hard rim light",
        ],
    },
    "warm_nostalgia": {
        "id": "mood_warm_nostalgia",
        "name": "Warm nostalgia",
        "prompt_clauses": [
            "warm nostalgic color grade, soft grain, intimate framing",
            "golden hour / soft window light, bittersweet memory atmosphere",
        ],
    },
    "daylight_realism": {
        "id": "mood_daylight_realism",
        "name": "Daylight realism",
        "prompt_clauses": [
            "naturalistic daylight, documentary-adjacent realism",
            "clean skin tones, soft ambient fill, observational framing",
        ],
    },
}


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (cleaned or "look")[:48]


def youtube_ydl_opts(*, download: bool = False) -> dict[str, Any]:
    return {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "skip_download": not download,
        "format": "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]/bv*/b",
        "extractor_args": {
            "youtube": {"player_client": ["android", "android_vr"]},
        },
        "source_address": "0.0.0.0",
    }


def _http_url(value: Any) -> str | None:
    if not value:
        return None
    url = str(value)
    if url.startswith("https://") or url.startswith("http://"):
        return url
    return None


def _headers_for_format(info: dict[str, Any], fmt: dict[str, Any] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    headers.update(info.get("http_headers") or {})
    if fmt:
        headers.update(fmt.get("http_headers") or {})
    headers.setdefault("Referer", YOUTUBE_REFERER)
    headers.setdefault("Origin", "https://www.youtube.com")
    headers.setdefault("User-Agent", _CLIENT_USER_AGENTS["ANDROID"])
    return {str(k): str(v) for k, v in headers.items()}


def iter_video_streams(info: dict[str, Any]) -> list[tuple[str, dict[str, str]]]:
    ordered: list[dict[str, Any]] = []
    for fmt in info.get("requested_formats") or []:
        if fmt.get("vcodec") not in (None, "none") and _http_url(fmt.get("url")):
            ordered.append(fmt)
    if _http_url(info.get("url")) and info.get("vcodec") not in (None, "none"):
        ordered.append(info)
    extras = [
        fmt
        for fmt in (info.get("formats") or [])
        if _http_url(fmt.get("url")) and fmt.get("vcodec") not in (None, "none", "images")
    ]
    extras.sort(
        key=lambda fmt: (
            0 if (fmt.get("height") or 0) <= 1080 else 1,
            -(fmt.get("height") or 0),
            -(fmt.get("tbr") or 0),
        )
    )
    for fmt in extras:
        if fmt not in ordered:
            ordered.append(fmt)
    out: list[tuple[str, dict[str, str]]] = []
    for fmt in ordered:
        url = _http_url(fmt.get("url"))
        if url:
            out.append((url, _headers_for_format(info, fmt)))
    return out


def extract_youtube_info(youtube_url: str) -> dict[str, Any]:
    require_online("YouTube look capture")
    if YoutubeDL is None:
        raise RuntimeError("yt-dlp is not installed (pip install yt-dlp).")
    with YoutubeDL(youtube_ydl_opts()) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    if not isinstance(info, dict):
        raise RuntimeError("yt-dlp returned no video information.")
    return info


def run_ffmpeg_frame(
    stream_url: str, headers: dict[str, str], timestamp: float, out_path: Path
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_blob = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k.lower() != "user-agent")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    ua = headers.get("User-Agent")
    if ua:
        cmd.extend(["-user_agent", ua])
    if header_blob:
        cmd.extend(["-headers", header_blob])
    cmd.extend(
        [
            "-ss",
            str(max(0.0, timestamp)),
            "-i",
            stream_url,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ]
    )
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"ffmpeg failed: {r.stderr or r.stdout or 'unknown error'}")


def run_ytdlp_clip_frame(youtube_url: str, timestamp: float, out_path: Path) -> None:
    require_online("YouTube look capture")
    if YoutubeDL is None or download_range_func is None:
        raise RuntimeError("yt-dlp is not installed (pip install yt-dlp).")
    work = out_path.parent
    stub = work / f"{out_path.stem}_clip"
    start = max(0.0, timestamp)
    opts = youtube_ydl_opts(download=True)
    opts.update(
        {
            "outtmpl": str(stub) + ".%(ext)s",
            "download_ranges": download_range_func(
                None, [{"start_time": start, "end_time": start + 0.6}]
            ),
            "overwrites": True,
            "force_keyframes_at_cuts": False,
        }
    )
    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([youtube_url])
        clips = [p for p in work.glob(f"{stub.name}.*") if p.is_file()]
        if not clips:
            raise RuntimeError("yt-dlp did not write a clip for this timestamp.")
        r = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(clips[0]),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"ffmpeg failed on yt-dlp clip: {r.stderr or r.stdout or 'unknown error'}"
            )
    finally:
        for path in work.glob(f"{stub.name}.*"):
            path.unlink(missing_ok=True)


def resolve_look_package(
    *,
    movie_name: str | None,
    mood: str | None,
    style_templates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match a known style template or build a custom look package."""
    movie = (movie_name or "").strip()
    mood_key = (mood or "").strip().lower().replace(" ", "_")
    if movie:
        key = movie.lower()
        for tmpl in style_templates:
            if str(tmpl.get("id") or "").lower() == key:
                return {"kind": "preset", "style": tmpl}
            if str(tmpl.get("movie_name") or "").lower() == key:
                return {"kind": "preset", "style": tmpl}
            if str(tmpl.get("name") or "").lower() == key:
                return {"kind": "preset", "style": tmpl}

    mood_pack = MOOD_PRESETS.get(mood_key) or MOOD_PRESETS["cinematic"]
    clauses = list(mood_pack["prompt_clauses"])
    if movie:
        clauses.insert(
            0,
            f"cinematic still inspired by the emotional tone of the film {movie} "
            "(aesthetic reference only, not a frame copy)",
        )
    custom = {
        "id": f"custom_{_slug(movie or mood_pack['id'])}",
        "kind": "custom",
        "movie_name": movie or mood_pack["name"],
        "name": movie or mood_pack["name"],
        "prompt_clauses": clauses,
    }
    return {"kind": "custom", "style": custom}


LOOK_DESCRIBE_SYSTEM = (
    "You extract reusable cinematic LOOK notes from still frames. "
    "Describe only photographic/aesthetic qualities useful for prompting a new storyboard image. "
    "Do NOT name actors, describe faces, quote on-screen text, or invent plot. "
    "Do NOT prescribe copying composition or framing from the stills."
)

LOOK_DESCRIBE_USER = (
    "These stills are aesthetic references for a film look. Return JSON with:\n"
    '- "summary": one sentence overall look\n'
    '- "clauses": 4-8 short prompt clauses covering color grade, lighting quality, '
    "contrast, film texture/grain, lens/depth feel, atmosphere/palette\n"
    "Each clause must be imperative visual guidance (e.g. 'warm amber key with soft "
    "falloff', 'slight film grain, muted greens'). No character identity."
)


def describe_look_images(image_bytes_list: list[bytes]) -> dict[str, Any]:
    """Vision-extract aesthetic clauses from look stills (no identity / frame copy)."""
    import base64
    import os

    if not image_bytes_list:
        return {"summary": "", "clauses": [], "status": "empty"}
    if offline_mode():
        return {"summary": "", "clauses": [], "status": "offline", "error": "SCRIPTBOX_OFFLINE=1"}

    key = os.environ.get("OPENAI_API_KEY")
    model = (
        os.environ.get("OPENAI_LOOK_DESCRIBE_MODEL")
        or os.environ.get("OPENAI_VERIFY_MODEL")
        or "gpt-4o-mini"
    ).strip() or "gpt-4o-mini"
    if not key:
        return {
            "summary": "",
            "clauses": [],
            "status": "unavailable",
            "error": "OPENAI_API_KEY not set",
        }

    content: list[dict[str, Any]] = [{"type": "text", "text": LOOK_DESCRIBE_USER}]
    for raw in image_bytes_list[:8]:
        if not raw:
            continue
        b64 = base64.b64encode(raw).decode("ascii")
        mime = "image/jpeg"
        if raw[:8].startswith(b"\x89PNG"):
            mime = "image/png"
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    if len(content) == 1:
        return {"summary": "", "clauses": [], "status": "empty"}

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": LOOK_DESCRIBE_SYSTEM},
                {"role": "user", "content": content},
            ],
            response_format={"type": "json_object"},
            max_tokens=700,
        )
        raw_text = resp.choices[0].message.content or "{}"
        data = json.loads(raw_text)
        clauses = [
            str(c).strip()
            for c in (data.get("clauses") or [])
            if str(c).strip()
        ]
        summary = str(data.get("summary") or "").strip()
        return {
            "summary": summary,
            "clauses": clauses[:10],
            "status": "completed",
            "model": model,
            "raw_response": raw_text,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "summary": "",
            "clauses": [],
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def refresh_look_details(
    assets_root: Path,
    target: dict[str, Any],
) -> dict[str, Any]:
    """Read look_ref_paths from target, extract text clauses onto the same dict."""
    row = dict(target or {})
    paths = [p for p in (row.get("look_ref_paths") or []) if isinstance(p, str)]
    blobs: list[bytes] = []
    used: list[str] = []
    root = assets_root.resolve()
    for rel in paths[-8:]:
        clean = rel.replace("\\", "/").lstrip("/")
        if not clean or ".." in clean.split("/"):
            continue
        path = (root / clean).resolve()
        if not str(path).startswith(str(root)) or not path.is_file():
            continue
        raw = path.read_bytes()
        if raw:
            blobs.append(raw)
            used.append(clean)
    described = describe_look_images(blobs)
    row["look_detail_summary"] = described.get("summary") or ""
    row["look_detail_clauses"] = list(described.get("clauses") or [])
    row["look_detail_status"] = described.get("status")
    row["look_detail_source_paths"] = used
    if described.get("error"):
        row["look_detail_error"] = described["error"]
    else:
        row.pop("look_detail_error", None)
    row["look_refs_as_images"] = False
    return row


# --- Session extract / extract-more (parity with webapp admin tool) ---

BATCH_SIZE = 10
SESSION_META = "session_meta.json"
SESSION_TIMES = "timestamps.json"


def compute_timestamps(
    duration: float,
    interval_seconds: float | None,
    count: int,
) -> list[float]:
    if duration <= 0:
        raise ValueError("Invalid video duration.")
    margin = max(0.5, duration * 0.02)
    lo, hi = margin, max(margin + 0.1, duration - margin)
    if interval_seconds is not None and interval_seconds > 0:
        times = [i * interval_seconds for i in range(count)]
        times = [t for t in times if t < hi]
        if len(times) < count:
            t = times[-1] if times else 0.0
            while len(times) < count and t + interval_seconds < hi:
                t += interval_seconds
                times.append(t)
        if len(times) < count:
            return compute_timestamps(duration, None, count)
        return times[:count]
    if hi <= lo:
        return [duration / 2] * count
    step = (hi - lo) / (count + 1)
    return [lo + step * (i + 1) for i in range(count)]


def _spread_non_overlapping(
    duration: float,
    used: list[float],
    count: int,
) -> list[float]:
    margin = max(0.5, duration * 0.02)
    lo, hi = margin, max(margin + 0.1, duration - margin)
    min_sep = max(0.2, duration / 400)
    used_sorted = sorted(used)
    candidates: list[float] = []
    for i in range(6000):
        t = lo + (hi - lo) * (i + 0.5) / 6000
        if all(abs(t - u) >= min_sep for u in used_sorted):
            candidates.append(t)
    if len(candidates) < count:
        min_sep *= 0.4
        candidates = []
        for i in range(12000):
            t = lo + (hi - lo) * (i + 0.5) / 12000
            if all(abs(t - u) >= min_sep * 0.8 for u in used_sorted):
                candidates.append(t)
    if len(candidates) < count:
        raise ValueError(
            "Not enough room in the video for more unique capture times. "
            "Try a longer video or fewer batches."
        )
    if count == 1:
        return [candidates[len(candidates) // 2]]
    pick_idx = [round(j * (len(candidates) - 1) / (count - 1)) for j in range(count)]
    return [candidates[int(j)] for j in pick_idx]


def additional_timestamps(
    duration: float,
    used: list[float],
    count: int,
    interval_seconds: float | None,
) -> list[float]:
    margin = max(0.5, duration * 0.02)
    hi = max(margin + 0.1, duration - margin)
    used_sorted = sorted(used)
    new_block: list[float] = []
    if interval_seconds is not None and interval_seconds > 0:
        start = max(used_sorted) + interval_seconds if used_sorted else 0.0
        t = start
        while len(new_block) < count and t < hi - 1e-6:
            new_block.append(t)
            t += interval_seconds
        if len(new_block) >= count:
            return new_block[:count]
        used_extra = used_sorted + new_block
        count_remain = count - len(new_block)
        return new_block + _spread_non_overlapping(duration, used_extra, count_remain)
    return _spread_non_overlapping(duration, used_sorted, count)


def write_session_meta(
    session_dir: Path,
    *,
    youtube_url: str,
    duration: float,
    interval_seconds: float | None,
    movie_name: str = "",
) -> None:
    payload = {
        "youtube_url": youtube_url,
        "duration": duration,
        "interval_seconds": interval_seconds,
        "movie_name": movie_name,
    }
    (session_dir / SESSION_META).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def read_session_meta(session_dir: Path) -> dict[str, Any]:
    path = session_dir / SESSION_META
    if not path.is_file():
        raise FileNotFoundError("Missing session metadata.")
    return json.loads(path.read_text(encoding="utf-8"))


def read_timestamps_list(session_dir: Path) -> list[float]:
    path = session_dir / SESSION_TIMES
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("times", []))


def write_timestamps_list(session_dir: Path, times: list[float]) -> None:
    (session_dir / SESSION_TIMES).write_text(
        json.dumps({"times": times}, indent=2) + "\n", encoding="utf-8"
    )


def session_frame_count(session_dir: Path) -> int:
    times = read_timestamps_list(session_dir)
    if times:
        return len(times)
    mx = -1
    for path in session_dir.glob("raw_*.jpg"):
        m = re.match(r"raw_(\d+)\.jpg$", path.name)
        if m:
            mx = max(mx, int(m.group(1)))
    return mx + 1 if mx >= 0 else 0


def extract_frames_at_times(
    session_dir: Path,
    streams: list[tuple[str, dict[str, str]]],
    start_index: int,
    timestamps: list[float],
    youtube_url: str,
) -> None:
    if not streams:
        raise ValueError("No playable video stream found for this URL.")
    stream_i = 0
    for offset, t in enumerate(timestamps):
        i = start_index + offset
        raw = session_dir / f"raw_{i}.jpg"
        last_err: Exception | None = None
        grabbed = False
        for j in range(stream_i, min(len(streams), stream_i + 4)):
            stream_url, headers = streams[j]
            try:
                run_ffmpeg_frame(stream_url, headers, t, raw)
                stream_i = j
                grabbed = True
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if not grabbed:
            try:
                run_ytdlp_clip_frame(youtube_url, t, raw)
                grabbed = True
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if not grabbed or not raw.is_file():
            raise RuntimeError(
                f"Could not capture frame at {t}s: {last_err or 'unknown error'}"
            )


def look_sessions_dir(assets_root: Path) -> Path:
    d = assets_root / "look_sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def start_look_extract_session(
    assets_root: Path,
    youtube_url: str,
    *,
    interval_seconds: float | None = None,
    movie_name: str = "",
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    import secrets

    sid = secrets.token_hex(16)
    session_dir = look_sessions_dir(assets_root) / sid
    session_dir.mkdir(parents=True, exist_ok=False)
    try:
        info = extract_youtube_info(youtube_url.strip())
        duration = float(info.get("duration") or 0)
        title = str(info.get("title") or movie_name or "look")
        streams = iter_video_streams(info)
        times = compute_timestamps(duration, interval_seconds, batch_size)
        write_session_meta(
            session_dir,
            youtube_url=youtube_url.strip(),
            duration=duration,
            interval_seconds=interval_seconds,
            movie_name=movie_name or title,
        )
        extract_frames_at_times(session_dir, streams, 0, times, youtube_url.strip())
        write_timestamps_list(session_dir, times)
    except Exception:
        import shutil

        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    return {
        "session_id": sid,
        "duration_seconds": duration,
        "frame_count": len(times),
        "title": title,
        "movie_name": movie_name or title,
    }


def append_look_extract_session(
    assets_root: Path,
    session_id: str,
    *,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    session_dir = look_sessions_dir(assets_root) / session_id
    if not session_dir.is_dir():
        raise FileNotFoundError("Session not found.")
    meta = read_session_meta(session_dir)
    youtube_url = str(meta["youtube_url"])
    duration = float(meta["duration"])
    raw_iv = meta.get("interval_seconds")
    interval_seconds = float(raw_iv) if raw_iv is not None else None
    used = read_timestamps_list(session_dir)
    if not used:
        raise RuntimeError("Session has no timestamps; start with Extract.")
    new_times = additional_timestamps(duration, used, batch_size, interval_seconds)
    info = extract_youtube_info(youtube_url)
    streams = iter_video_streams(info)
    start = len(used)
    extract_frames_at_times(session_dir, streams, start, new_times, youtube_url)
    write_timestamps_list(session_dir, used + new_times)
    total = len(used) + len(new_times)
    return {"session_id": session_id, "frame_count": total}


def apply_look_selection(
    assets_root: Path,
    session_id: str,
    ordered_indices: list[int],
    *,
    movie_name: str = "",
    folder_slug: str | None = None,
) -> dict[str, Any]:
    """Copy selected session frames into look_refs/<slug>/ and return relative paths."""
    session_dir = look_sessions_dir(assets_root) / session_id
    if not session_dir.is_dir():
        raise FileNotFoundError("Session not found.")
    meta = read_session_meta(session_dir)
    n = session_frame_count(session_dir)
    if not ordered_indices:
        raise ValueError("Select at least one frame.")
    if len(set(ordered_indices)) != len(ordered_indices):
        raise ValueError("Each selected frame must be unique.")
    for idx in ordered_indices:
        if idx < 0 or idx >= n:
            raise ValueError(f"Invalid frame index: {idx}")
    name = movie_name.strip() or str(meta.get("movie_name") or "look")
    folder = folder_slug.strip().strip("/") if folder_slug else _slug(name)
    out_dir = assets_root / "look_refs" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    # Continue numbering if folder already has refs
    existing = sorted(out_dir.glob("*.jpg"))
    start_n = len(existing) + 1
    paths: list[str] = []
    import shutil

    for i, src_idx in enumerate(ordered_indices):
        src = session_dir / f"raw_{src_idx}.jpg"
        if not src.is_file():
            raise FileNotFoundError(f"Missing frame {src_idx}")
        dest_name = f"{start_n + i:02d}.jpg"
        dest = out_dir / dest_name
        shutil.copy2(src, dest)
        paths.append(f"look_refs/{folder}/{dest_name}")
    out_meta = {
        "youtube_url": meta.get("youtube_url"),
        "movie_name": name,
        "session_id": session_id,
        "selected_indices": ordered_indices,
        "paths": paths,
        "folder": folder,
    }
    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    return out_meta
