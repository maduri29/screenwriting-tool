"""ffmpeg / ffprobe helpers for voice samples, clip audio, mixing and motion-cut assembly."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

TIMEOUT_S = 600
TARGET_W, TARGET_H, TARGET_FPS, TARGET_RATE = 1280, 720, 24, 48000
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"
# Duck the scene's own sound under dialogue so the actor's voice sits on top.
DUCK = "sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300"


class MediaError(RuntimeError):
    """ffmpeg/ffprobe failed or the media is unusable."""


Runner = Callable[..., subprocess.CompletedProcess]
_runner: Runner = subprocess.run


def set_runner(runner: Runner | None) -> None:
    """Tests inject a fake runner; None restores subprocess.run."""
    global _runner
    _runner = runner or subprocess.run


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"{name} is not installed.")
    return path


def run(args: list[str], *, timeout: int = TIMEOUT_S) -> subprocess.CompletedProcess:
    try:
        proc = _runner(args, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{Path(args[0]).name} timed out") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or b"")[-600:]
        tail_text = tail.decode("utf-8", "replace") if isinstance(tail, bytes) else str(tail)
        raise MediaError(f"{Path(args[0]).name} failed: {tail_text.strip()}")
    return proc


def ffmpeg(*args: str) -> subprocess.CompletedProcess:
    return run([_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *args])


def probe(path: Path) -> dict[str, Any]:
    proc = run([_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], timeout=60)
    out = proc.stdout.decode("utf-8", "replace") if isinstance(proc.stdout, bytes) else str(proc.stdout)
    try:
        return json.loads(out or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError("ffprobe returned unreadable output") from exc


def media_info(path: Path) -> dict[str, Any]:
    data = probe(path)
    streams = data.get("streams") or []
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    try:
        duration = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    return {
        "duration_s": duration,
        "has_audio": bool(audio),
        "has_video": bool(video),
        "audio_codec": (audio[0].get("codec_name") if audio else None),
        "channels": int(audio[0].get("channels") or 0) if audio else 0,
        "format": (data.get("format") or {}).get("format_name"),
    }


def normalize_voice_sample(src: Path, dest: Path) -> None:
    """Mono 44.1 kHz 192k MP3, metadata stripped (what ElevenLabs recommends for cloning)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg("-i", str(src), "-vn", "-map_metadata", "-1", "-ac", "1", "-ar", "44100", "-b:a", "192k", str(dest))


def extract_audio(video: Path, dest_wav: Path) -> None:
    ffmpeg("-i", str(video), "-vn", "-ac", "2", "-ar", str(TARGET_RATE), "-c:a", "pcm_s16le", str(dest_wav))


def to_wav(src: Path, dest_wav: Path) -> None:
    ffmpeg("-i", str(src), "-vn", "-ac", "1", "-ar", str(TARGET_RATE), "-c:a", "pcm_s16le", str(dest_wav))


def reference_audio(src: Path, dest: Path, *, min_s: float = 2.0, max_s: float = 30.0) -> None:
    """Speech clip within the video model's reference-audio limits (mp3, 2–30 s)."""
    ffmpeg("-i", str(src), "-vn", "-af", f"apad=whole_dur={min_s}", "-t", f"{max_s:.2f}",
           "-ac", "1", "-ar", "44100", "-b:a", "128k", "-map_metadata", "-1", str(dest))


def placeholder_speech(dest: Path, duration_s: float) -> None:
    """Offline stand-in for speech: a quiet tone of the estimated line length."""
    ffmpeg("-f", "lavfi", "-i", f"sine=frequency=220:sample_rate=44100:duration={max(0.5, duration_s):.2f}",
           "-af", "volume=0.5", "-ac", "1", "-b:a", "128k", str(dest))


DUCK_PRESETS = {
    "none": None,
    "light": "sidechaincompress=threshold=0.05:ratio=3:attack=20:release=400",
    "medium": DUCK,
    "strong": "sidechaincompress=threshold=0.02:ratio=20:attack=10:release=250",
    "mute": "mute",
}


def speech_spans(path: Path, *, noise_db: float = -35.0, min_silence_s: float = 0.25) -> list[tuple[float, float]]:
    """Non-silent stretches of an audio file, in seconds."""
    import re as _re

    duration = media_info(path)["duration_s"]
    proc = run([_bin("ffmpeg"), "-hide_banner", "-nostats", "-i", str(path),
                "-af", f"silencedetect=n={noise_db}dB:d={min_silence_s}", "-f", "null", "-"], timeout=120)
    log = proc.stderr.decode("utf-8", "replace") if isinstance(proc.stderr, bytes) else str(proc.stderr or "")
    silences: list[list[float]] = []
    for kind, value in _re.findall(r"silence_(start|end):\s*(-?[\d.]+)", log):
        t = min(duration, max(0.0, float(value)))
        if kind == "start":
            silences.append([t, duration])
        elif silences:
            silences[-1][1] = t
    spans, cursor = [], 0.0
    for start, end in silences:
        if start - cursor > 0.05:
            spans.append((round(cursor, 2), round(start, 2)))
        cursor = max(cursor, end)
    if duration - cursor > 0.05:
        spans.append((round(cursor, 2), round(duration, 2)))
    return spans


def mix_edit(video: Path, voice: Path | None, dest: Path, *, offset_s: float = 0.0, voice_gain_db: float = 0.0,
             bed_gain_db: float = 0.0, duck: str = "medium", mute_windows: list[tuple[float, float]] | None = None,
             has_bed: bool = True) -> None:
    """Clip sound plus an optional voice with editable timing, levels and ducking."""
    if voice is None:
        if has_bed:
            loudnorm_clip(video, dest)
        else:
            shutil.copyfile(video, dest)
        return
    delay_ms = max(0, int(round(offset_s * 1000)))
    voice_chain = f"[1:a]aresample={TARGET_RATE},volume={voice_gain_db:.1f}dB,adelay={delay_ms}|{delay_ms},apad"
    if not has_bed:
        graph = f"{voice_chain},{LOUDNORM}[a]"
    else:
        bed = f"[0:a]aresample={TARGET_RATE},volume={bed_gain_db:.1f}dB"
        preset = DUCK_PRESETS.get(duck, DUCK)
        if preset == "mute":
            windows = mute_windows or []
            expr = "+".join(f"between(t,{max(0.0, a - 0.08):.2f},{b + 0.15:.2f})" for a, b in windows) or "0"
            graph = (f"{voice_chain}[vmix];{bed},volume='if({expr},0,1)':eval=frame[bed];"
                     f"[bed][vmix]amix=inputs=2:normalize=0:duration=first,{LOUDNORM}[a]")
        elif preset is None:
            graph = f"{voice_chain}[vmix];{bed}[bed];[bed][vmix]amix=inputs=2:normalize=0:duration=first,{LOUDNORM}[a]"
        else:
            graph = (f"{voice_chain},asplit=2[vsc][vmix];{bed}[bed0];[bed0][vsc]{preset}[bed];"
                     f"[bed][vmix]amix=inputs=2:normalize=0:duration=first,{LOUDNORM}[a]")
    ffmpeg(
        "-i", str(video), "-i", str(voice), "-filter_complex", graph,
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(TARGET_RATE),
        "-shortest", str(dest),
    )


def loudnorm_clip(video: Path, dest: Path) -> None:
    ffmpeg("-i", str(video), "-map", "0:v", "-map", "0:a", "-c:v", "copy", "-af", LOUDNORM,
           "-c:a", "aac", "-b:a", "192k", "-ar", str(TARGET_RATE), str(dest))


def still_clip(image: Path, dest: Path, duration_s: float) -> None:
    """Silent still segment for beats without a motion clip (same format as normalized clips)."""
    ffmpeg(
        "-loop", "1", "-t", f"{duration_s:.2f}", "-i", str(image),
        "-f", "lavfi", "-t", f"{duration_s:.2f}", "-i", f"anullsrc=r={TARGET_RATE}:cl=stereo",
        "-vf", _fit_filter(), "-r", str(TARGET_FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", str(TARGET_RATE), "-shortest", str(dest),
    )


def _fit_filter() -> str:
    return (
        f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )


def normalize_clip(src: Path, dest: Path, *, subtitle_png: Path | None = None, subtitle_window: tuple[float, float] | None = None,
                   trim_in_s: float = 0.0, trim_out_s: float = 0.0) -> None:
    """1280x720 / 24 fps / 48 kHz stereo AAC, optionally trimmed and overlaying a subtitle image during a window.

    ``subtitle_window`` is in source-clip time; trimming shifts it onto the output.
    """
    info = media_info(src)
    keep = max(0.5, (info["duration_s"] or 0.0) - trim_in_s - trim_out_s) if (trim_in_s or trim_out_s) else None
    inputs = (["-ss", f"{trim_in_s:.2f}"] if trim_in_s else []) + (["-t", f"{keep:.2f}"] if keep else []) + ["-i", str(src)]
    if subtitle_window and trim_in_s:
        subtitle_window = (max(0.0, subtitle_window[0] - trim_in_s), max(0.0, subtitle_window[1] - trim_in_s))
    if not info["has_audio"]:
        inputs += ["-f", "lavfi", "-i", f"anullsrc=r={TARGET_RATE}:cl=stereo"]
    audio_map = "0:a" if info["has_audio"] else "1:a"
    vgraph = f"[0:v]{_fit_filter()},fps={TARGET_FPS}[v0]"
    vout = "[v0]"
    if subtitle_png is not None:
        idx = 2 if not info["has_audio"] else 1
        inputs += ["-i", str(subtitle_png)]
        start, end = subtitle_window or (0.0, info["duration_s"] or 999.0)
        vgraph += f";[v0][{idx}:v]overlay=0:0:enable='between(t,{start:.2f},{end:.2f})'[v1]"
        vout = "[v1]"
    ffmpeg(
        *inputs, "-filter_complex", vgraph, "-map", vout, "-map", audio_map,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-c:a", "aac", "-ac", "2", "-ar", str(TARGET_RATE), "-shortest", str(dest),
    )


def concat_clips(clips: list[Path], dest: Path) -> None:
    """Join already-normalized clips without re-encoding."""
    if not clips:
        raise MediaError("No clips to join.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    listing = dest.parent / f".{dest.stem}_concat.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips), encoding="utf-8")
    try:
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(dest))
    finally:
        listing.unlink(missing_ok=True)


def subtitle_image(dest: Path, speaker: str, text: str) -> None:
    """Transparent 1280x720 PNG with a lower-third: exact script text, never model-drawn."""
    from PIL import Image, ImageDraw

    from storyboard.prepro_video import _font

    img = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    body_font, label_font = _font(30), _font(22)
    words, lines, cur = text.split(), [], ""
    for word in words:
        trial = f"{cur} {word}".strip()
        if draw.textlength(trial, font=body_font) > TARGET_W - 200 and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    lines = lines[:3]
    line_h = 38
    box_h = 24 + (30 if speaker else 0) + line_h * len(lines) + 16
    top = TARGET_H - box_h - 36
    draw.rounded_rectangle((80, top, TARGET_W - 80, TARGET_H - 36), radius=10, fill=(20, 22, 26, 185))
    y = top + 14
    if speaker:
        draw.text((110, y), speaker.upper(), font=label_font, fill=(232, 196, 120, 255))
        y += 30
    for line in lines:
        draw.text((110, y), line, font=body_font, fill=(245, 245, 245, 255))
        y += line_h
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="PNG")
