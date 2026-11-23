"""Compose script+image frames and stitch MP4 with ffmpeg (no LLM)."""
from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont


def _font(size: int = 22) -> ImageFont.ImageFont:
    candidates = [
        Path(__file__).resolve().parents[1] / "writing" / "fonts" / "CourierPrime-Regular.ttf",
        Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def apply_lut(im: Image.Image, lut: dict[str, Any] | None) -> Image.Image:
    """Apply a playbook LUT (RGB gain/lift + contrast/sat/brightness). No LLM."""
    if not lut or lut.get("id") in (None, "none"):
        return im
    out = im.convert("RGB")
    contrast = float(lut.get("contrast") or 1.0)
    saturation = float(lut.get("saturation") or 1.0)
    brightness = float(lut.get("brightness") or 1.0)
    if abs(brightness - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if abs(contrast - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if abs(saturation - 1.0) > 1e-3:
        out = ImageEnhance.Color(out).enhance(saturation)

    gain = list(lut.get("rgb_gain") or [1.0, 1.0, 1.0])
    lift = list(lut.get("rgb_lift") or [0, 0, 0])
    warmth = float(lut.get("warmth") or 0.0)
    if warmth:
        gain[0] = float(gain[0]) * (1.0 + warmth * 0.35)
        gain[2] = float(gain[2]) * (1.0 - warmth * 0.35)

    if gain == [1.0, 1.0, 1.0] and lift == [0, 0, 0]:
        return out

    bands = out.split()
    adjusted = []
    for i, band in enumerate(bands):
        g = float(gain[i] if i < len(gain) else 1.0)
        lf = float(lift[i] if i < len(lift) else 0.0)
        if abs(g - 1.0) < 1e-6 and abs(lf) < 1e-6:
            adjusted.append(band)
            continue
        lut_table = [max(0, min(255, int(round(v * g + lf)))) for v in range(256)]
        adjusted.append(band.point(lut_table))
    return Image.merge("RGB", adjusted)


def compose_frame(
    image_path: Path,
    script_lines: list[str],
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    image_height: int = 420,
    lut: dict[str, Any] | None = None,
) -> Path:
    canvas = Image.new("RGB", (width, height), (12, 14, 18))
    if not any(str(line).strip() for line in script_lines):
        image_height = height
    with Image.open(image_path) as im:
        im = apply_lut(im.convert("RGB"), lut)
        im.thumbnail((width, image_height))
        x = (width - im.width) // 2
        y = (image_height - im.height) // 2
        canvas.paste(im, (x, max(0, y)))
    draw = ImageDraw.Draw(canvas)
    font = _font(20)
    text_top = image_height + 24
    y = text_top
    for raw in script_lines:
        for line in textwrap.wrap(raw, width=72) or [""]:
            draw.text((48, y), line, fill=(230, 232, 238), font=font)
            y += 26
            if y > height - 24:
                break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def stitch_frames(
    frame_paths: list[Path],
    out_mp4: Path,
    durations: list[float],
    *,
    fps: int = 24,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    if not frame_paths:
        raise ValueError("No frames to stitch")
    work = out_mp4.parent / "_concat_work"
    work.mkdir(parents=True, exist_ok=True)
    list_file = work / "list.txt"
    lines = []
    for path, dur in zip(frame_paths, durations):
        # ffmpeg concat demuxer
        lines.append(f"file '{path.resolve()}'")
        lines.append(f"duration {max(0.5, float(dur))}")
    lines.append(f"file '{frame_paths[-1].resolve()}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-vf",
        f"fps={fps},format=yuv420p",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(r.stderr or r.stdout or "ffmpeg failed")
    return out_mp4
