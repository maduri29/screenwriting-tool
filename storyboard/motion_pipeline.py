"""One beat from approved still to finished clip: plate, voice, video, mix, receipt."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from storyboard import audio_mix, elevenlabs_client, motion_edit, motion_store
from storyboard.clean_plate import make_clean_plate
from storyboard.cost_audit import IMAGE_OUTPUT_ESTIMATES, audit_scope, elevenlabs_char_rate, record_call
from storyboard.execution_dump import begin_stage
from storyboard.generation_policy import atomic_json, sha256_text, still_has_drawn_dialogue, utc_now
from storyboard.offline_mode import offline_mode
from storyboard.prepro_store import assets_dir, read_bundle
from storyboard.video_prompt_compiler import (
    clip_duration,
    compile_video_prompt,
    estimate_speech_seconds,
    select_audio_mode,
)
from storyboard.video_providers import (
    VideoProvider,
    VideoProviderError,
    VideoRequest,
    get_video_provider,
    safety_identifier,
    usd_per_second,
)
from storyboard.voice_registry import speak, usable_voice_id, voice_for_speaker

_sleep: Callable[[float], None] = time.sleep


class MotionError(RuntimeError):
    """A beat could not be rendered; the message is shown in the UI."""


class MotionCancelled(RuntimeError):
    pass


def _poll_interval() -> float:
    return max(1.0, float(os.environ.get("PREPRO_MOTION_POLL_S") or 5))


def _timeout() -> float:
    return max(60.0, float(os.environ.get("PREPRO_MOTION_TIMEOUT_S") or 1800))


def _shot(bundle: dict[str, Any], shot_id: str) -> dict[str, Any]:
    for shot in (bundle.get("shot_plan") or {}).get("shots") or []:
        if shot.get("id") == shot_id:
            return shot
    raise MotionError(f"Unknown beat {shot_id}.")


def approved_still(project_id: str, shot_id: str) -> Path | None:
    from storyboard.image_providers import is_stub_image_path

    path = assets_dir(project_id) / "shots" / shot_id / "selected.png"
    if path.is_file() and not is_stub_image_path(path):
        return path
    return None


def video_dir(project_id: str, shot_id: str) -> Path:
    return assets_dir(project_id) / "shots" / shot_id / "video"


def _rel(project_id: str, path: Path) -> str:
    return path.resolve().relative_to(assets_dir(project_id).resolve()).as_posix()


def asset_url(project_id: str, rel: str | None) -> str | None:
    return f"/api/prepro/asset?project_id={project_id}&path={rel}" if rel else None


def _speaker_assets(bundle: dict[str, Any], shot: dict[str, Any]) -> list[str]:
    """Authorised ModelArk portrait assets for everyone on screen in this beat."""
    from storyboard.codex_prompt_compiler import resolve_active_character_ids

    ids = set(resolve_active_character_ids(bundle, shot))
    out: list[str] = []
    for c in (bundle.get("bible") or {}).get("characters") or []:
        if c.get("id") in ids:
            out.extend(str(a) for a in ((c.get("seedance_assets") or {}).get("face") or []) if a)
    return out[:8]


def plan_beat(bundle: dict[str, Any], shot: dict[str, Any], settings: dict[str, Any], override: str | None = None) -> dict[str, Any]:
    mode, reason = select_audio_mode(bundle, shot, settings, override)
    cid, voice = voice_for_speaker(bundle, shot.get("speaker") or "")
    duration = clip_duration(shot, mode)
    return {
        "beat_id": shot["id"],
        "sequence_id": shot.get("sequence_id"),
        "audio_mode": mode,
        "audio_reason": reason,
        "duration_s": duration,
        "speaker_id": cid,
        "voice_ready": bool(usable_voice_id(voice)),
        "clean_plate": still_has_drawn_dialogue(bundle, shot),
        "dialogue_chars": len(shot.get("dialogue") or ""),
    }


def estimate(project_id: str, beat_ids: list[str]) -> dict[str, Any]:
    bundle = read_bundle(project_id)
    settings = motion_store.settings(project_id)
    resolution = settings.get("resolution") or "720p"
    rows, missing, no_voice = [], [], set()
    for sid in beat_ids:
        shot = _shot(bundle, sid)
        if not approved_still(project_id, sid):
            missing.append(sid)
            continue
        override = motion_store.shot_record(project_id, sid).get("audio_mode_override")
        row = plan_beat(bundle, shot, settings, override)
        rows.append(row)
        if shot.get("dialogue") and not row["voice_ready"] and shot.get("speaker"):
            no_voice.add(shot["speaker"])
    seconds = sum(r["duration_s"] for r in rows)
    voice_chars = 0
    for r in rows:
        if r["audio_mode"] in ("overlay", "lipsync"):
            voice_chars += r["dialogue_chars"]
        elif r["audio_mode"] == "swap":
            voice_chars += 2 * int(r["duration_s"] / 60 * elevenlabs_client.STS_CHARS_PER_MINUTE) + 2
    char_rate, _exact = elevenlabs_char_rate()
    plate_each = 0.0 if offline_mode() else float(((IMAGE_OUTPUT_ESTIMATES.get("gpt-image-1") or {}).get("high") or {}).get("1536x1024") or 0.25)
    plates = sum(1 for r in rows if r["clean_plate"])
    video_usd = 0.0 if offline_mode() else seconds * usd_per_second(resolution)
    voice_usd = 0.0 if offline_mode() else voice_chars * char_rate / 1000
    return {
        "beats": rows,
        "missing_stills": missing,
        "speakers_without_voice": sorted(no_voice),
        "totals": {
            "beats": len(rows),
            "seconds": seconds,
            "video_usd": round(video_usd, 2),
            "voice_characters": voice_chars,
            "voice_usd": round(voice_usd, 2),
            "clean_plates": plates,
            "clean_plate_usd": round(plates * plate_each, 2),
            "estimated_usd": round(video_usd + voice_usd + plates * plate_each, 2),
            "resolution": resolution,
            "offline": offline_mode(),
        },
    }


def _wait(provider: VideoProvider, task_id: str, should_cancel: Callable[[], bool]):
    deadline = time.monotonic() + _timeout()
    while True:
        task = provider.poll(task_id)
        if task.done:
            return task
        if should_cancel():
            cancel = getattr(provider, "cancel", None)
            if callable(cancel):
                cancel(task_id)
            raise MotionCancelled("cancelled")
        if time.monotonic() > deadline:
            raise MotionError(f"Video task {task_id} did not finish in time.")
        _sleep(_poll_interval())


def _speech_text_hash(voice_id: str, text: str, language: str) -> str:
    return sha256_text(f"{voice_id}|{language}|{text}")


def _overlay_speech(project_id: str, work: Path, voice: dict[str, Any], text: str, language: str) -> tuple[Path, float]:
    """Text-to-speech for the line, reused when voice, language and text are unchanged."""
    dest, meta = work.parent / "speech.mp3", work.parent / "speech.json"
    key = _speech_text_hash(str(voice.get("elevenlabs_voice_id") or ""), text, language)
    if dest.is_file() and meta.is_file():
        try:
            saved = json.loads(meta.read_text(encoding="utf-8"))
            if saved.get("hash") == key:
                return dest, float(saved["duration_s"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass
    with audit_scope(operation="motion_voice_tts"):
        duration = speak(project_id, voice, text, dest, language_code=language)
    atomic_json(meta, {"hash": key, "duration_s": duration})
    return dest, duration


def _swap_voice(raw: Path, work: Path, voice: dict[str, Any], shot: dict[str, Any]) -> Path:
    """Seedance's own speech, isolated and converted to the character's voice."""
    info = audio_mix.media_info(raw)
    converted = work / "converted.mp3"
    vid = usable_voice_id(voice) or ""
    if offline_mode() or vid.startswith("offline-"):
        audio_mix.placeholder_speech(converted, estimate_speech_seconds(shot.get("dialogue") or ""))
        return converted
    mix_wav, stem_wav = work / "clip_audio.wav", work / "speech_stem.wav"
    audio_mix.extract_audio(raw, mix_wav)
    with audit_scope(operation="motion_voice_isolation"):
        isolated = elevenlabs_client.isolate(mix_wav.read_bytes(), duration_s=info["duration_s"])
    (work / "speech_stem.mp3").write_bytes(isolated)
    audio_mix.to_wav(work / "speech_stem.mp3", stem_wav)
    with audit_scope(operation="motion_voice_swap"):
        converted.write_bytes(elevenlabs_client.speech_to_speech(stem_wav.read_bytes(), vid, duration_s=info["duration_s"]))
    return converted


def render_beat(
    project_id: str,
    shot_id: str,
    *,
    override: str | None = None,
    notes: str = "",
    auto_approve: bool = False,
    should_cancel: Callable[[], bool] = lambda: False,
    provider: VideoProvider | None = None,
) -> dict[str, Any]:
    bundle = read_bundle(project_id)
    shot = _shot(bundle, shot_id)
    still = approved_still(project_id, shot_id)
    if not still:
        raise MotionError(f"{shot_id} has no approved still yet.")
    settings = motion_store.settings(project_id)
    previous = motion_store.shot_record(project_id, shot_id)
    override = override or previous.get("audio_mode_override")
    plan = plan_beat(bundle, shot, settings, override)
    mode = plan["audio_mode"]
    language = str(settings.get("dialogue_language") or "en")
    _cid, voice = voice_for_speaker(bundle, shot.get("speaker") or "")
    provider = provider or get_video_provider()
    out_dir = video_dir(project_id, shot_id)
    resuming = previous.get("status") == "rendering" and previous.get("task_id") and previous.get("provider") == provider.id
    attempt = int(previous.get("attempt") or 0) if resuming else len(list(out_dir.glob("attempt_*.mp4"))) + 1
    work = out_dir / f"work_{attempt:02d}"
    work.mkdir(parents=True, exist_ok=True)
    stage = begin_stage(project_id, "motion", meta={"beat_id": shot_id, "attempt": attempt})
    receipt: dict[str, Any] = {"beat_id": shot_id, "attempt": attempt, "plan": plan, "started_at": utc_now(), "provider": provider.id,
                               "model": getattr(provider, "model", provider.id), "steps": []}
    motion_store.update_shot(project_id, shot_id, status="plating", attempt=attempt, audio_mode=mode, audio_reason=plan["audio_reason"],
                             error=None, notes=notes or previous.get("notes") or "")
    try:
        first_frame, plate_meta = still, {"method": "none"}
        if plan["clean_plate"]:
            with audit_scope(operation="motion_clean_plate"):
                first_frame, plate_meta = make_clean_plate(project_id, shot_id, still)
        receipt["clean_plate"] = plate_meta

        tts_path, tts_seconds = None, None
        if mode in ("overlay", "lipsync"):
            motion_store.update_shot(project_id, shot_id, status="voicing")
            tts_path, tts_seconds = _overlay_speech(project_id, work, voice, shot.get("dialogue") or "", language)
            receipt["steps"].append({"step": "tts", "duration_s": round(tts_seconds, 2)})
        reference_audio, face_assets = b"", []
        if mode == "lipsync" and tts_path is not None:
            ref = work / "reference_audio.mp3"
            audio_mix.reference_audio(tts_path, ref)
            reference_audio, face_assets = ref.read_bytes(), _speaker_assets(bundle, shot)
        duration = clip_duration(shot, mode, tts_seconds)
        compiled = compile_video_prompt(bundle, shot, mode, duration, settings=settings, notes=notes or previous.get("notes") or "",
                                        reference_faces=len(face_assets))
        prompt_hash = sha256_text(json.dumps({"p": compiled["prompt"], "d": duration, "img": plate_meta.get("source_sha256"),
                                              "r": settings.get("resolution"), "a": hashlib.sha256(reference_audio).hexdigest() if reference_audio else None},
                                             sort_keys=True))
        receipt["prompt"] = compiled["prompt"]
        receipt["duration_s"] = duration
        stage.input(shot=shot, plan=plan, prompt=compiled, settings=settings, clean_plate=plate_meta)
        if should_cancel():
            raise MotionCancelled("cancelled")

        request = VideoRequest(prompt=compiled["prompt"], first_frame=first_frame.read_bytes(), duration_s=duration,
                               generate_audio=True, resolution=str(settings.get("resolution") or "720p"),
                               safety_identifier=safety_identifier(project_id))
        if mode == "lipsync":
            request.mode, request.reference_assets, request.reference_audio = "reference", face_assets, reference_audio
        task_id = previous.get("task_id") if resuming and previous.get("prompt_hash") == prompt_hash else None
        with audit_scope(operation="motion_video"):
            if not task_id:
                try:
                    task_id = provider.submit(request)
                except VideoProviderError as exc:
                    assets = _speaker_assets(bundle, shot)
                    if not (exc.moderation and assets and request.mode == "first_frame"):
                        raise
                    request.mode, request.reference_assets = "reference", assets
                    receipt["steps"].append({"step": "reference_mode_fallback", "reason": str(exc)[:300]})
                    task_id = provider.submit(request)
            motion_store.update_shot(project_id, shot_id, status="rendering", task_id=task_id, provider=provider.id,
                                     prompt_hash=prompt_hash, request_mode=request.mode, duration_s=duration)
            task = _wait(provider, task_id, should_cancel)
            if provider.id != "offline":
                record_call(provider=provider.id, endpoint="contents.generations.tasks", model=getattr(provider, "model", provider.id),
                            status="completed" if task.status == "succeeded" else "error", usage=task.usage,
                            request={"duration": duration, "resolution": request.resolution, "mode": request.mode},
                            error=None if task.status == "succeeded" else f"{task.error_code}: {task.error_message}", request_id=task_id)
        if task.status != "succeeded":
            raise MotionError(f"Video task {task.status}: {task.error_message or task.error_code or 'no detail'}")
        receipt["task"] = {"id": task_id, "status": task.status, "usage": task.usage, "mode": request.mode}

        raw = work / "raw.mp4"
        raw.write_bytes(provider.download(task))
        motion_store.update_shot(project_id, shot_id, status="mixing")
        final = out_dir / f"attempt_{attempt}.mp4"
        voice_file = None
        if mode == "swap":
            voice_file = work / "voice.mp3"
            shutil.copyfile(_swap_voice(raw, work, voice, shot), voice_file)
        elif mode == "overlay" and tts_path is not None:
            voice_file = work / "voice.mp3"
            shutil.copyfile(tts_path, voice_file)
        edit = motion_edit.effective_edit(motion_store.shot_record(project_id, shot_id))
        facts = motion_edit.mix_take(raw, voice_file, final, mode, edit)
        receipt["steps"].append({"step": "mix", "mode": mode, "edit": edit})
        receipt["finished_at"] = utc_now()
        receipt["output"] = _rel(project_id, final)
        atomic_json(out_dir / "receipts" / f"attempt_{attempt:02d}.json", receipt)
        record = motion_store.update_shot(project_id, shot_id, status="ready", clip_path=_rel(project_id, final), task_id=None,
                                          error=None, mixed_with=edit, **facts)
        if auto_approve:
            record = approve(project_id, shot_id, record["clip_path"])
        stage.output(record=record, receipt=receipt)
        return record
    except MotionCancelled:
        motion_store.update_shot(project_id, shot_id, status="cancelled", task_id=None)
        raise
    except Exception as exc:
        message = str(exc)[:500]
        receipt.update(error=message, finished_at=utc_now())
        atomic_json(out_dir / "receipts" / f"attempt_{attempt:02d}.json", receipt)
        motion_store.update_shot(project_id, shot_id, status="failed", error=message, task_id=None)
        stage.output(error=message, receipt=receipt)
        raise


def approve(project_id: str, shot_id: str, clip_path: str | None = None) -> dict[str, Any]:
    record = motion_store.shot_record(project_id, shot_id)
    rel = (clip_path or record.get("clip_path") or "").replace("\\", "/")
    if not re.fullmatch(rf"shots/{re.escape(shot_id)}/video/attempt_\d+\.mp4", rel):
        raise MotionError("Invalid clip path.")
    src = assets_dir(project_id) / rel
    if not src.is_file():
        raise MotionError("Clip not found.")
    dest = video_dir(project_id, shot_id) / "selected.mp4"
    shutil.copyfile(src, dest)
    return motion_store.update_shot(project_id, shot_id, status="approved", approved_path=_rel(project_id, dest), approved_from=rel)


def assemble_motion(project_id: str, sequence_id: str | None = None, *, subtitles: bool | None = None) -> dict[str, Any]:
    """Join clips in beat order: approved clip, else latest ready clip, else the still."""
    bundle = read_bundle(project_id)
    data = motion_store.read_motion(project_id)
    use_subs = data["settings"].get("subtitles", True) if subtitles is None else subtitles
    shots = (bundle.get("shot_plan") or {}).get("shots") or []
    if sequence_id:
        shots = [s for s in shots if s.get("sequence_id") == sequence_id]
    safe_seq = re.sub(r"[^a-zA-Z0-9_-]+", "-", sequence_id)[:80] if sequence_id else "full"
    parts_dir = assets_dir(project_id) / "frames" / "motion_parts" / safe_seq
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    plan: list[dict[str, Any]] = []
    for shot in shots:
        sid = shot["id"]
        rec = data["by_shot"].get(sid) or {}
        clip = None
        for rel in (rec.get("approved_path"), rec.get("clip_path") if rec.get("status") in ("ready", "approved") else None):
            if rel and (assets_dir(project_id) / rel).is_file():
                clip = assets_dir(project_id) / rel
                break
        out = parts_dir / f"{sid}.mp4"
        if clip is not None:
            sub_png = None
            window = None
            edit = motion_edit.effective_edit(rec)
            dur = audio_mix.media_info(clip)["duration_s"]
            trim_in = min(float(edit["trim_in_s"]), max(0.0, dur - 0.5))
            trim_out = min(float(edit["trim_out_s"]), max(0.0, dur - trim_in - 0.5))
            if use_subs and (shot.get("dialogue") or "").strip():
                window = motion_edit.subtitle_window(rec, dur)
                if window:
                    sub_png = parts_dir / f"{sid}_sub.png"
                    audio_mix.subtitle_image(sub_png, shot.get("speaker") or "", shot["dialogue"])
            audio_mix.normalize_clip(clip, out, subtitle_png=sub_png, subtitle_window=window, trim_in_s=trim_in, trim_out_s=trim_out)
            plan.append({"beat_id": sid, "source": _rel(project_id, clip), "kind": "clip", "subtitles": bool(sub_png),
                         "trim": [trim_in, trim_out], "subtitle_window": list(window) if window else None})
        else:
            still = approved_still(project_id, sid)
            if not still:
                continue
            audio_mix.still_clip(still, out, float(shot.get("duration_s") or 3.5))
            plan.append({"beat_id": sid, "source": _rel(project_id, still), "kind": "still"})
        parts.append(out)
    if not parts:
        raise MotionError("Nothing to assemble yet: approve stills or clips first.")
    rel = f"exports/motion/{safe_seq}.mp4"
    audio_mix.concat_clips(parts, assets_dir(project_id) / rel)
    stage = begin_stage(project_id, "assemble_motion")
    stage.input(sequence_id=sequence_id, subtitles=use_subs)
    stage.output(plan=plan, video=rel)
    return {"video": rel, "url": asset_url(project_id, rel), "parts": plan,
            "clips": sum(1 for p in plan if p["kind"] == "clip"), "stills": sum(1 for p in plan if p["kind"] == "still")}


def public_records(project_id: str) -> dict[str, Any]:
    data = motion_store.read_motion(project_id)
    rows = {}
    for sid, rec in data["by_shot"].items():
        row = dict(rec)
        row["clip_url"] = asset_url(project_id, rec.get("clip_path"))
        row["approved_url"] = asset_url(project_id, rec.get("approved_path"))
        attempts = sorted(video_dir(project_id, sid).glob("attempt_*.mp4")) if re.fullmatch(r"[A-Za-z0-9_-]+", sid) else []
        row["attempts"] = [{"path": _rel(project_id, p), "url": asset_url(project_id, _rel(project_id, p))} for p in attempts]
        rows[sid] = row
    return {"settings": data["settings"], "by_shot": rows}
