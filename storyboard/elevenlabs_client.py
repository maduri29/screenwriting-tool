"""ElevenLabs voice APIs: instant voice clones, designed voices, speech, voice changer, isolation.

Keys come from ``ELEVENLABS_API_KEY`` only. Every call is refused while offline and is
recorded in the project's cost ledger (characters billed, or audio minutes converted to
the provider's 1,000-characters-per-minute rate for speech-to-speech).
"""
from __future__ import annotations

import base64
import os
from typing import Any

from storyboard import http_client
from storyboard.cost_audit import record_call
from storyboard.http_client import FilePart, HttpError
from storyboard.offline_mode import require_online

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_TTS_MODEL = "eleven_v3"
DEFAULT_STS_MODEL = "eleven_multilingual_sts_v2"
DEFAULT_DESIGN_MODEL = "eleven_ttv_v3"
STS_CHARS_PER_MINUTE = 1000


class ElevenLabsError(RuntimeError):
    """Provider call failed or is not configured."""


def _base_url() -> str:
    return (os.environ.get("ELEVENLABS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def _key() -> str:
    key = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    if not key:
        raise ElevenLabsError("ELEVENLABS_API_KEY is not set.")
    return key


def available() -> bool:
    from storyboard.offline_mode import offline_mode

    return bool((os.environ.get("ELEVENLABS_API_KEY") or "").strip()) and not offline_mode()


def tts_model() -> str:
    return (os.environ.get("ELEVENLABS_TTS_MODEL") or DEFAULT_TTS_MODEL).strip()


def sts_model() -> str:
    return (os.environ.get("ELEVENLABS_STS_MODEL") or DEFAULT_STS_MODEL).strip()


def _headers() -> dict[str, str]:
    return {"xi-api-key": _key()}


def _error_text(exc: HttpError) -> str:
    detail = exc.json().get("detail")
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("status") or exc)
    return str(detail or exc)


def _call(endpoint: str, model: str, fn, *, usage: dict[str, Any] | None = None, request: dict[str, Any] | None = None):
    require_online(f"ElevenLabs {endpoint}")
    try:
        result = fn()
    except HttpError as exc:
        message = _error_text(exc)
        record_call(provider="elevenlabs", endpoint=endpoint, model=model, status="error", usage=usage or {}, request=request, error=message)
        raise ElevenLabsError(f"ElevenLabs {endpoint} failed: {message}") from None
    record_call(provider="elevenlabs", endpoint=endpoint, model=model, status="completed", usage=usage or {}, request=request)
    return result


def create_ivc(name: str, samples: list[tuple[str, bytes]], *, description: str = "", remove_background_noise: bool = False) -> dict[str, Any]:
    """Instant Voice Clone from consented samples; returns voice_id and requires_verification."""
    if not samples:
        raise ElevenLabsError("At least one voice sample is required.")
    files = [FilePart("files", filename, "audio/mpeg", data) for filename, data in samples]
    fields = {"name": name[:100], "description": description[:500] or None, "remove_background_noise": remove_background_noise}

    def run():
        return http_client.request_multipart(f"{_base_url()}/v1/voices/add", fields=fields, files=files, headers=_headers()).json()

    data = _call("voices.add", "ivc", run, request={"name": name, "samples": len(samples)})
    if not data.get("voice_id"):
        raise ElevenLabsError("ElevenLabs did not return a voice_id.")
    return {"voice_id": data["voice_id"], "requires_verification": bool(data.get("requires_verification"))}


def delete_voice(voice_id: str) -> None:
    """Delete a cloned or designed voice; a voice that is already gone counts as deleted."""
    def run():
        try:
            return http_client.send("DELETE", f"{_base_url()}/v1/voices/{voice_id}", headers=_headers())
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise

    _call("voices.delete", "ivc", run, request={"voice_id": voice_id})


def get_voice(voice_id: str) -> dict[str, Any]:
    require_online("ElevenLabs voices.get")
    try:
        return http_client.request_json("GET", f"{_base_url()}/v1/voices/{voice_id}", headers=_headers())
    except HttpError as exc:
        raise ElevenLabsError(f"ElevenLabs voice lookup failed: {_error_text(exc)}") from None


def list_stock_voices() -> list[dict[str, Any]]:
    require_online("ElevenLabs voices.list")
    try:
        data = http_client.request_json("GET", f"{_base_url()}/v1/voices", headers=_headers())
    except HttpError as exc:
        raise ElevenLabsError(f"ElevenLabs voice list failed: {_error_text(exc)}") from None
    voices = []
    for v in data.get("voices") or []:
        if not v.get("voice_id") or v.get("category") == "cloned":
            continue
        preview = str(v.get("preview_url") or "")
        voices.append({
            "voice_id": v.get("voice_id"), "name": v.get("name"), "category": v.get("category"),
            "labels": v.get("labels") or {}, "preview_url": preview if preview.startswith("https://") else "",
        })
    return sorted(voices, key=lambda row: str(row.get("name") or "").lower())


def tts(text: str, voice_id: str, *, model_id: str | None = None, language_code: str | None = None,
        voice_settings: dict[str, Any] | None = None, output_format: str = "mp3_44100_128") -> bytes:
    model = model_id or tts_model()
    payload: dict[str, Any] = {"text": text, "model_id": model}
    if language_code:
        payload["language_code"] = language_code
    if voice_settings:
        payload["voice_settings"] = voice_settings
    url = f"{_base_url()}/v1/text-to-speech/{voice_id}?output_format={output_format}"

    def run():
        import json

        return http_client.send("POST", url, headers={**_headers(), "Content-Type": "application/json", "Accept": "audio/mpeg"},
                                body=json.dumps(payload).encode("utf-8")).body

    return _call("text-to-speech", model, run, usage={"characters": len(text)}, request={"voice_id": voice_id, "language_code": language_code, "characters": len(text)})


def speech_to_speech(audio: bytes, voice_id: str, *, duration_s: float, model_id: str | None = None,
                     remove_background_noise: bool = False, output_format: str = "mp3_44100_128") -> bytes:
    model = model_id or sts_model()
    url = f"{_base_url()}/v1/speech-to-speech/{voice_id}?output_format={output_format}"
    fields = {"model_id": model, "remove_background_noise": remove_background_noise}
    chars = max(1, int(round(duration_s / 60.0 * STS_CHARS_PER_MINUTE)))

    def run():
        return http_client.request_multipart(url, fields=fields, files=[FilePart("audio", "speech.wav", "audio/wav", audio)], headers=_headers()).body

    return _call("speech-to-speech", model, run, usage={"characters": chars, "audio_seconds": round(duration_s, 2)}, request={"voice_id": voice_id})


def isolate(audio: bytes, *, duration_s: float) -> bytes:
    """Speech-only stem of a mixed track (used before the voice changer)."""
    chars = max(1, int(round(duration_s / 60.0 * STS_CHARS_PER_MINUTE)))

    def run():
        return http_client.request_multipart(f"{_base_url()}/v1/audio-isolation", fields={}, files=[FilePart("audio", "mix.wav", "audio/wav", audio)], headers=_headers()).body

    return _call("audio-isolation", "audio_isolation", run, usage={"characters": chars, "audio_seconds": round(duration_s, 2)})


def design_voice(name: str, description: str, sample_text: str) -> dict[str, Any]:
    """Text-to-voice: generate previews from a description, then save the first as a voice."""
    model = (os.environ.get("ELEVENLABS_DESIGN_MODEL") or DEFAULT_DESIGN_MODEL).strip()
    payload = {"voice_description": description[:1000], "model_id": model, "text": sample_text[:1000] or None}
    payload = {k: v for k, v in payload.items() if v}

    def preview():
        return http_client.request_json("POST", f"{_base_url()}/v1/text-to-voice/design", headers=_headers(), payload=payload)

    data = _call("text-to-voice.design", model, preview, usage={"characters": len(sample_text or "")}, request={"description_chars": len(description)})
    previews = data.get("previews") or []
    if not previews or not previews[0].get("generated_voice_id"):
        raise ElevenLabsError("ElevenLabs returned no voice previews.")
    first = previews[0]

    def save():
        return http_client.request_json("POST", f"{_base_url()}/v1/text-to-voice", headers=_headers(), payload={
            "voice_name": name[:100], "voice_description": description[:1000], "generated_voice_id": first["generated_voice_id"],
        })

    saved = _call("text-to-voice.create", model, save, request={"name": name})
    if not saved.get("voice_id"):
        raise ElevenLabsError("ElevenLabs did not return a voice_id for the designed voice.")
    preview_audio = first.get("audio_base_64") or first.get("audio_base64") or ""
    return {"voice_id": saved["voice_id"], "preview_mp3": base64.b64decode(preview_audio) if preview_audio else b""}
