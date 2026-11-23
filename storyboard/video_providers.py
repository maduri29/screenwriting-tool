"""Image-to-video providers: Seedance 2.5 on BytePlus ModelArk, and an offline renderer.

ModelArk tasks are asynchronous (submit, poll, download). Images go up as data URLs so
project assets never need to be public. Raw real-person images can be refused by the
provider's moderation; ``reference`` mode instead sends the clean plate plus authorised
``asset://`` portraits registered in the BytePlus console.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import tempfile
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from storyboard import http_client
from storyboard.cost_audit import record_call
from storyboard.http_client import HttpError
from storyboard.offline_mode import offline_mode, require_online

DEFAULT_ARK_BASE = "https://ark.ap-southeast.bytepluses.com/api/v3"
DEFAULT_SEEDANCE_MODEL = "dreamina-seedance-2-5-260628"
TERMINAL_OK = {"succeeded"}
TERMINAL_FAIL = {"failed", "cancelled", "expired"}


class VideoProviderError(RuntimeError):
    def __init__(self, message: str, *, code: str = "", moderation: bool = False):
        super().__init__(message)
        self.code = code
        self.moderation = moderation


@dataclass
class VideoRequest:
    prompt: str
    first_frame: bytes
    duration_s: int
    generate_audio: bool = True
    resolution: str = "720p"
    mode: str = "first_frame"
    reference_assets: list[str] = field(default_factory=list)
    reference_audio: bytes = b""
    seed: int | None = None
    safety_identifier: str = ""


@dataclass
class VideoTask:
    task_id: str
    status: str
    video_url: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    error_message: str = ""

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_OK | TERMINAL_FAIL


class VideoProvider(ABC):
    id: str
    model: str

    @abstractmethod
    def submit(self, req: VideoRequest) -> str: ...

    @abstractmethod
    def poll(self, task_id: str) -> VideoTask: ...

    @abstractmethod
    def download(self, task: VideoTask) -> bytes: ...


def _jpeg_data_url(image: bytes, max_side: int = 2048) -> str:
    from PIL import Image

    img = Image.open(io.BytesIO(image)).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def is_moderation_error(code: str, message: str) -> bool:
    from storyboard.video_prompt_compiler import motion_rules

    blob = f"{code} {message}".lower().replace(" ", "")
    return any(m in blob for m in motion_rules().get("moderation_error_markers") or [])


def safety_identifier(project_id: str) -> str:
    return hashlib.sha256(f"scriptbox:{project_id}".encode()).hexdigest()[:32]


class SeedanceArkProvider(VideoProvider):
    id = "seedance"

    def __init__(self) -> None:
        self.base = (os.environ.get("ARK_BASE_URL") or DEFAULT_ARK_BASE).rstrip("/")
        self.model = (os.environ.get("SEEDANCE_MODEL") or DEFAULT_SEEDANCE_MODEL).strip()

    @staticmethod
    def _headers() -> dict[str, str]:
        key = (os.environ.get("ARK_API_KEY") or "").strip()
        if not key:
            raise VideoProviderError("ARK_API_KEY is not set.")
        return {"Authorization": f"Bearer {key}"}

    def payload(self, req: VideoRequest) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": req.prompt}]
        if req.mode == "reference":
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(req.first_frame)}, "role": "reference_image"})
            for asset in req.reference_assets:
                content.append({"type": "image_url", "image_url": {"url": f"asset://{asset}"}, "role": "reference_image"})
            if req.reference_audio:
                audio_url = "data:audio/mp3;base64," + base64.b64encode(req.reference_audio).decode("ascii")
                content.append({"type": "audio_url", "audio_url": {"url": audio_url}, "role": "reference_audio"})
            ratio = "16:9"
        else:
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(req.first_frame)}, "role": "first_frame"})
            ratio = "adaptive"
        body: dict[str, Any] = {
            "model": self.model,
            "content": content,
            "generate_audio": bool(req.generate_audio),
            "resolution": req.resolution,
            "ratio": ratio,
            "duration": int(req.duration_s),
            "watermark": False,
        }
        if req.seed is not None:
            body["seed"] = int(req.seed)
        return body

    def submit(self, req: VideoRequest) -> str:
        require_online("Seedance video generation")
        try:
            data = http_client.request_json("POST", f"{self.base}/contents/generations/tasks", headers=self._headers(), payload=self.payload(req), timeout=120)
        except HttpError as exc:
            err = exc.json().get("error") or {}
            code, message = str(err.get("code") or exc.status), str(err.get("message") or exc)
            record_call(provider="seedance", endpoint="contents.generations.tasks", model=self.model, status="error",
                        request={"duration": req.duration_s, "resolution": req.resolution, "mode": req.mode}, error=f"{code}: {message}")
            raise VideoProviderError(f"Seedance rejected the task: {message}", code=code, moderation=is_moderation_error(code, message)) from None
        task_id = str(data.get("id") or "")
        if not task_id:
            raise VideoProviderError("Seedance returned no task id.")
        return task_id

    def poll(self, task_id: str) -> VideoTask:
        require_online("Seedance video generation")
        try:
            data = http_client.request_json("GET", f"{self.base}/contents/generations/tasks/{task_id}", headers=self._headers(), timeout=60)
        except HttpError as exc:
            if exc.status in (0, 429) or exc.status >= 500:
                return VideoTask(task_id=task_id, status="running")
            raise VideoProviderError(f"Seedance task lookup failed: {exc}") from None
        err = data.get("error") or {}
        return VideoTask(
            task_id=task_id,
            status=str(data.get("status") or "running").lower(),
            video_url=str((data.get("content") or {}).get("video_url") or ""),
            usage=dict(data.get("usage") or {}),
            error_code=str(err.get("code") or ""),
            error_message=str(err.get("message") or ""),
        )

    def download(self, task: VideoTask) -> bytes:
        if not task.video_url:
            raise VideoProviderError("Seedance task finished without a video URL.")
        return http_client.send("GET", task.video_url, timeout=300, max_bytes=400 * 1024 * 1024).body

    def cancel(self, task_id: str) -> None:
        try:
            http_client.send("DELETE", f"{self.base}/contents/generations/tasks/{task_id}", headers=self._headers(), timeout=30)
        except HttpError:
            pass


class OfflineVideoProvider(VideoProvider):
    """Deterministic local clip: a slow push-in on the first frame with a quiet tone or silence."""

    id = "offline"
    model = "offline-kenburns"

    def __init__(self) -> None:
        self._tasks: dict[str, bytes] = {}

    def submit(self, req: VideoRequest) -> str:
        from storyboard import audio_mix

        task_id = "offline_" + uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "frame.jpg"
            frame.write_bytes(base64.b64decode(_jpeg_data_url(req.first_frame).split(",", 1)[1]))
            out = Path(tmp) / "clip.mp4"
            frames = int(req.duration_s * audio_mix.TARGET_FPS)
            if req.reference_audio:
                ref = Path(tmp) / "ref.mp3"
                ref.write_bytes(req.reference_audio)
                audio_input = ["-i", str(ref)]
                audio_graph = f"[1:a]apad,atrim=0:{req.duration_s},aformat=channel_layouts=stereo[a]"
            else:
                audio = (f"sine=frequency=110:sample_rate={audio_mix.TARGET_RATE}:duration={req.duration_s}" if req.generate_audio
                         else f"anullsrc=r={audio_mix.TARGET_RATE}:cl=stereo")
                audio_input = ["-f", "lavfi", "-t", str(req.duration_s), "-i", audio]
                audio_graph = "[1:a]volume=0.05,aformat=channel_layouts=stereo[a]"
            audio_mix.ffmpeg(
                "-loop", "1", "-i", str(frame), *audio_input,
                "-filter_complex",
                f"[0:v]scale=1600:-2,zoompan=z='min(zoom+0.0008,1.12)':d={frames}:s={audio_mix.TARGET_W}x{audio_mix.TARGET_H}:fps={audio_mix.TARGET_FPS}[v];"
                + audio_graph,
                "-map", "[v]", "-map", "[a]", "-t", str(req.duration_s), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "veryfast", "-c:a", "aac", "-ar", str(audio_mix.TARGET_RATE), str(out),
            )
            self._tasks[task_id] = out.read_bytes()
        record_call(provider="offline", endpoint="video.offline", model=self.model, status="completed",
                    request={"duration": req.duration_s, "mode": req.mode})
        return task_id

    def poll(self, task_id: str) -> VideoTask:
        if task_id not in self._tasks:
            return VideoTask(task_id=task_id, status="failed", error_message="offline task lost (server restarted)")
        return VideoTask(task_id=task_id, status="succeeded", video_url=f"offline://{task_id}")

    def download(self, task: VideoTask) -> bytes:
        return self._tasks.pop(task.task_id)


_OFFLINE = OfflineVideoProvider()


def provider_available() -> bool:
    return offline_mode() or bool((os.environ.get("ARK_API_KEY") or "").strip())


def get_video_provider() -> VideoProvider:
    if offline_mode():
        return _OFFLINE
    if not (os.environ.get("ARK_API_KEY") or "").strip():
        raise VideoProviderError("Video generation needs ARK_API_KEY (BytePlus ModelArk), or SCRIPTBOX_OFFLINE=1 for a dry run.")
    return SeedanceArkProvider()


def usd_per_second(resolution: str) -> float:
    """Planning estimate only; the ledger records actual completion tokens."""
    key = "SEEDANCE_USD_PER_SECOND_480P" if resolution == "480p" else "SEEDANCE_USD_PER_SECOND_720P"
    default = 0.134 if resolution == "480p" else 0.30
    try:
        return float(os.environ.get(key) or default)
    except ValueError:
        return default
