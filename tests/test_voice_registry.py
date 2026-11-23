from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from storyboard import audio_mix, voice_registry
from storyboard.http_client import HttpError, HttpResponse
from storyboard.prepro_store import assets_dir, merge_preserve_manual, read_bundle, write_bundle

PID = "midnight-run-voice"
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def demo_bundle() -> dict:
    return {
        "bible": {
            "characters": [
                {"id": "maya", "name": "MAYA", "aliases": [], "visual_desc": "Night-shift cab driver in her thirties."},
                {"id": "leo", "name": "LEO", "aliases": ["LEONARD"]},
            ],
            "locations": [],
        },
        "shot_plan": {"shots": [{"id": "beat_001", "speaker": "MAYA", "dialogue": "Meter's running."}]},
    }


class FakeHttp:
    """Records provider requests and returns canned ElevenLabs responses."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method, url, *, headers=None, body=None, timeout=120.0, max_bytes=0):
        self.calls.append((method, url))
        assert headers and headers.get("xi-api-key") == "test-only-key"
        if url.endswith("/v1/voices/add"):
            return HttpResponse(200, json.dumps({"voice_id": "clonedVoice01", "requires_verification": False}).encode())
        if method == "DELETE" and "/v1/voices/" in url:
            return HttpResponse(200, b"{}")
        raise AssertionError(f"unexpected request {method} {url}")


class VoiceRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            patch("storyboard.prepro_store.DRAFT_DIR", Path(self.tmp.name)),
            patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test-only-key", "SCRIPTBOX_OFFLINE": ""}),
        ]
        for p in self.patches:
            p.start()
        write_bundle(PID, demo_bundle())

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _tone(self, seconds: float, name: str = "take.wav") -> Path:
        path = Path(self.tmp.name) / name
        audio_mix.ffmpeg("-f", "lavfi", "-i", f"sine=frequency=180:duration={seconds}", str(path))
        return path

    def test_rejects_unsupported_type_and_empty_upload(self) -> None:
        bad = Path(self.tmp.name) / "notes.txt"
        bad.write_text("not audio")
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry.save_sample(PID, "maya", bad, "notes.txt")
        empty = Path(self.tmp.name) / "empty.wav"
        empty.write_bytes(b"")
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry.save_sample(PID, "maya", empty, "empty.wav")

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
    def test_sample_length_is_enforced_and_sample_is_reencoded(self) -> None:
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry.save_sample(PID, "maya", self._tone(3, "short.wav"), "short.wav")
        result = voice_registry.save_sample(PID, "maya", self._tone(12), "take.wav")
        self.assertRegex(result["path"], r"^voice/maya/[a-f0-9]{12}\.mp3$")
        info = audio_mix.media_info(assets_dir(PID) / result["path"])
        self.assertEqual(info["channels"], 1)
        self.assertEqual(read_bundle(PID)["bible"]["characters"][0]["voice"]["sample_paths"], [result["path"]])

    def test_delete_sample_rejects_paths_outside_the_character(self) -> None:
        for rel in ("../prepro/bible.json", "voice/leo/aaaaaaaaaaaa.mp3", "voice/maya/../../x.mp3"):
            with self.assertRaises(voice_registry.VoiceError):
                voice_registry.delete_sample(PID, "maya", rel)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
    def test_clone_requires_consent_and_records_it(self) -> None:
        voice_registry.save_sample(PID, "maya", self._tone(12), "take.wav")
        fake = FakeHttp()
        with patch("storyboard.http_client.send", fake):
            with self.assertRaises(voice_registry.VoiceError):
                voice_registry.create_voice(PID, "maya", source="clone", consent={"confirmed": False, "attested_name": "Demo Producer"})
            with self.assertRaises(voice_registry.VoiceError):
                voice_registry.create_voice(PID, "maya", source="clone", consent={"confirmed": True, "attested_name": " "})
            self.assertEqual(fake.calls, [])
            voice = voice_registry.create_voice(PID, "maya", source="clone", consent={"confirmed": True, "attested_name": "Demo Producer"})
        self.assertEqual(voice["elevenlabs_voice_id"], "clonedVoice01")
        self.assertEqual(voice["consent"]["attested_name"], "Demo Producer")
        consent_file = voice_registry.voice_dir(PID, "maya") / "consent.json"
        self.assertTrue(consent_file.is_file())
        public = voice_registry.public_voice(PID, voice)
        self.assertNotIn("statement", public["consent"])
        self.assertTrue(public["ready"])

    def test_clone_needs_samples(self) -> None:
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry.create_voice(PID, "maya", source="clone", consent={"confirmed": True, "attested_name": "Demo Producer"})

    def test_stock_voice_id_is_validated(self) -> None:
        with self.assertRaises(voice_registry.VoiceError):
            voice_registry.create_voice(PID, "leo", source="stock", stock_voice_id="../../v1/voices")
        voice = voice_registry.create_voice(PID, "leo", source="stock", stock_voice_id="stockVoice123")
        self.assertEqual(voice["elevenlabs_voice_id"], "stockVoice123")

    def test_delete_voice_removes_remote_clone_but_not_stock_voice(self) -> None:
        bundle = read_bundle(PID)
        bundle["bible"]["characters"][0]["voice"] = {"source": "clone", "elevenlabs_voice_id": "clonedVoice01"}
        bundle["bible"]["characters"][1]["voice"] = {"source": "stock", "elevenlabs_voice_id": "stockVoice123"}
        write_bundle(PID, bundle)
        fake = FakeHttp()
        with patch("storyboard.http_client.send", fake):
            voice_registry.delete_voice(PID, "maya", remove_samples=True)
            voice_registry.delete_voice(PID, "leo")
        self.assertEqual(fake.calls, [("DELETE", "https://api.elevenlabs.io/v1/voices/clonedVoice01")])
        self.assertEqual(read_bundle(PID)["bible"]["characters"][0]["voice"], {})

    def test_remote_voice_already_gone_counts_as_deleted(self) -> None:
        def gone(method, url, **_kw):
            raise HttpError(404, "Not Found", b'{"detail": {"status": "voice_not_found"}}')

        with patch("storyboard.http_client.send", gone):
            voice_registry.forget_character(PID, {"id": "maya", "voice": {"source": "clone", "elevenlabs_voice_id": "clonedVoice01"}})

    def test_forget_character_refuses_to_orphan_a_clone_when_offline(self) -> None:
        sample_dir = voice_registry.voice_dir(PID, "maya")
        sample_dir.mkdir(parents=True)
        (sample_dir / "aaaaaaaaaaaa.mp3").write_bytes(b"x")
        character = {"id": "maya", "voice": {"source": "clone", "elevenlabs_voice_id": "clonedVoice01"}}
        with patch.dict(os.environ, {"SCRIPTBOX_OFFLINE": "1"}):
            with self.assertRaises(voice_registry.VoiceError):
                voice_registry.forget_character(PID, character)
        self.assertTrue(sample_dir.is_dir())
        fake = FakeHttp()
        with patch("storyboard.http_client.send", fake):
            voice_registry.forget_character(PID, character)
        self.assertFalse(sample_dir.exists())
        self.assertEqual(len(fake.calls), 1)

    def test_recompute_merge_keeps_voice_and_assets(self) -> None:
        old = demo_bundle()
        old["bible"]["characters"][0]["voice"] = {"source": "stock", "elevenlabs_voice_id": "stockVoice123"}
        old["bible"]["characters"][0]["seedance_assets"] = {"face": ["asset-demo-01"]}
        merged = merge_preserve_manual(old, demo_bundle())
        maya = merged["bible"]["characters"][0]
        self.assertEqual(maya["voice"]["elevenlabs_voice_id"], "stockVoice123")
        self.assertEqual(maya["seedance_assets"]["face"], ["asset-demo-01"])

    def test_speaker_lookup_matches_aliases(self) -> None:
        bundle = read_bundle(PID)
        bundle["bible"]["characters"][1]["voice"] = {"source": "stock", "elevenlabs_voice_id": "stockVoice123"}
        cid, voice = voice_registry.voice_for_speaker(bundle, "Leonard")
        self.assertEqual(cid, "leo")
        self.assertEqual(voice_registry.usable_voice_id(voice), "stockVoice123")
        self.assertIsNone(voice_registry.usable_voice_id({"elevenlabs_voice_id": "x" * 10, "requires_verification": True}))


if __name__ == "__main__":
    unittest.main()
