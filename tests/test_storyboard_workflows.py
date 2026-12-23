"""Regression coverage for storyboard, motion and export workflows."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from storyboard import character_profiles as profiles, cost_audit
from storyboard import image_providers, motion_jobs, motion_pipeline, prepro_store as store
from storyboard import prepro_video, routes

PID = "review-project"


@pytest.fixture
def root(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DRAFT_DIR", tmp_path)
    monkeypatch.setenv("SCRIPTBOX_OFFLINE", "1")
    folder = store.assets_dir(PID)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def portrait(root, revision, summary):
    rel = f"profiles/a/{revision}/front.png"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((160, 160), 50).save(path)
    return {
        "mode": "script_to_face", "status": "pending_review", "revision": revision,
        "views": {"front": {"path": rel, "sha256": sha256(path.read_bytes()).hexdigest()}},
        "spec": {"summary": summary},
    }


def cast(profile):
    return {"bible": {"characters": [{"id": "a", "name": "ANNA", "profile": profile}]}}


def test_motion_stops_when_spending_cannot_be_recorded(root):
    with (
        patch.object(motion_jobs, "enqueue"),
        patch.object(motion_pipeline, "estimate", return_value={"totals": {"estimated_usd": 1}}),
        patch.object(motion_pipeline, "render_beat", side_effect=[cost_audit.AuditPersistenceError("disk"), {}]) as render,
    ):
        job = motion_jobs.create_job(PID, ["a", "b"], max_usd=1)
        motion_jobs.run_job(PID, job["job_id"])
        saved = motion_jobs.read_job(PID, job["job_id"])
        assert saved["status"] == "failed"
        assert "a" in saved["failed"]
        assert render.call_count == 1


def test_delete_failure_keeps_approved_pixels(root):
    profile = portrait(root, "a" * 32, "First")
    bundle, _ = profiles.approve_character_profile(PID, cast(profile), "a")
    store.write_bundle(PID, bundle)
    with (
        patch.object(routes, "_require_project_id", return_value=PID),
        patch.object(store, "write_bundle", side_effect=OSError("simulated write failure")),
        pytest.raises(OSError),
    ):
        routes.api_prepro_character_profile_delete(project_id=PID, character_id="a")
    saved = store.read_bundle(PID)["bible"]["characters"][0]
    assert profiles.has_approved_profile(PID, saved)


def test_auto_description_tracks_new_approval(root):
    bundle = cast(portrait(root, "a" * 32, "Blue eyes"))
    bundle, _ = profiles.approve_character_profile(PID, bundle, "a")
    replacement = portrait(root, "b" * 32, "Brown eyes")
    replacement["previous_approved"] = bundle["bible"]["characters"][0]["profile"]
    bundle["bible"]["characters"][0]["profile"] = replacement
    bundle, _ = profiles.approve_character_profile(PID, bundle, "a")
    assert bundle["bible"]["characters"][0].get("visual_desc") == "Brown eyes"


def test_changed_portrait_is_not_approved_as_reviewed(root):
    profile = portrait(root, "a" * 32, "Portrait")
    path = root / profile["views"]["front"]["path"]
    Image.effect_noise((160, 160), 100).save(path)
    with pytest.raises(ValueError, match="changed"):
        profiles.approve_character_profile(PID, cast(profile), "a")


def test_one_face_each_before_second_angles(root, monkeypatch):
    monkeypatch.setenv("PREPRO_MAX_IMAGE_REFS", "2")
    monkeypatch.setenv("PREPRO_MAX_LIKENESS_REFS_PER_CHAR", "2")
    for name in ("a1", "a2", "b1"):
        Image.effect_noise((128, 128), 40).save(root / f"{name}.png")
    shot = {"id": "sh1", "sequence_id": "s1", "coverage": "master", "action": "ANNA and BOB sit.", "character_ids": ["a", "b"]}
    bundle = {
        "bible": {"characters": [
            {"id": "a", "name": "ANNA", "likeness_paths": ["missing.png", "a1.png", "a2.png"]},
            {"id": "b", "name": "BOB", "likeness_paths": ["b1.png"]},
        ]},
        "sequences": {"sequences": [{"id": "s1"}]}, "shot_plan": {"shots": [shot]},
    }
    refs = image_providers.load_generation_reference_records(PID, bundle, shot, {"active_character_ids": ["a", "b"]})
    assert {r["relative_path"] for r in refs} == {"a1.png", "b1.png"}


def test_gemini_empty_usage_is_not_exact():
    usage = image_providers._gemini_usage_dict({})
    cost = cost_audit._image_cost("gemini-2.5-flash-image", usage, {})
    assert not cost["exact"]


def test_no_photo_anchoring_claim_when_provider_cannot_receive_photos(root):
    import os
    photo = root / "face.png"
    Image.effect_noise((160, 160), 50).save(photo)
    bundle = {"bible": {"characters": [{"id": "a", "name": "ANNA", "likeness_paths": ["face.png"]}]}}
    env = {"PREPRO_IMAGE_FALLBACK_CHAIN": "pollinations", "SCRIPTBOX_OFFLINE": "0", "PREPRO_LLM_PROVIDER": "openai"}
    with (
        patch.dict(os.environ, env, clear=True),
        patch("urllib.request.urlopen") as fetch,
        patch.object(profiles, "verify_profile_view", return_value=(False, {"status": "unavailable"})),
    ):
        fetch.return_value.__enter__.return_value.read.return_value = photo.read_bytes()
        with pytest.raises(image_providers.ImageProviderError, match="required references"):
            profiles.generate_character_profile(PID, bundle, "a", views=["front"], provider="pollinations")
        fetch.assert_not_called()


def test_concurrent_scene_exports_keep_separate_lists(root):
    first_ready, second_ready = Event(), Event()
    inputs = {}

    def capture(cmd, **kwargs):
        manifest = Path(cmd[cmd.index("-i") + 1])
        output = Path(cmd[-1])
        if output.stem == "A":
            first_ready.set()
            assert second_ready.wait(5)
        else:
            second_ready.set()
        inputs[output.stem] = manifest.read_text().splitlines()[0]
        output.touch()
        return SimpleNamespace(returncode=0)

    with (
        patch.object(prepro_video.subprocess, "run", side_effect=capture),
        patch.object(prepro_video, "_resolve_ffmpeg", return_value="ffmpeg"),
        ThreadPoolExecutor(2) as pool,
    ):
        first = pool.submit(prepro_video.stitch_frames, [root / "A.jpg"], root / "A.mp4", [1])
        assert first_ready.wait(5)
        prepro_video.stitch_frames([root / "B.jpg"], root / "B.mp4", [1])
        first.result()
    assert "A.jpg" in inputs["A"]
    assert "B.jpg" in inputs["B"]


def test_failed_export_keeps_previous_video(root):
    output = root / "existing.mp4"
    output.write_bytes(b"previous export")

    def fail(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"partial")
        return SimpleNamespace(returncode=1, stderr="encoding failed")

    with (
        patch.object(prepro_video.subprocess, "run", side_effect=fail),
        patch.object(prepro_video, "_resolve_ffmpeg", return_value="ffmpeg"),
        pytest.raises(RuntimeError, match="encoding failed"),
    ):
        prepro_video.stitch_frames([root / "frame.jpg"], output, [1])
    assert output.read_bytes() == b"previous export"


def test_changed_approved_portrait_is_excluded(root):
    profile = portrait(root, "a" * 32, "First")
    bundle, _ = profiles.approve_character_profile(PID, cast(profile), "a")
    path = root / profile["views"]["front"]["path"]
    Image.effect_noise((160, 160), 100).save(path)
    character = bundle["bible"]["characters"][0]
    assert not profiles.has_approved_profile(PID, character)
    assert profiles.select_character_profile_view(PID, character, {}) is None


@pytest.mark.parametrize("manual", [False, True])
def test_deletion_preserves_only_manual_description(root, manual):
    bundle, _ = profiles.approve_character_profile(PID, cast(portrait(root, "a" * 32, "Auto")), "a")
    if manual:
        bundle["bible"]["characters"][0]["visual_desc"] = "Manual"
    bundle = profiles.delete_character_profile(PID, bundle, "a")
    assert bundle["bible"]["characters"][0]["visual_desc"] == ("Manual" if manual else "")


def test_gemini_mixed_output_cost_is_partial():
    usage = image_providers._gemini_usage_dict({
        "promptTokenCount": 10, "candidatesTokenCount": 100,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
        "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 90},
                                    {"modality": "TEXT", "tokenCount": 10}],
    })
    assert not cost_audit._image_cost("gemini-2.5-flash-image", usage, {})["exact"]
