"""Tests for TRACE-AI Module 1. Run from the module directory: ``pytest``.

All inputs are tiny synthetic videos generated on the fly. They exercise the logic and
the file contracts; they are NOT a substitute for validation on real CCTV footage.
"""
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import frame_extraction as fe
from frame_extraction import ExtractionConfig, extract_frames, verify_run
from synthetic_video import blue_value, make_synthetic_video


def run(video, tmp_path, interval=0.5, run_id="t1", **kw):
    cfg = ExtractionConfig(video_path=video, output_dir=tmp_path / "outputs",
                           sampling_interval_seconds=interval, run_id=run_id, **kw)
    return extract_frames(cfg)


def load_manifest(result):
    return json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ valid video
def test_valid_short_video(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    res = run(video, tmp_path)
    assert res.status == "success" and res.ok
    assert (res.frames_read, res.frames_extracted, res.frames_failed) == (60, 4, 0)
    assert res.run_dir == tmp_path / "outputs" / "t1"
    assert res.frames_dir.is_dir() and res.manifest_path.is_file()

    m = load_manifest(res)
    for key in fe.REQUIRED_MANIFEST_KEYS:
        assert key in m, key
    assert m["schema_version"] == "1.0" and m["run_id"] == "t1"
    assert m["video_fps"] == pytest.approx(30.0)
    assert (m["video_frame_count"], m["video_width"], m["video_height"]) == (60, 160, 120)
    assert m["reported_duration_ms"] == 2000
    assert m["extraction_status"] == "success" and m["extracted_frame_count"] == 4
    assert m["source_video_id"].startswith("VID_")
    assert verify_run(res.run_dir) == []


# ------------------------------------------------------- indices and timestamps
def test_indices_timestamps_and_image_content(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    res = run(video, tmp_path, interval=0.5)
    frames = load_manifest(res)["frames"]
    assert [f["source_frame_index"] for f in frames] == [0, 15, 30, 45]
    assert [f["timestamp_ms"] for f in frames] == [0, 500, 1000, 1500]
    assert [f["frame_id"] for f in frames] == [f"FRAME_{i:06d}" for i in range(4)]
    # the pixels must really come from the claimed source frame (lossy codec: tolerance)
    for f in frames:
        img = cv2.imread(str(res.run_dir / f["image_path"]))
        assert abs(float(img[:, :, 0].mean()) - blue_value(f["source_frame_index"])) < 10


def test_non_integer_interval_uses_half_up_rounding(tmp_path):
    # 0.25 s * 10 fps = 2.5 frames -> 3 (half up, not banker's rounding)
    video = make_synthetic_video(tmp_path / "v.avi", frames=30, fps=10.0)
    res = run(video, tmp_path, interval=0.25)
    m = load_manifest(res)
    assert m["sampling_interval_frames"] == 3
    assert [f["source_frame_index"] for f in m["frames"]] == list(range(0, 30, 3))
    assert [f["timestamp_ms"] for f in m["frames"]][:4] == [0, 300, 600, 900]


def test_interval_shorter_than_a_frame_extracts_every_frame_with_warning(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=10, fps=10.0)
    res = run(video, tmp_path, interval=0.01)
    assert res.frames_extracted == 10
    assert any("shorter than one frame" in w for w in res.warnings)


def test_pure_helpers():
    assert fe.compute_sampling_interval_frames(1.0, 30.0) == 30
    assert fe.compute_sampling_interval_frames(0.25, 10.0) == 3
    assert fe.compute_sampling_interval_frames(0.001, 25.0) == 1
    assert fe.compute_timestamp_ms(30, 30.0) == 1000
    assert fe.compute_timestamp_ms(1, 29.97) == 33
    for bad_fps in (0, -5, float("nan"), float("inf"), None):
        with pytest.raises(fe.VideoMetadataError):
            fe.compute_timestamp_ms(10, bad_fps)
        with pytest.raises(fe.VideoMetadataError):
            fe.compute_sampling_interval_frames(1.0, bad_fps)


# ------------------------------------------------------------- invalid inputs
def test_missing_file(tmp_path):
    res = run(tmp_path / "nope.avi", tmp_path)
    assert res.status == "failed" and not res.ok
    assert res.error_type == "VideoNotFoundError"
    assert res.manifest_path is None
    assert not (tmp_path / "outputs").exists()


def test_unsupported_extension(tmp_path):
    p = tmp_path / "clip.txt"
    p.write_bytes(b"hello")
    assert run(p, tmp_path).error_type == "UnsupportedFormatError"


def test_custom_supported_extensions(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=10, fps=10.0)
    assert run(video, tmp_path, supported_extensions=[".mp4"]).error_type == "UnsupportedFormatError"
    assert run(video, tmp_path, supported_extensions=["AVI"]).status == "success"


def test_corrupt_video(tmp_path):
    p = tmp_path / "bad.avi"
    p.write_bytes(os.urandom(5000))
    res = run(p, tmp_path)
    assert res.status == "failed" and res.error_type == "VideoOpenError"
    assert not (tmp_path / "outputs").exists()   # nothing left behind


def test_empty_file(tmp_path):
    p = tmp_path / "empty.mp4"
    p.write_bytes(b"")
    assert run(p, tmp_path).error_type == "VideoOpenError"


def test_invalid_sampling_interval(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=10, fps=10.0)
    for bad in (0, -1, -0.5, float("nan"), float("inf"), "abc", None, True):
        res = run(video, tmp_path, interval=bad, run_id="bad")
        assert res.status == "failed", bad
        assert res.error_type == "ConfigError", bad
    assert not (tmp_path / "outputs").exists()


def test_invalid_run_id_and_other_config(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=10, fps=10.0)
    for bad_id in ("../escape", "a/b", "", ".hidden", "x" * 80, "has space"):
        assert run(video, tmp_path, run_id=bad_id).error_type == "ConfigError", bad_id
    assert run(video, tmp_path, image_format="bmp").error_type == "ConfigError"
    assert run(video, tmp_path, jpeg_quality=0).error_type == "ConfigError"
    assert run(video, tmp_path, overwrite="yes").error_type == "ConfigError"
    assert extract_frames({"video_path": str(video), "bogus": 1}).error_type == "ConfigError"
    assert extract_frames(None).error_type == "ConfigError"


def test_video_with_no_extractable_frames(tmp_path):
    video = make_synthetic_video(tmp_path / "zero.avi", frames=0)
    res = run(video, tmp_path)
    assert res.status == "failed"
    assert res.error_type in ("NoFramesExtractedError", "VideoOpenError")
    assert res.manifest_path is None
    assert not (tmp_path / "outputs").exists()


def test_truncated_video_is_partial_not_success(tmp_path):
    full = make_synthetic_video(tmp_path / "full.avi", frames=300, fps=30.0)
    data = full.read_bytes()
    trunc = tmp_path / "trunc.avi"
    trunc.write_bytes(data[: len(data) // 2])
    res = run(trunc, tmp_path, interval=1.0)
    assert res.status == "partial"
    assert 0 < res.frames_read < 300
    m = load_manifest(res)
    assert m["extraction_status"] == "partial"
    assert any("truncated" in w for w in m["warnings"])
    assert verify_run(res.run_dir) == []


# ----------------------------------------------------------- manifest consistency
def test_manifest_consistency(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=90, fps=25.0)
    res = run(video, tmp_path, interval=1.0)
    m = load_manifest(res)
    assert m["extracted_frame_count"] == len(m["frames"]) == res.frames_extracted
    for rec in m["frames"]:
        assert not os.path.isabs(rec["image_path"]) and ".." not in rec["image_path"]
        assert "\\" not in rec["image_path"]
        path = res.run_dir / rec["image_path"]
        assert path.is_file()
        img = cv2.imread(str(path))
        assert (img.shape[1], img.shape[0]) == (rec["width"], rec["height"])
        assert rec["timestamp_ms"] == fe.compute_timestamp_ms(rec["source_frame_index"], m["video_fps"])
    on_disk = sorted(p.name for p in res.frames_dir.iterdir())
    assert on_disk == sorted(Path(r["image_path"]).name for r in m["frames"])


def test_verify_run_detects_problems(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=30, fps=10.0)
    res = run(video, tmp_path, interval=1.0)
    assert verify_run(res.run_dir) == []
    (res.run_dir / "frames" / "frame_000010.jpg").unlink()
    assert any("image missing" in p for p in verify_run(res.run_dir))
    m = load_manifest(res)
    m["frames"][1]["timestamp_ms"] += 7
    m["frames"][2]["image_path"] = "/etc/passwd"
    res.manifest_path.write_text(json.dumps(m))
    problems = verify_run(res.run_dir)
    assert any("does not match index/fps" in p for p in problems)
    assert any("relative" in p for p in problems)
    assert verify_run(tmp_path / "missing_run") != []


# ----------------------------------------------- determinism and overwrite policy
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_deterministic_naming_and_repeatable_sampling(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    a = run(video, tmp_path, run_id="runA")
    b = run(video, tmp_path, run_id="runB")
    ma, mb = load_manifest(a), load_manifest(b)
    assert ma["frames"] == mb["frames"]
    assert ma["source_video_id"] == mb["source_video_id"]
    assert [p.name for p in sorted(a.frames_dir.iterdir())] == \
           ["frame_000000.jpg", "frame_000015.jpg", "frame_000030.jpg", "frame_000045.jpg"]
    for rec in ma["frames"]:
        assert sha(a.run_dir / rec["image_path"]) == sha(b.run_dir / rec["image_path"])


def test_png_output(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=20, fps=10.0)
    res = run(video, tmp_path, interval=1.0, image_format="png")
    m = load_manifest(res)
    assert all(r["image_path"].endswith(".png") for r in m["frames"])
    assert verify_run(res.run_dir) == []


def test_generated_run_id_when_not_provided(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=20, fps=10.0)
    res = extract_frames(ExtractionConfig(video, tmp_path / "outputs", 1.0))
    assert res.status == "success"
    assert res.run_id.startswith("run_") and res.run_dir.name == res.run_id


def test_existing_run_is_not_overwritten_by_default(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    first = run(video, tmp_path, run_id="same")
    before = {p.name: sha(p) for p in first.frames_dir.iterdir()}
    manifest_before = first.manifest_path.read_bytes()

    second = run(video, tmp_path, run_id="same")
    assert second.status == "failed" and second.error_type == "RunExistsError"
    assert {p.name: sha(p) for p in first.frames_dir.iterdir()} == before
    assert first.manifest_path.read_bytes() == manifest_before

    third = run(video, tmp_path, run_id="same", interval=1.0, overwrite=True)
    assert third.status == "success" and third.frames_extracted == 2
    assert sorted(p.name for p in third.frames_dir.iterdir()) == ["frame_000000.jpg", "frame_000030.jpg"]
    assert verify_run(third.run_dir) == []


def test_overwrite_with_bad_video_keeps_previous_results(tmp_path):
    good = make_synthetic_video(tmp_path / "good.avi", frames=30, fps=10.0)
    first = run(good, tmp_path, run_id="keep")
    manifest_before = first.manifest_path.read_bytes()
    bad = tmp_path / "bad.avi"
    bad.write_bytes(os.urandom(3000))
    res = run(bad, tmp_path, run_id="keep", overwrite=True)
    assert res.status == "failed"
    assert first.manifest_path.read_bytes() == manifest_before
    assert verify_run(first.run_dir) == []


def test_overwrite_leaves_other_modules_files_alone(tmp_path):
    video = make_synthetic_video(tmp_path / "v.avi", frames=30, fps=10.0)
    first = run(video, tmp_path, run_id="keepother")
    other = first.run_dir / "preprocessed"
    other.mkdir()
    (other / "x.jpg").write_bytes(b"later module output")
    res = run(video, tmp_path, run_id="keepother", overwrite=True)
    assert (other / "x.jpg").exists()
    assert any("stale" in w for w in res.warnings)


# --------------------------------------------------- decode failures (fake capture)
class FakeCapture:
    """Minimal cv2.VideoCapture stand-in for failure injection."""
    instances = []

    def __init__(self, _path, total=10, fps=10.0, fail_retrieve=(), raise_on_retrieve=None):
        self.total, self.fps = total, fps
        self.fail_retrieve, self.raise_on_retrieve = set(fail_retrieve), raise_on_retrieve
        self.pos, self.released = -1, False
        FakeCapture.instances.append(self)

    def isOpened(self):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: float(self.total),
                cv2.CAP_PROP_FRAME_WIDTH: 32.0, cv2.CAP_PROP_FRAME_HEIGHT: 24.0}.get(prop, 0.0)

    def grab(self):
        if self.pos + 1 >= self.total:
            return False
        self.pos += 1
        return True

    def retrieve(self):
        if self.raise_on_retrieve is not None and self.pos >= self.raise_on_retrieve:
            raise RuntimeError("simulated decoder crash")
        if self.pos in self.fail_retrieve:
            return False, None
        return True, np.full((24, 32, 3), 100, dtype=np.uint8)

    def release(self):
        self.released = True


def fake_video(tmp_path):
    p = tmp_path / "fake.avi"
    p.write_bytes(b"not a real video; OpenCV is monkeypatched in this test")
    return p


def test_decode_failure_is_not_recorded_as_valid_frame(tmp_path, monkeypatch):
    FakeCapture.instances.clear()
    monkeypatch.setattr(fe.cv2, "VideoCapture",
                        lambda p: FakeCapture(p, total=10, fps=10.0, fail_retrieve=[4]))
    res = run(fake_video(tmp_path), tmp_path, interval=0.2)       # every 2nd frame: 0,2,4,6,8
    assert res.status == "partial"
    assert (res.frames_extracted, res.frames_failed) == (4, 1)
    m = load_manifest(res)
    assert [f["source_frame_index"] for f in m["frames"]] == [0, 2, 6, 8]
    assert [f["frame_id"] for f in m["frames"]] == [f"FRAME_{i:06d}" for i in range(4)]
    assert m["failed_frames"][0]["source_frame_index"] == 4
    assert m["failed_frames"][0]["timestamp_ms"] == 400
    assert not (res.frames_dir / "frame_000004.jpg").exists()
    assert FakeCapture.instances[0].released


def test_all_sampled_frames_failing_is_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(fe.cv2, "VideoCapture",
                        lambda p: FakeCapture(p, total=6, fps=10.0, fail_retrieve=range(6)))
    res = run(fake_video(tmp_path), tmp_path, interval=0.1)
    assert res.status == "failed" and res.error_type == "NoFramesExtractedError"
    assert not (tmp_path / "outputs").exists()


def test_capture_released_and_partial_output_removed_on_exception(tmp_path, monkeypatch):
    FakeCapture.instances.clear()
    monkeypatch.setattr(fe.cv2, "VideoCapture",
                        lambda p: FakeCapture(p, total=10, fps=10.0, raise_on_retrieve=4))
    res = run(fake_video(tmp_path), tmp_path, interval=0.1)
    assert res.status == "failed" and res.error_type == "RuntimeError"
    assert FakeCapture.instances[0].released
    assert not (tmp_path / "outputs").exists()                    # frames 0-3 cleaned up


def test_invalid_fps_stops_with_clear_error(tmp_path, monkeypatch):
    for bad_fps in (0.0, -1.0, float("nan")):
        monkeypatch.setattr(fe.cv2, "VideoCapture", lambda p, f=bad_fps: FakeCapture(p, fps=f))
        res = run(fake_video(tmp_path), tmp_path, run_id="fps")
        assert res.status == "failed" and res.error_type == "VideoMetadataError"
        assert "timestamps" in res.error
    assert not (tmp_path / "outputs").exists()


def test_missing_frame_count_is_handled_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(fe.cv2, "VideoCapture", lambda p: _NoCount(p, total=10, fps=10.0))
    res = run(fake_video(tmp_path), tmp_path, interval=0.5)
    assert res.status == "success"
    m = load_manifest(res)
    assert m["video_frame_count"] is None and m["reported_duration_ms"] is None
    assert any("frame count not reported" in w for w in m["warnings"])


class _NoCount(FakeCapture):
    def get(self, prop):
        return -1.0 if prop == cv2.CAP_PROP_FRAME_COUNT else super().get(prop)


# ------------------------------------------------------------------------ logging
def test_logs_read_extracted_failed_and_duration(tmp_path, caplog):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    with caplog.at_level(logging.INFO, logger="trace_ai.frame_extraction"):
        run(video, tmp_path)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "frames read=60" in text and "extracted=4" in text and "failed=0" in text
    assert "duration=" in text


# --------------------------------------------------------------------------- CLI
def test_cli_success_failure_and_verify(tmp_path, capsys):
    video = make_synthetic_video(tmp_path / "v.avi", frames=60, fps=30.0)
    out = str(tmp_path / "cli_out")
    code = fe.main(["--video", str(video), "--output-dir", out, "--interval", "0.5", "--run-id", "cli"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["status"] == "success" and payload["frames_extracted"] == 4
    assert fe.main(["--verify-run", str(Path(out) / "cli")]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    assert fe.main(["--video", str(tmp_path / "missing.avi"), "--output-dir", out]) == 1
    capsys.readouterr()
    assert fe.main(["--video", str(video), "--output-dir", out, "--interval", "-3"]) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit):
        fe.main([])                                               # --video is required
