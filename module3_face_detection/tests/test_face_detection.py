"""Tests for TRACE-AI Module 3. Run from the module directory: ``pytest``.

Most tests use a scriptable fake detector, so detection post-processing (thresholds, clipping,
cropping, IDs, manifests) is tested exactly without model weights. The YuNet adapter is tested
against a fake ``cv2.FaceDetectorYN`` that mimics the documented output layout. Tests that need the
real YuNet model, a real face photo, or Modules 1 and 2 next to this folder are skipped when absent.
"""
import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import face_detection as fd
from face_detection import FaceDetectionConfig, RawDetection, detect_faces, verify_run


# ----------------------------------------------------------------------- helpers
def rand_image(w, h, seed):
    """Unique per seed, photo-like: smooth random field + mild noise (pure white noise is unrealistic for JPEG)."""
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 256, (max(2, h // 16), max(2, w // 16), 3), dtype=np.uint8)
    img = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_pp_run(tmp_path, n=3, size=(640, 360), orig=(960, 540), fmt="png", failed=(), run_id="runA",
                pp_status=None, timestamps=None, indices=None):
    """Create a Module-2-style run: preprocessed/ images + metadata/preprocessing_manifest.json."""
    run = tmp_path / run_id
    (run / "preprocessed").mkdir(parents=True)
    (run / "metadata").mkdir()
    frames = []
    for k in range(n):
        idx = indices[k] if indices else k * 30
        ts = timestamps[k] if timestamps else k * 1000
        base = {"frame_id": f"FRAME_{k:06d}", "source_frame_index": idx, "timestamp_ms": ts,
                "original_image_path": f"frames/frame_{idx:06d}.jpg"}
        if k in failed:
            frames.append({**base, "processed_image_path": None, "original_width": None, "original_height": None,
                           "processed_width": None, "processed_height": None, "operations_applied": [],
                           "status": "failed", "error": "input image not found"})
            continue
        name = f"frame_{idx:06d}.{fmt}"
        ok, buf = cv2.imencode("." + fmt, rand_image(size[0], size[1], k))
        assert ok
        (run / "preprocessed" / name).write_bytes(buf.tobytes())
        frames.append({**base, "processed_image_path": f"preprocessed/{name}", "original_width": orig[0],
                       "original_height": orig[1], "processed_width": size[0], "processed_height": size[1],
                       "operations_applied": ["resize"], "status": "success"})
    n_ok = sum(f["status"] == "success" for f in frames)
    status = pp_status or ("failed" if n_ok == 0 else ("partial" if n_ok < n else "complete"))
    manifest = {"schema_version": "1.0", "run_id": run_id, "source_manifest_path": "metadata/frame_manifest.json",
                "preprocessing_config": {}, "processing_status": status, "input_frame_count": n,
                "processed_frame_count": n_ok, "failed_frame_count": n - n_ok, "frames": frames,
                "source_video": "cam.mp4", "source_video_id": "VID_ABC123", "source_run_dir": "."}
    (run / "metadata" / "preprocessing_manifest.json").write_text(json.dumps(manifest))
    return run


class FakeDetector(fd.FaceDetector):
    """Scriptable detector: ``script(image, call_index) -> list[RawDetection]``."""
    name = "FakeDetector"

    def __init__(self, script):
        self.script, self.calls, self.closed = script, 0, False

    @property
    def version(self):
        return "fake-1.0"

    def describe(self):
        return {"model_file": "none"}

    def detect(self, image_bgr):
        i = self.calls
        self.calls += 1
        return self.script(image_bgr, i)

    def close(self):
        self.closed = True


def D(box, conf=0.95, lm=None):
    return RawDetection(tuple(box), conf, lm)


def one_face(img, i):
    return [D((100, 60, 220, 200), 0.9)]


def cfg(**kw):
    kw.setdefault("crop_padding_ratio", 0.0)
    kw.setdefault("image_format", "png")
    kw.setdefault("min_face_size", 0)
    return FaceDetectionConfig(**kw)


def run_fake(run, script=one_face, **kw):
    return detect_faces(run, config=cfg(**kw), detector=FakeDetector(script))


def load_out(res):
    return json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))


def read_img(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hash_tree(d):
    return {str(p.relative_to(d)): sha_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


@contextlib.contextmanager
def registry(factory):
    old = fd.DETECTOR_REGISTRY["yunet"]
    fd.DETECTOR_REGISTRY["yunet"] = factory
    try:
        yield
    finally:
        fd.DETECTOR_REGISTRY["yunet"] = old


# -------------------------------------------------------- schema and basic output
def test_valid_output_schema_and_manifest_loading(tmp_path):
    run = make_pp_run(tmp_path, n=3)
    res = run_fake(run)
    assert res.status == "complete" and res.ok
    assert (res.input_frame_count, res.frames_processed, res.total_faces_detected) == (3, 3, 3)
    assert res.manifest_path == run / "metadata" / "detection_manifest.json"
    m = load_out(res)
    for key in fd.REQUIRED_MANIFEST_KEYS:
        assert key in m, key
    assert m["schema_version"] == "1.0" and m["run_id"] == "runA"
    assert m["source_preprocessing_manifest"] == "metadata/preprocessing_manifest.json"
    assert m["detector_name"] == "FakeDetector" and m["detector_version"] == "fake-1.0"
    assert m["detector_config"]["confidence_threshold"] == 0.7 and "bbox_convention" in m["detector_config"]
    for fr in m["frames"]:
        for key in fd.REQUIRED_FRAME_KEYS:
            assert key in fr, key
        for det in fr["detections"]:
            for key in fd.REQUIRED_DETECTION_KEYS:
                assert key in det, key
    assert verify_run(run) == []


def test_detector_is_closed_only_when_owned(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    det = FakeDetector(one_face)
    detect_faces(run, config=cfg(), detector=det)
    assert det.closed is False                       # caller-supplied detectors are the caller's to close


def test_no_face_frames_are_recorded_not_dropped(tmp_path):
    run = make_pp_run(tmp_path, n=3)
    res = run_fake(run, lambda img, i: [D((100, 60, 220, 200))] if i == 1 else [])
    m = load_out(res)
    assert [f["status"] for f in m["frames"]] == ["success"] * 3
    assert [len(f["detections"]) for f in m["frames"]] == [0, 1, 0]
    assert m["frames_without_faces"] == 2 and m["frames_with_faces"] == 1 and m["total_faces_detected"] == 1
    assert m["frames"][0]["detections"] == [] and m["input_frame_count"] == len(m["frames"]) == 3
    assert verify_run(run) == []


def test_no_faces_anywhere_warns(tmp_path):
    run = make_pp_run(tmp_path, n=2)
    res = run_fake(run, lambda img, i: [])
    assert res.status == "complete" and res.total_faces_detected == 0
    assert any("no faces were detected" in w for w in load_out(res)["warnings"])
    assert not any(run.joinpath("faces").iterdir())


def test_multiple_faces_sorted_left_to_right_with_sequential_ids(tmp_path):
    run = make_pp_run(tmp_path, n=2)
    boxes = [(400, 50, 480, 150), (20, 60, 100, 160), (200, 40, 290, 150)]
    res = run_fake(run, lambda img, i: [D(b, 0.8 + 0.01 * k) for k, b in enumerate(boxes)])
    m = load_out(res)
    ids = [d["detection_id"] for f in m["frames"] for d in f["detections"]]
    assert ids == [f"DET_{i:06d}" for i in range(6)]
    assert [d["bbox_xyxy"][0] for d in m["frames"][0]["detections"]] == [20, 200, 400]
    assert m["total_faces_detected"] == 6
    assert verify_run(run) == []


# ------------------------------------------------- boxes: validity, clipping, rounding
def test_invalid_boxes_and_confidences_are_rejected_and_counted(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    nan, inf = float("nan"), float("inf")
    bad = [D((nan, 10, 50, 50)), D((10, 10, inf, 50)), D((50, 50, 10, 10)), D((30, 30, 30, 80)),
           D((700, 10, 800, 80)), D((-80, -80, -10, -10)), D((10, 10, 90, 90), 1.5), D((10, 10, 90, 90), nan),
           D((10, 10, 90, 90), -0.2), RawDetection(("a", 1, 2, 3), 0.9)]
    good = D((100, 100, 180, 200), 0.9)
    res = run_fake(run, lambda img, i: bad + [good])
    fr = load_out(res)["frames"][0]
    assert len(fr["detections"]) == 1 and fr["detections"][0]["bbox_xyxy"] == [100, 100, 180, 200]
    assert fr["rejected"]["invalid"] == 10 and fr["rejected"]["below_confidence"] == 0
    assert verify_run(run) == []


def test_boxes_touching_or_crossing_borders_are_clipped(tmp_path):
    run = make_pp_run(tmp_path, n=1, size=(640, 360))
    boxes = [D((-10, -5, 50, 40)), D((600, 330, 690, 400)), D((0, 100, 640, 200)), D((300, 0, 380, 360))]
    res = run_fake(run, lambda img, i: boxes)
    dets = {tuple(d["bbox_xyxy"]): d for d in load_out(res)["frames"][0]["detections"]}
    assert set(dets) == {(0, 0, 50, 40), (600, 330, 640, 360), (0, 100, 640, 200), (300, 0, 380, 360)}
    for (x1, y1, x2, y2), d in dets.items():
        assert (d["crop_width"], d["crop_height"]) == (x2 - x1, y2 - y1)
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360
    assert verify_run(run) == []


def test_float_boxes_round_outward_to_integer_pixels(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    res = run_fake(run, lambda img, i: [D((10.2, 20.7, 50.1, 60.9))])
    assert load_out(res)["frames"][0]["detections"][0]["bbox_xyxy"] == [10, 20, 51, 61]


def test_bbox_convention_is_exclusive_and_crop_matches_pixels(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    res = run_fake(run, lambda img, i: [D((410 - 300, 120 - 100, 520 - 300, 250 - 100))])   # 110 x 130
    det = load_out(res)["frames"][0]["detections"][0]
    x1, y1, x2, y2 = det["bbox_xyxy"]
    assert (det["crop_width"], det["crop_height"]) == (x2 - x1, y2 - y1) == (110, 130)
    img = read_img(run / "preprocessed" / "frame_000000.png")
    crop = read_img(res.output_root / det["face_crop_path"])
    assert np.array_equal(crop, img[y1:y2, x1:x2])


def test_crop_padding_is_modest_clipped_and_contains_the_box(tmp_path):
    run = make_pp_run(tmp_path, n=1, size=(640, 360))
    res = run_fake(run, lambda img, i: [D((100, 100, 200, 180)), D((0, 0, 60, 60)), D((600, 320, 640, 360))],
                   crop_padding_ratio=0.1)
    dets = load_out(res)["frames"][0]["detections"]
    by_box = {tuple(d["bbox_xyxy"]): d for d in dets}
    assert by_box[(100, 100, 200, 180)]["crop_bbox_xyxy"] == [90, 92, 210, 188]
    assert by_box[(0, 0, 60, 60)]["crop_bbox_xyxy"] == [0, 0, 66, 66]               # clipped at the corner
    assert by_box[(600, 320, 640, 360)]["crop_bbox_xyxy"] == [596, 316, 640, 360]
    for d in dets:
        cb, b = d["crop_bbox_xyxy"], d["bbox_xyxy"]
        assert cb[0] <= b[0] and cb[1] <= b[1] and cb[2] >= b[2] and cb[3] >= b[3]
        assert 0 <= cb[0] and 0 <= cb[1] and cb[2] <= 640 and cb[3] <= 360
        assert (d["crop_width"], d["crop_height"]) == (cb[2] - cb[0], cb[3] - cb[1])
    assert verify_run(run) == []


# ------------------------------------------------------------ thresholds and sizes
def test_confidence_threshold_behaviour(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    confs = [0.5, 0.69, 0.7, 0.95, float(np.float32(0.7))]
    script = lambda img, i: [D((10 + 100 * k, 10, 90 + 100 * k, 90), c) for k, c in enumerate(confs)]
    res = run_fake(run, script, confidence_threshold=0.7)
    fr = load_out(res)["frames"][0]
    assert [d["confidence"] for d in fr["detections"]] == [0.7, 0.95, 0.7]       # >= threshold kept (float32 0.7 too)
    assert fr["rejected"]["below_confidence"] == 2
    res = run_fake(run, script, confidence_threshold=0.0, existing_outputs="overwrite")
    assert len(load_out(res)["frames"][0]["detections"]) == 5
    res = run_fake(run, lambda img, i: [D((10, 10, 90, 90), 1.0), D((200, 10, 290, 90), 0.99)],
                   confidence_threshold=1.0, existing_outputs="overwrite")
    assert len(load_out(res)["frames"][0]["detections"]) == 1
    assert load_out(res)["rejected_totals"]["below_confidence"] == 1


def test_min_face_size_filter(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    script = lambda img, i: [D((10, 10, 20, 50)), D((100, 10, 120, 30)), D((200, 10, 300, 110))]   # 10x40, 20x20, 100x100
    fr = load_out(run_fake(run, script, min_face_size=20))["frames"][0]
    assert [d["bbox_xyxy"][0] for d in fr["detections"]] == [100, 200] and fr["rejected"]["below_min_size"] == 1
    fr = load_out(run_fake(run, script, min_face_size=0, existing_outputs="overwrite"))["frames"][0]
    assert len(fr["detections"]) == 3


# -------------------------------------------------------------- failure handling
def test_missing_corrupt_and_empty_images_fail_per_frame(tmp_path):
    run = make_pp_run(tmp_path, n=5)
    (run / "preprocessed" / "frame_000030.png").unlink()
    (run / "preprocessed" / "frame_000060.png").write_bytes(os.urandom(3000))
    (run / "preprocessed" / "frame_000090.png").write_bytes(b"")
    res = run_fake(run)
    m = load_out(res)
    assert res.status == "partial" and (res.frames_processed, res.frames_failed) == (2, 3)
    assert [f["status"] for f in m["frames"]] == ["success", "failed", "failed", "failed", "success"]
    assert "not found" in m["frames"][1]["error"] and "decoded" in m["frames"][2]["error"]
    ids = [d["detection_id"] for f in m["frames"] for d in f["detections"]]
    assert ids == ["DET_000000", "DET_000001"]                      # failed frames consumed no IDs
    assert m["frames"][1]["frame_id"] == "FRAME_000001" and m["frames"][1]["timestamp_ms"] == 1000
    assert verify_run(run) == []


def test_detector_exception_is_isolated_to_its_frame(tmp_path):
    run = make_pp_run(tmp_path, n=4)

    def script(img, i):
        if i == 1:
            raise RuntimeError("inference blew up")
        return [D((100, 60, 220, 200))]

    res = run_fake(run, script)
    m = load_out(res)
    assert res.status == "partial"
    assert [f["status"] for f in m["frames"]] == ["success", "failed", "success", "success"]
    assert "inference blew up" in m["frames"][1]["error"]
    assert [d["detection_id"] for f in m["frames"] for d in f["detections"]] == ["DET_000000", "DET_000001", "DET_000002"]
    assert verify_run(run) == []


def test_upstream_failed_frames_are_skipped_not_dropped(tmp_path):
    run = make_pp_run(tmp_path, n=4, failed=(1,))
    res = run_fake(run)
    m = load_out(res)
    assert res.status == "partial" and res.frames_skipped == 1
    sk = m["frames"][1]
    assert sk["status"] == "skipped" and sk["detections"] == [] and "upstream" in sk["error"]
    assert sk["frame_id"] == "FRAME_000001" and sk["timestamp_ms"] == 1000
    assert m["input_frame_count"] == 4 and m["frames_processed"] == 3
    assert any("partial" in w for w in m["warnings"])
    assert verify_run(run) == []


def test_all_frames_failing_is_failed_but_manifest_is_written(tmp_path):
    run = make_pp_run(tmp_path, n=2)
    for p in (run / "preprocessed").iterdir():
        p.unlink()
    res = run_fake(run)
    assert res.status == "failed" and res.error_type == "NoFramesProcessedError"
    m = load_out(res)
    assert m["processing_status"] == "failed" and all(f["error"] for f in m["frames"])
    assert verify_run(run) == []


def test_crop_encoding_failure_fails_the_frame_and_leaves_no_orphans(tmp_path, monkeypatch):
    run = make_pp_run(tmp_path, n=3)
    real = cv2.imencode
    state = {"n": 0}

    def flaky(ext, img, params=None):
        state["n"] += 1
        return (False, None) if state["n"] == 2 else real(ext, img, params if params is not None else [])

    monkeypatch.setattr(fd.cv2, "imencode", flaky)
    res = run_fake(run, lambda img, i: [D((10, 10, 90, 90)), D((200, 10, 290, 90))])
    monkeypatch.undo()
    m = load_out(res)
    assert [f["status"] for f in m["frames"]] == ["failed", "success", "success"]
    assert "could not encode crop" in m["frames"][0]["error"]
    assert [d["detection_id"] for f in m["frames"] for d in f["detections"]] == [f"DET_{i:06d}" for i in range(4)]
    assert verify_run(run) == []                                   # includes the orphan-crop check


def test_unsafe_processed_paths_fail_per_frame(tmp_path):
    run = make_pp_run(tmp_path, n=3)
    mp = run / "metadata" / "preprocessing_manifest.json"
    m = json.loads(mp.read_text())
    (tmp_path / "secret.png").write_bytes(b"x")
    m["frames"][0]["processed_image_path"] = "../secret.png"
    m["frames"][1]["processed_image_path"] = str(tmp_path / "secret2.png")
    mp.write_text(json.dumps(m))
    out = load_out(run_fake(run))["frames"]
    assert [f["status"] for f in out] == ["failed", "failed", "success"]
    assert all("unsafe" in f["error"] or "outside" in f["error"] for f in out[:2])


def test_invalid_input_manifests_fail_cleanly(tmp_path):
    def broken(mutate, rid):
        run = make_pp_run(tmp_path, n=2, run_id=rid)
        mp = run / "metadata" / "preprocessing_manifest.json"
        m = json.loads(mp.read_text())
        mutate(m)
        mp.write_text(json.dumps(m))
        return run

    cases = {
        "nokey": lambda m: m.pop("frames"),
        "schema": lambda m: m.update(schema_version="9.9"),
        "failedstatus": lambda m: m.update(processing_status="failed"),
        "empty": lambda m: m.update(frames=[]),
        "dupid": lambda m: m["frames"][1].update(frame_id="FRAME_000000"),
        "nots": lambda m: m["frames"][0].pop("timestamp_ms"),
        "strts": lambda m: m["frames"][0].update(timestamp_ms="1000"),
        "badstatus": lambda m: m["frames"][0].update(status="weird"),
        "nopath": lambda m: m["frames"][0].update(processed_image_path=None),
    }
    for name, mutate in cases.items():
        run = broken(mutate, "r_" + name)
        res = run_fake(run)
        assert res.status == "failed" and res.error_type == "ManifestError", name
        assert not (run / "faces").exists(), name
        assert not (run / "metadata" / "detection_manifest.json").exists(), name
    run = make_pp_run(tmp_path, n=1, run_id="r_badjson")
    (run / "metadata" / "preprocessing_manifest.json").write_text("{nope")
    assert run_fake(run).error_type == "ManifestError"
    run = make_pp_run(tmp_path, n=1, run_id="r_gone")
    (run / "metadata" / "preprocessing_manifest.json").unlink()
    assert run_fake(run).error_type == "ManifestError"


def test_config_validation(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    bad = [dict(confidence_threshold=-0.1), dict(confidence_threshold=1.5), dict(confidence_threshold=float("nan")),
           dict(nms_threshold=0), dict(top_k=0), dict(min_face_size=-1), dict(min_face_size=1.5),
           dict(crop_padding_ratio=-0.1), dict(crop_padding_ratio=2), dict(device="tpu"), dict(image_format="bmp"),
           dict(jpeg_quality=0), dict(existing_outputs="skip"), dict(detector="retinaface"), dict(top_k=True)]
    for kw in bad:
        res = detect_faces(run, config=kw, detector=FakeDetector(one_face))
        assert res.status == "failed" and res.error_type == "ConfigError", kw
    assert detect_faces(run, config={"nonsense": 1}).error_type == "ConfigError"
    assert detect_faces(run, config=7).error_type == "ConfigError"
    assert detect_faces(tmp_path / "nope").error_type == "ConfigError"
    assert detect_faces(None).error_type == "ConfigError"
    assert not (run / "faces").exists()


# ------------------------------------------------------------------ traceability
def test_metadata_traceability_and_original_frame_mapping(tmp_path):
    run = make_pp_run(tmp_path, n=3, timestamps=[111, 2222, 33333], indices=[5, 77, 1234],
                      size=(640, 360), orig=(1920, 1080))
    res = run_fake(run, lambda img, i: [D((100, 60, 220, 200))])
    m = load_out(res)
    assert [(f["frame_id"], f["source_frame_index"], f["timestamp_ms"]) for f in m["frames"]] == [
        ("FRAME_000000", 5, 111), ("FRAME_000001", 77, 2222), ("FRAME_000002", 1234, 33333)]
    assert m["source_video_id"] == "VID_ABC123" and m["source_video"] == "cam.mp4"
    assert m["frames"][2]["original_image_path"] == "frames/frame_001234.jpg"
    assert m["frames"][0]["processed_image_path"] == "preprocessed/frame_000005.png"
    det = m["frames"][0]["detections"][0]
    assert det["bbox_xyxy_original_frame"] == [300.0, 180.0, 660.0, 600.0]       # x3 scale (640->1920)
    flat = list(fd.iter_detections(m))
    assert [d["detection_id"] for d in flat] == ["DET_000000", "DET_000001", "DET_000002"]
    assert flat[1]["frame_id"] == "FRAME_000001" and flat[1]["timestamp_ms"] == 2222
    assert set(flat[0]) == {"detection_id", "frame_id", "source_frame_index", "timestamp_ms",
                            "bbox_xyxy", "confidence", "face_crop_path"}


def test_module4_iteration_pattern_skips_failed_and_zero_face_frames(tmp_path):
    run = make_pp_run(tmp_path, n=4, failed=(0,))
    res = run_fake(run, lambda img, i: [] if i == 0 else [D((10, 10, 90, 90))])
    m = load_out(res)
    flat = list(fd.iter_detections(m))
    assert [d["frame_id"] for d in flat] == ["FRAME_000002", "FRAME_000003"]
    for d in flat:
        assert (res.output_root / d["face_crop_path"]).is_file()


def test_crops_exist_decode_and_match_dimensions_jpg(tmp_path):
    run = make_pp_run(tmp_path, n=2, fmt="jpg")
    res = run_fake(run, image_format="jpg", crop_padding_ratio=0.15)
    for fr in load_out(res)["frames"]:
        for det in fr["detections"]:
            crop = read_img(res.output_root / det["face_crop_path"])
            assert crop is not None and (crop.shape[1], crop.shape[0]) == (det["crop_width"], det["crop_height"])
            assert det["face_crop_path"].endswith(".jpg") and not os.path.isabs(det["face_crop_path"])
    assert verify_run(run) == []


# ------------------------------------------------- existing outputs, determinism
def test_existing_output_refused_by_default_and_overwrite_leaves_no_stale_files(tmp_path):
    run = make_pp_run(tmp_path, n=3)
    run_fake(run, lambda img, i: [D((10, 10, 90, 90)), D((200, 10, 290, 90))])
    before = hash_tree(run / "faces")
    manifest_before = sha_file(run / "metadata" / "detection_manifest.json")
    res = run_fake(run)
    assert res.status == "failed" and res.error_type == "OutputExistsError"
    assert hash_tree(run / "faces") == before
    assert sha_file(run / "metadata" / "detection_manifest.json") == manifest_before

    res = run_fake(run, lambda img, i: [D((10, 10, 90, 90))] if i == 0 else [], existing_outputs="overwrite")
    assert res.status == "complete" and res.total_faces_detected == 1
    assert sorted(p.name for p in (run / "faces").iterdir()) == ["DET_000000.png"]        # 5 old crops gone
    assert any("overwrote" in w for w in load_out(res)["warnings"])
    assert verify_run(run) == []


def test_repeatable_deterministic_output_and_no_duplicates_on_retry(tmp_path):
    run = make_pp_run(tmp_path, n=3)
    script = lambda img, i: [D((300, 50, 380, 150), 0.88), D((20, 60, 100, 160), 0.91)]
    a = detect_faces(run, output_dir=tmp_path / "A", config=cfg(), detector=FakeDetector(script))
    b = detect_faces(run, output_dir=tmp_path / "B", config=cfg(), detector=FakeDetector(script))
    assert load_out(a)["frames"] == load_out(b)["frames"]
    assert hash_tree(tmp_path / "A" / "faces") == hash_tree(tmp_path / "B" / "faces")
    for _ in range(2):                                                  # "retry": overwrite twice
        r = detect_faces(run, config=cfg(existing_outputs="overwrite"), detector=FakeDetector(script))
    ids = [d["detection_id"] for f in load_out(r)["frames"] for d in f["detections"]]
    assert ids == [f"DET_{i:06d}" for i in range(6)] and len(set(ids)) == 6
    assert len(list((run / "faces").iterdir())) == 6


def test_separate_output_dir_keeps_run_dir_untouched(tmp_path):
    run = make_pp_run(tmp_path, n=2)
    before = hash_tree(run)
    out = tmp_path / "elsewhere" / "det"
    res = detect_faces(run, output_dir=out, config=cfg(), detector=FakeDetector(one_face))
    assert res.status == "complete" and res.output_root == out
    assert hash_tree(run) == before
    m = load_out(res)
    assert m["source_run_dir"] == "../../runA" and m["source_preprocessing_manifest"].startswith("../../runA/")
    assert not os.path.isabs(m["frames"][0]["detections"][0]["face_crop_path"])
    assert verify_run(out) == []


def test_refuses_inputs_located_inside_faces_dir(tmp_path):
    run = make_pp_run(tmp_path, n=1)
    (run / "faces").mkdir()
    (run / "preprocessed" / "frame_000000.png").rename(run / "faces" / "frame_000000.png")
    mp = run / "metadata" / "preprocessing_manifest.json"
    m = json.loads(mp.read_text())
    m["frames"][0]["processed_image_path"] = "faces/frame_000000.png"
    mp.write_text(json.dumps(m))
    res = run_fake(run, existing_outputs="overwrite")
    assert res.status == "failed" and res.error_type == "ConfigError"
    assert (run / "faces" / "frame_000000.png").is_file()


# -------------------------------------------------------------- verifier
def test_verify_run_catches_tampering(tmp_path):
    run = make_pp_run(tmp_path, n=2)
    res = run_fake(run, lambda img, i: [D((10, 10, 90, 90)), D((200, 10, 290, 90))])
    assert verify_run(run) == []
    faces = run / "faces"
    (faces / "DET_000001.png").unlink()
    assert any("crop file missing" in p for p in verify_run(run))
    (faces / "DET_000001.png").write_bytes(cv2.imencode(".png", rand_image(90, 80, 99))[1].tobytes())
    assert any("pixels do not match" in p for p in verify_run(run))
    (faces / "DET_000009.png").write_bytes(b"orphan")
    assert any("not referenced" in p for p in verify_run(run))
    (faces / "DET_000009.png").unlink()
    mp = run / "metadata" / "detection_manifest.json"
    m = json.loads(mp.read_text())
    m["frames"][0]["detections"][0]["bbox_xyxy"] = [10, 10, 9999, 90]
    m["frames"][1]["detections"][0]["detection_id"] = "DET_000000"
    m["frames"][1]["timestamp_ms"] += 3
    m["total_faces_detected"] += 1
    mp.write_text(json.dumps(m))
    problems = verify_run(run)
    assert any("invalid or outside" in p for p in problems)
    assert any("expected id" in p for p in problems)
    assert any("timestamp_ms" in p for p in problems)
    assert any("total_faces_detected" in p for p in problems)
    assert verify_run(tmp_path / "nothing") != []


# ------------------------------------------- YuNet adapter (fake cv2.FaceDetectorYN)
class FakeYNInstance:
    def __init__(self, faces):
        self.faces, self.sizes = faces, []

    def setInputSize(self, size):
        self.sizes.append(tuple(size))

    def detect(self, image):
        return 1, self.faces


class FakeYN:
    """Replaces cv2.FaceDetectorYN; records create() arguments."""
    faces = None
    created = []
    error = None

    @staticmethod
    def create(model, config, input_size, score, nms, top_k, backend, target):
        if FakeYN.error is not None:
            raise FakeYN.error
        inst = FakeYNInstance(FakeYN.faces)
        FakeYN.created.append({"model": model, "config": config, "input_size": input_size, "score": score,
                               "nms": nms, "top_k": top_k, "backend": backend, "target": target, "inst": inst})
        return inst


def reset_fakeyn(faces=None, error=None):
    FakeYN.faces, FakeYN.error, FakeYN.created = faces, error, []


def fake_model(tmp_path, content=None):
    p = tmp_path / "fake_yunet.onnx"
    p.write_bytes(content if content is not None else b"FAKE-ONNX-BYTES" * 100)
    return p


YN_ROW = [100, 50, 60, 80, 110, 70, 140, 70, 125, 90, 112, 110, 138, 110, 0.93]


def test_yunet_adapter_parses_documented_output_layout(tmp_path, monkeypatch):
    reset_fakeyn(np.array([YN_ROW, [10, 20, 30, 40] + [0] * 10 + [0.5]], dtype=np.float32))
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    model = fake_model(tmp_path)
    det = fd.YuNetDetector(model, 0.3, 0.3, 5000, "cpu")
    out = det.detect(np.zeros((360, 640, 3), np.uint8))
    assert len(out) == 2
    assert out[0].bbox_xyxy == (100.0, 50.0, 160.0, 130.0)                       # x, y, x+w, y+h
    assert out[0].confidence == pytest.approx(0.93, rel=1e-5)
    assert out[0].landmarks[0] == (110.0, 70.0) and len(out[0].landmarks) == 5
    assert out[1].confidence == pytest.approx(0.5, rel=1e-5)
    created = FakeYN.created[0]
    assert created["model"] == str(model) and created["config"] == "" and created["score"] == 0.3
    assert (created["nms"], created["top_k"]) == (0.3, 5000)
    assert (created["backend"], created["target"]) == (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
    inst = created["inst"]
    det.detect(np.zeros((360, 640, 3), np.uint8))
    det.detect(np.zeros((480, 800, 3), np.uint8))
    assert inst.sizes == [(640, 360), (800, 480)]                                 # (w, h), only on size change


def test_yunet_adapter_handles_no_faces_none(tmp_path, monkeypatch):
    reset_fakeyn(None)
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    det = fd.YuNetDetector(fake_model(tmp_path), 0.3, 0.3, 5000, "cpu")
    assert det.detect(np.zeros((100, 100, 3), np.uint8)) == []


def test_yunet_end_to_end_records_model_identity(tmp_path, monkeypatch):
    reset_fakeyn(np.array([YN_ROW], dtype=np.float32))
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    model = fake_model(tmp_path)
    run = make_pp_run(tmp_path, n=2)
    res = detect_faces(run, config=FaceDetectionConfig(model_path=model, image_format="png", min_face_size=0))
    m = load_out(res)
    assert res.status == "complete" and m["detector_name"] == "YuNet"
    c = m["detector_config"]
    assert c["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert c["model_file"] == "fake_yunet.onnx" and c["internal_score_threshold"] == 0.3
    assert "OpenCV" in m["detector_version"]
    assert m["frames"][0]["detections"][0]["landmarks_xy"][0] == [110.0, 70.0]
    assert verify_run(run) == []


def test_yunet_model_problems_fail_clearly_without_touching_old_outputs(tmp_path, monkeypatch):
    run = make_pp_run(tmp_path, n=2)
    run_fake(run)
    before = hash_tree(run / "faces")
    manifest_before = sha_file(run / "metadata" / "detection_manifest.json")
    reset_fakeyn(None)
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    lfs = fake_model(tmp_path, b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12345\n")
    cases = [(tmp_path / "missing.onnx", "not found"), (lfs, "not a valid model"),
             (fake_model(tmp_path, b"tiny"), "not a valid model")]
    for model, text in cases:
        res = detect_faces(run, config=FaceDetectionConfig(model_path=model, existing_outputs="overwrite"))
        assert res.status == "failed" and res.error_type == "DetectorError" and text in res.error
        assert "never downloaded automatically" in res.error
    reset_fakeyn(error=cv2.error("bad onnx"))
    res = detect_faces(run, config=FaceDetectionConfig(model_path=fake_model(tmp_path), existing_outputs="overwrite"))
    assert res.error_type == "DetectorError" and "could not load" in res.error
    assert hash_tree(run / "faces") == before                                    # old output untouched
    assert sha_file(run / "metadata" / "detection_manifest.json") == manifest_before


def test_cuda_requested_but_unavailable_is_an_error_not_a_silent_fallback(tmp_path, monkeypatch):
    class NoCuda:
        @staticmethod
        def getCudaEnabledDeviceCount():
            return 0

    reset_fakeyn(None)
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    monkeypatch.setattr(fd.cv2, "cuda", NoCuda)
    with pytest.raises(fd.DetectorError):
        fd.YuNetDetector(fake_model(tmp_path), 0.3, 0.3, 5000, "cuda")


def test_model_path_resolution_order(tmp_path):
    default = fd._resolve_model_path(FaceDetectionConfig())
    assert default.name == fd.DEFAULT_MODEL_FILENAME and default.parent.name == "models"
    old = os.environ.get(fd.MODEL_ENV_VAR)
    try:
        os.environ[fd.MODEL_ENV_VAR] = str(tmp_path / "env.onnx")
        assert fd._resolve_model_path(FaceDetectionConfig()) == tmp_path / "env.onnx"
        assert fd._resolve_model_path(FaceDetectionConfig(model_path=tmp_path / "cfg.onnx")) == tmp_path / "cfg.onnx"
    finally:
        if old is None:
            os.environ.pop(fd.MODEL_ENV_VAR, None)
        else:
            os.environ[fd.MODEL_ENV_VAR] = old


def test_check_model_function(tmp_path, monkeypatch):
    reset_fakeyn(np.array([YN_ROW], dtype=np.float32))
    monkeypatch.setattr(fd.cv2, "FaceDetectorYN", FakeYN)
    model = fake_model(tmp_path)
    info = fd.check_model({"model_path": model})
    assert info["ok"] and info["detector"] == "YuNet" and info["kept_detections"] == 1
    assert info["detector_config"]["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    img = tmp_path / "photo.png"
    img.write_bytes(cv2.imencode(".png", rand_image(320, 240, 1))[1].tobytes())
    assert fd.check_model({"model_path": model}, img)["image_size"] == [320, 240]
    with pytest.raises(fd.ConfigError):
        fd.check_model({"model_path": model}, tmp_path / "nope.png")
    with pytest.raises(fd.DetectorError):
        fd.check_model({"model_path": tmp_path / "missing.onnx"})


# ------------------------------------------------- preview, schema, logging, CLI
def test_preview_image(tmp_path):
    run = make_pp_run(tmp_path, n=4)
    run_fake(run, lambda img, i: [D((100, 60, 220, 200), 0.91, ((120, 90), (180, 90), (150, 120), (125, 160), (175, 160)))])
    out = fd.make_preview(run, max_frames=3)
    assert out == run / "preview" / "detections_preview.jpg" and out.is_file()
    img = read_img(out)
    assert img is not None and img.shape[1] >= 640
    run2 = make_pp_run(tmp_path, n=2, run_id="runB")
    run_fake(run2, lambda img, i: [])
    assert fd.make_preview(run2).is_file()                     # no detections: still previews the frames
    with pytest.raises(fd.DetectionError):
        fd.make_preview(tmp_path / "nothing")


def test_schema_file_matches_manifest_contract(tmp_path):
    schema = json.loads((Path(fd.__file__).parent / "detection_manifest.schema.json").read_text())
    run = make_pp_run(tmp_path, n=2)
    m = load_out(run_fake(run))
    assert set(schema["required"]) == set(fd.REQUIRED_MANIFEST_KEYS) <= set(m)
    fschema = schema["properties"]["frames"]["items"]
    assert set(fschema["required"]) == set(fd.REQUIRED_FRAME_KEYS) <= set(m["frames"][0])
    dschema = fschema["properties"]["detections"]["items"]
    assert set(dschema["required"]) == set(fd.REQUIRED_DETECTION_KEYS) <= set(m["frames"][0]["detections"][0])


def test_logging_summary(tmp_path, caplog):
    run = make_pp_run(tmp_path, n=3)
    with caplog.at_level(logging.INFO, logger="trace_ai.face_detection"):
        run_fake(run)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "input=3" in text and "processed=3" in text and "faces=3" in text and "duration=" in text


def test_cli_exit_codes_verify_preview_and_check(tmp_path, capsys):
    run = make_pp_run(tmp_path, n=3)
    with registry(lambda c: FakeDetector(one_face)):
        assert fd.main(["--run-dir", str(run), "--preview", "--padding", "0", "--min-face-size", "0"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "complete" and payload["total_faces_detected"] == 3
        assert Path(payload["preview_image"]).is_file()
        assert fd.main(["--verify-run", str(run)]) == 0
        assert json.loads(capsys.readouterr().out)["verified"] is True
        assert fd.main(["--run-dir", str(run)]) == 1                                   # outputs exist
        capsys.readouterr()
        assert fd.main(["--run-dir", str(run), "--existing", "overwrite", "--confidence", "7"]) == 2
        capsys.readouterr()
        (run / "preprocessed" / "frame_000030.png").unlink()
        assert fd.main(["--run-dir", str(run), "--existing", "overwrite"]) == 3
        capsys.readouterr()
        assert fd.main(["--make-preview", str(run)]) == 0
        capsys.readouterr()
        assert fd.main(["--check-model"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
    assert fd.main(["--check-model", "--model", str(tmp_path / "missing.onnx")]) == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "DetectorError"
    with pytest.raises(SystemExit):
        fd.main([])


# ------------------------------------------- integration and optional real-data tests
def _sibling(name):
    return Path(__file__).resolve().parents[2] / name


def test_integration_with_real_module1_and_module2(tmp_path):
    m1 = _sibling("module1_frame_extraction") / "frame_extraction.py"
    m2 = _sibling("module2_preprocessing") / "preprocessing.py"
    if not (m1.is_file() and m2.is_file()):
        pytest.skip("Modules 1 and 2 not found next to Module 3")
    video = tmp_path / "scene.avi"
    w, h = 960, 540
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(30):
        vw.write(rand_image(w, h, i))
    vw.release()
    out = tmp_path / "outputs"
    p1 = subprocess.run([sys.executable, str(m1), "--video", str(video), "--interval", "1", "--output-dir", str(out),
                         "--run-id", "int1"], capture_output=True, text=True)
    assert p1.returncode == 0, p1.stderr
    p2 = subprocess.run([sys.executable, str(m2), "--run-dir", str(out / "int1"), "--max-width", "480",
                         "--max-height", "270", "--image-format", "png"], capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr
    run = out / "int1"
    res = detect_faces(run, config=cfg(), detector=FakeDetector(lambda img, i: [D((50, 40, 150, 160))] if i != 1 else []))
    assert res.status == "complete" and res.total_faces_detected == 2
    m = load_out(res)
    pp = json.loads((run / "metadata" / "preprocessing_manifest.json").read_text())
    f1 = json.loads((run / "metadata" / "frame_manifest.json").read_text())
    assert [(f["frame_id"], f["source_frame_index"], f["timestamp_ms"]) for f in m["frames"]] == \
           [(f["frame_id"], f["source_frame_index"], f["timestamp_ms"]) for f in f1["frames"]]
    assert m["source_video_id"] == f1["source_video_id"] == pp["source_video_id"]
    assert m["frames"][0]["detections"][0]["bbox_xyxy_original_frame"] == [100.0, 80.0, 300.0, 320.0]   # x2 (480->960)
    assert verify_run(run) == []


def test_real_face_photo_with_standin_detector_if_skimage_available(tmp_path):
    try:
        from skimage import data
        photo = data.astronaut()                       # public-domain NASA portrait bundled with scikit-image
    except Exception:
        pytest.skip("scikit-image (and its bundled sample photo) not available")
    from standin_haar_detector import HaarStandInDetector
    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    run = make_pp_run(tmp_path, n=1, size=(bgr.shape[1], bgr.shape[0]), orig=(bgr.shape[1], bgr.shape[0]))
    (run / "preprocessed" / "frame_000000.png").write_bytes(cv2.imencode(".png", bgr)[1].tobytes())
    res = detect_faces(run, config=FaceDetectionConfig(image_format="png"), detector=HaarStandInDetector())
    m = load_out(res)
    dets = m["frames"][0]["detections"]
    assert res.status == "complete" and len(dets) >= 1
    for d in dets:
        crop = read_img(res.output_root / d["face_crop_path"])
        assert crop is not None and (crop.shape[1], crop.shape[0]) == (d["crop_width"], d["crop_height"])
    assert verify_run(run) == []


def test_real_yunet_model_if_available(tmp_path):
    model = fd._resolve_model_path(FaceDetectionConfig())
    if not model.is_file():
        pytest.skip(f"YuNet model not found at {model}; see models/README.md")
    info = fd.check_model({"model_path": model})                       # blank image: must load and run, 0 faces
    assert info["ok"] and info["kept_detections"] == 0
    sample = os.environ.get("TRACE_AI_SAMPLE_IMAGE")
    if sample:
        found = fd.check_model({"model_path": model, "confidence_threshold": 0.5}, sample)
        assert found["kept_detections"] >= 1, "YuNet found no face in TRACE_AI_SAMPLE_IMAGE"
