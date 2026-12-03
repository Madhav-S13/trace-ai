"""Tests for TRACE-AI Module 2. Run from the module directory: ``pytest``.

Inputs are small synthetic runs written in Module 1's manifest format (so these tests do
not import Module 1). One integration test calls the real Module 1 CLI if it is found
next to this module; otherwise it is skipped.
"""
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

import preprocessing as pp
from preprocessing import PreprocessingConfig, preprocess_frames, verify_run


# ----------------------------------------------------------------------- helpers
def make_image(w, h, i=0, noise=0.0, base=None):
    """Smooth gradient + a block whose position depends on i (+ optional gaussian noise)."""
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    img = np.stack([x + 0 * y, y + 0 * x, (x + y) / 2], axis=2)
    if base is not None:
        img = np.full((h, w, 3), base, dtype=np.float32)
    bx = int((i * 40) % max(1, w - 40))
    img[h // 4: h // 4 + max(4, h // 5), bx: bx + 40] = 255
    if noise:
        rng = np.random.default_rng(i)
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_run(tmp_path, n=4, size=(1920, 1080), fmt="jpg", timestamps=None, indices=None,
             run_id="runA", noise=0.0, base=None, status="success", sizes=None):
    """Create <tmp>/<run_id>/ with frames/ and metadata/frame_manifest.json like Module 1."""
    run_dir = tmp_path / run_id
    (run_dir / "frames").mkdir(parents=True)
    (run_dir / "metadata").mkdir()
    frames = []
    for k in range(n):
        idx = indices[k] if indices else k * 30
        ts = timestamps[k] if timestamps else k * 1000
        w, h = sizes[k] if sizes else size
        name = f"frame_{idx:06d}.{fmt}"
        ok, buf = cv2.imencode("." + fmt, make_image(w, h, k, noise, base))
        assert ok
        (run_dir / "frames" / name).write_bytes(buf.tobytes())
        frames.append({"frame_id": f"FRAME_{k:06d}", "source_frame_index": idx, "timestamp_ms": ts,
                       "image_path": f"frames/{name}", "width": w, "height": h})
    manifest = {"schema_version": "1.0", "run_id": run_id, "source_video": "cam.mp4",
                "source_video_id": "VID_ABC", "video_fps": 30.0, "video_frame_count": n * 30,
                "video_width": size[0], "video_height": size[1], "reported_duration_ms": n * 1000,
                "sampling_interval_seconds": 1.0, "extraction_status": status,
                "extracted_frame_count": n, "frames": frames}
    (run_dir / "metadata" / "frame_manifest.json").write_text(json.dumps(manifest))
    return run_dir


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hash_tree(d):
    return {str(p.relative_to(d)): sha_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def load_out(result):
    return json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))


def read_img(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------- manifest loading / basics
def test_loads_manifest_and_processes_all_frames(tmp_path):
    run = make_run(tmp_path, n=4)
    res = preprocess_frames(run)
    assert res.status == "complete" and res.ok
    assert (res.input_frame_count, res.processed_frame_count, res.failed_frame_count) == (4, 4, 0)
    assert res.manifest_path == run / "metadata" / "preprocessing_manifest.json"
    m = load_out(res)
    for key in pp.REQUIRED_MANIFEST_KEYS:
        assert key in m, key
    assert m["schema_version"] == "1.0" and m["run_id"] == "runA"
    assert m["processing_status"] == "complete"
    assert m["source_manifest_path"] == "metadata/frame_manifest.json"
    assert m["preprocessing_config"]["max_width"] == 1280
    assert m["source_video_id"] == "VID_ABC"
    for rec in m["frames"]:
        for key in pp.REQUIRED_FRAME_KEYS:
            assert key in rec, key
    assert verify_run(run) == []


def test_default_run_with_explicit_manifest_path(tmp_path):
    run = make_run(tmp_path, n=2)
    res = preprocess_frames(run, frame_manifest_path=run / "metadata" / "frame_manifest.json")
    assert res.status == "complete"


def test_metadata_preserved_and_timestamps_not_taken_from_filenames(tmp_path):
    # timestamps deliberately inconsistent with filenames/indices: they must be copied verbatim
    run = make_run(tmp_path, n=3, timestamps=[111, 2222, 33333], indices=[5, 77, 1234])
    res = preprocess_frames(run)
    src = json.loads((run / "metadata" / "frame_manifest.json").read_text())["frames"]
    out = load_out(res)["frames"]
    assert [r["frame_id"] for r in out] == [s["frame_id"] for s in src]
    assert [r["source_frame_index"] for r in out] == [5, 77, 1234]
    assert [r["timestamp_ms"] for r in out] == [111, 2222, 33333]
    assert [r["original_image_path"] for r in out] == [s["image_path"] for s in src]
    assert [r["processed_image_path"] for r in out] == [
        "preprocessed/frame_000005.jpg", "preprocessed/frame_000077.jpg", "preprocessed/frame_001234.jpg"]


def test_source_partial_status_is_carried_with_warning(tmp_path):
    run = make_run(tmp_path, n=2, status="partial")
    res = preprocess_frames(run)
    m = load_out(res)
    assert m["source_extraction_status"] == "partial"
    assert any("partial" in w for w in m["warnings"])


# ---------------------------------------------------------- resize / dimensions
def test_pure_target_size_rules():
    f = pp.compute_target_size
    assert f(1920, 1080, 1280, 720) == (1280, 720)
    assert f(1280, 720, 1280, 720) == (1280, 720)         # already fits
    assert f(320, 240, 1280, 720) == (320, 240)            # never upscale
    assert f(1000, 2000, 1280, 720) == (360, 720)          # portrait limited by height
    assert f(1920, 1080, 960, None) == (960, 540)          # width only
    assert f(1920, 1080, None, 270) == (480, 270)          # height only
    assert f(1920, 1080, None, None) == (1920, 1080)       # no limits
    assert f(4000, 2, 1280, 720) == (1280, 1)              # never collapses to zero
    for w, h, mw, mh in [(1921, 1081, 1280, 720), (999, 777, 500, 500), (1234, 567, 800, 450)]:
        nw, nh = f(w, h, mw, mh)
        assert 1 <= nw <= mw and 1 <= nh <= mh
        assert abs(nw / nh - w / h) / (w / h) < 0.01     # aspect preserved (rounding only)
    with pytest.raises(ValueError):
        f(0, 10, 100, 100)


def test_resize_output_dimensions_and_aspect_ratio(tmp_path):
    run = make_run(tmp_path, n=3, sizes=[(1920, 1080), (1000, 2000), (320, 240)])
    res = preprocess_frames(run)
    recs = load_out(res)["frames"]
    assert [(r["processed_width"], r["processed_height"]) for r in recs] == [(1280, 720), (360, 720), (320, 240)]
    assert [r["operations_applied"] for r in recs] == [["resize"], ["resize"], []]
    for r in recs:
        img = read_img(res.output_root / r["processed_image_path"])
        assert (img.shape[1], img.shape[0]) == (r["processed_width"], r["processed_height"])
        assert abs(r["processed_width"] / r["processed_height"]
                   - r["original_width"] / r["original_height"]) < 0.01


def test_resize_uses_area_interpolation_exactly(tmp_path):
    run = make_run(tmp_path, n=1, size=(800, 600), fmt="png")
    res = preprocess_frames(run, config=PreprocessingConfig(max_width=400, max_height=400, image_format="png"))
    orig = read_img(run / "frames" / "frame_000000.png")
    expected = cv2.resize(orig, (400, 300), interpolation=cv2.INTER_AREA)
    got = read_img(res.output_root / "preprocessed" / "frame_000000.png")
    assert np.array_equal(got, expected)


def test_no_operations_means_byte_identical_copy(tmp_path):
    run = make_run(tmp_path, n=2, size=(640, 480))            # fits within limits, jpg -> jpg
    res = preprocess_frames(run)
    for r in load_out(res)["frames"]:
        assert r["operations_applied"] == []
        assert sha_file(run / r["original_image_path"]) == sha_file(run / r["processed_image_path"])


def test_png_output_format(tmp_path):
    run = make_run(tmp_path, n=2, size=(640, 480))
    res = preprocess_frames(run, config=PreprocessingConfig(image_format="png"))
    recs = load_out(res)["frames"]
    assert all(r["processed_image_path"].endswith(".png") for r in recs)
    assert verify_run(run) == []


# --------------------------------------------------------------- enhancement
def test_enhancement_disabled_by_default(tmp_path):
    cfg = PreprocessingConfig()
    assert cfg.denoise is False and cfg.brightness_contrast is False
    run = make_run(tmp_path, n=1)
    m = load_out(preprocess_frames(run))
    ops = m["frames"][0]["operations_applied"]
    assert "denoise" not in ops and "brightness_contrast" not in ops
    assert m["preprocessing_config"]["denoise"]["enabled"] is False
    assert m["preprocessing_config"]["brightness_contrast"]["enabled"] is False


def test_brightness_contrast_changes_pixels_as_configured(tmp_path):
    run = make_run(tmp_path, n=1, size=(200, 100), fmt="png", base=100)
    cfg = PreprocessingConfig(image_format="png", brightness_contrast=True,
                              contrast_alpha=1.5, brightness_beta=10)
    res = preprocess_frames(run, config=cfg)
    rec = load_out(res)["frames"][0]
    assert rec["operations_applied"] == ["brightness_contrast"]
    orig = read_img(run / "frames" / "frame_000000.png")
    got = read_img(res.output_root / rec["processed_image_path"])
    assert np.array_equal(got, cv2.convertScaleAbs(orig, alpha=1.5, beta=10))
    assert got[0, 0, 0] == 160                                    # 100*1.5 + 10


def test_denoise_reduces_noise_and_keeps_size(tmp_path):
    run = make_run(tmp_path, n=1, size=(160, 120), fmt="png", noise=25, base=128)
    res = preprocess_frames(run, config=PreprocessingConfig(
        image_format="png", denoise=True, denoise_strength=10))
    rec = load_out(res)["frames"][0]
    assert rec["operations_applied"] == ["denoise"]
    orig = read_img(run / "frames" / "frame_000000.png")
    den = read_img(res.output_root / rec["processed_image_path"])
    assert den.shape == orig.shape
    flat = (slice(60, 100), slice(10, 50))                     # region away from the white block
    assert den[flat].std() < orig[flat].std() * 0.7


def test_operation_order_and_noop_brightness_warning(tmp_path):
    run = make_run(tmp_path, n=1, size=(400, 300))
    res = preprocess_frames(run, config=PreprocessingConfig(
        max_width=200, max_height=200, denoise=True, brightness_contrast=True,
        contrast_alpha=1.2, brightness_beta=5))
    assert load_out(res)["frames"][0]["operations_applied"] == ["resize", "denoise", "brightness_contrast"]
    run2 = make_run(tmp_path, n=1, size=(400, 300), run_id="runB")
    res2 = preprocess_frames(run2, config=PreprocessingConfig(brightness_contrast=True))
    rec = load_out(res2)["frames"][0]
    assert "brightness_contrast" not in rec["operations_applied"]
    assert any("no-op" in w for w in rec["warnings"])


# ------------------------------------------------------------ failure handling
def test_missing_image_gives_partial_and_others_continue(tmp_path):
    run = make_run(tmp_path, n=4)
    (run / "frames" / "frame_000030.jpg").unlink()
    res = preprocess_frames(run)
    assert res.status == "partial" and res.ok
    assert (res.processed_frame_count, res.failed_frame_count) == (3, 1)
    m = load_out(res)
    bad = m["frames"][1]
    assert bad["status"] == "failed" and "not found" in bad["error"]
    assert bad["processed_image_path"] is None and bad["processed_width"] is None
    assert bad["frame_id"] == "FRAME_000001" and bad["timestamp_ms"] == 1000     # identity kept
    assert [r["status"] for r in m["frames"]] == ["success", "failed", "success", "success"]
    assert not (run / "preprocessed" / "frame_000030.jpg").exists()
    assert m["processing_status"] == "partial" and verify_run(run) == []


def test_corrupt_and_empty_images_are_failures_not_silent(tmp_path):
    run = make_run(tmp_path, n=4)
    (run / "frames" / "frame_000030.jpg").write_bytes(os.urandom(2000))
    (run / "frames" / "frame_000060.jpg").write_bytes(b"")
    res = preprocess_frames(run)
    m = load_out(res)
    assert res.status == "partial" and res.failed_frame_count == 2
    assert "could not be decoded" in m["frames"][1]["error"]
    assert "empty" in m["frames"][2]["error"]
    assert m["input_frame_count"] == 4 == len(m["frames"])            # nothing omitted


def test_all_frames_failing_is_failed_but_manifest_is_written(tmp_path):
    run = make_run(tmp_path, n=2)
    for p in (run / "frames").iterdir():
        p.unlink()
    res = preprocess_frames(run)
    assert res.status == "failed" and not res.ok
    assert res.error_type == "NoFramesProcessedError"
    m = load_out(res)
    assert m["processing_status"] == "failed" and m["failed_frame_count"] == 2
    assert all(r["error"] for r in m["frames"])
    assert verify_run(run) == []


def test_unsafe_paths_in_manifest_fail_per_frame(tmp_path):
    run = make_run(tmp_path, n=3)
    mp = run / "metadata" / "frame_manifest.json"
    m = json.loads(mp.read_text())
    outside = tmp_path / "secret_abs.jpg"
    outside.write_bytes(make_image(10, 10).tobytes())
    (tmp_path / "secret.jpg").write_bytes(b"x")
    m["frames"][0]["image_path"] = "../secret.jpg"
    m["frames"][1]["image_path"] = str(outside)
    mp.write_text(json.dumps(m))
    res = preprocess_frames(run)
    out = load_out(res)["frames"]
    assert [r["status"] for r in out] == ["failed", "failed", "success"]
    assert all("unsafe" in r["error"] or "outside" in r["error"] for r in out[:2])


def test_invalid_input_manifests_fail_cleanly(tmp_path):
    def broken(mutate, rid):
        run = make_run(tmp_path, n=2, run_id=rid)
        mp = run / "metadata" / "frame_manifest.json"
        m = json.loads(mp.read_text())
        mutate(m)
        mp.write_text(json.dumps(m))
        return run

    cases = {
        "nokey": lambda m: m.pop("frames"),
        "schema": lambda m: m.update(schema_version="9.9"),
        "status": lambda m: m.update(extraction_status="failed"),
        "empty": lambda m: m.update(frames=[]),
        "dupid": lambda m: m["frames"][1].update(frame_id="FRAME_000000"),
        "dupname": lambda m: m["frames"][1].update(image_path=m["frames"][0]["image_path"]),
        "nots": lambda m: m["frames"][0].pop("timestamp_ms"),
        "strts": lambda m: m["frames"][0].update(timestamp_ms="1000"),
        "negidx": lambda m: m["frames"][0].update(source_frame_index=-1),
    }
    for name, mutate in cases.items():
        run = broken(mutate, "r_" + name)
        res = preprocess_frames(run)
        assert res.status == "failed" and res.error_type == "ManifestError", name
        assert not (run / "preprocessed").exists(), name
        assert not (run / "metadata" / "preprocessing_manifest.json").exists(), name

    run = make_run(tmp_path, n=1, run_id="r_badjson")
    (run / "metadata" / "frame_manifest.json").write_text("{not json")
    assert preprocess_frames(run).error_type == "ManifestError"
    run = make_run(tmp_path, n=1, run_id="r_gone")
    (run / "metadata" / "frame_manifest.json").unlink()
    assert preprocess_frames(run).error_type == "ManifestError"


def test_config_and_argument_validation(tmp_path):
    run = make_run(tmp_path, n=1)
    bad_configs = [
        dict(max_width=0), dict(max_width=-5), dict(max_width=1.5), dict(max_height="720"),
        dict(max_width=True), dict(contrast_alpha=0), dict(contrast_alpha=float("nan")),
        dict(brightness_beta=999), dict(denoise_strength=0), dict(denoise_strength=100),
        dict(image_format="bmp"), dict(jpeg_quality=0), dict(existing_outputs="maybe"),
        dict(denoise="yes"), dict(brightness_contrast=1),
    ]
    for kw in bad_configs:
        res = preprocess_frames(run, config=kw)
        assert res.status == "failed" and res.error_type == "ConfigError", kw
    assert preprocess_frames(run, config={"nonsense": 1}).error_type == "ConfigError"
    assert preprocess_frames(run, config=42).error_type == "ConfigError"
    assert preprocess_frames(tmp_path / "nope").error_type == "ConfigError"
    assert preprocess_frames(None).error_type == "ConfigError"
    assert not (run / "preprocessed").exists()


# ------------------------------------------------- originals, existence, repeatability
def test_original_frames_are_never_modified(tmp_path):
    run = make_run(tmp_path, n=4)
    before = hash_tree(run / "frames")
    manifest_before = sha_file(run / "metadata" / "frame_manifest.json")
    preprocess_frames(run, config=PreprocessingConfig(max_width=300, max_height=300, denoise=True,
                                                      brightness_contrast=True, contrast_alpha=1.3))
    preprocess_frames(run, config={"existing_outputs": "overwrite"})
    assert hash_tree(run / "frames") == before
    assert sha_file(run / "metadata" / "frame_manifest.json") == manifest_before


def test_every_listed_output_exists_and_verifier_catches_tampering(tmp_path):
    run = make_run(tmp_path, n=3)
    res = preprocess_frames(run)
    m = load_out(res)
    for r in m["frames"]:
        p = res.output_root / r["processed_image_path"]
        assert p.is_file() and not os.path.isabs(r["processed_image_path"])
    assert verify_run(run) == []
    (run / "preprocessed" / "frame_000030.jpg").unlink()
    assert any("processed image missing" in p for p in verify_run(run))
    res = preprocess_frames(run, config={"existing_outputs": "overwrite"})
    assert verify_run(run) == []
    (run / "frames" / "frame_000000.jpg").write_bytes(make_image(1920, 1080, 9).tobytes())
    assert any("CHANGED" in p for p in verify_run(run))
    mp = run / "metadata" / "preprocessing_manifest.json"
    m = json.loads(mp.read_text())
    m["frames"][1]["timestamp_ms"] += 5
    m["frames"][2]["processed_width"] -= 1
    mp.write_text(json.dumps(m))
    problems = verify_run(run, check_originals=False)
    assert any("timestamp_ms" in p for p in problems)
    assert any("aspect-preserving" in p or "size" in p for p in problems)
    assert verify_run(tmp_path / "nothing") != []


def test_repeatability_same_config_same_output(tmp_path):
    run = make_run(tmp_path, n=3)
    cfg = PreprocessingConfig(max_width=800, max_height=450, denoise=True, brightness_contrast=True,
                              contrast_alpha=1.1, brightness_beta=3)
    a = preprocess_frames(run, output_dir=tmp_path / "outA", config=cfg)
    b = preprocess_frames(run, output_dir=tmp_path / "outB", config=cfg)
    fa, fb = load_out(a)["frames"], load_out(b)["frames"]
    assert fa == fb
    assert hash_tree(tmp_path / "outA" / "preprocessed") == hash_tree(tmp_path / "outB" / "preprocessed")


# ------------------------------------------------------------- existing-output policy
def test_existing_output_is_refused_by_default_and_left_intact(tmp_path):
    run = make_run(tmp_path, n=3)
    preprocess_frames(run)
    before = hash_tree(run / "preprocessed")
    manifest_before = sha_file(run / "metadata" / "preprocessing_manifest.json")
    res = preprocess_frames(run, config=PreprocessingConfig(max_width=300, max_height=300))
    assert res.status == "failed" and res.error_type == "OutputExistsError"
    assert hash_tree(run / "preprocessed") == before
    assert sha_file(run / "metadata" / "preprocessing_manifest.json") == manifest_before


def test_overwrite_replaces_outputs_and_removes_stale_files(tmp_path):
    run = make_run(tmp_path, n=3)
    preprocess_frames(run, config=PreprocessingConfig(image_format="jpg"))
    res = preprocess_frames(run, config=PreprocessingConfig(image_format="png", existing_outputs="overwrite"))
    assert res.status == "complete"
    names = sorted(p.name for p in (run / "preprocessed").iterdir())
    assert names == ["frame_000000.png", "frame_000030.png", "frame_000060.png"]
    assert any("overwrote" in w for w in load_out(res)["warnings"])
    assert verify_run(run) == []


def test_skip_reuses_valid_outputs_and_reprocesses_invalid_ones(tmp_path):
    run = make_run(tmp_path, n=4)
    cfg = PreprocessingConfig(existing_outputs="skip")
    first = preprocess_frames(run, config=PreprocessingConfig())
    assert first.reused_frame_count == 0
    before = hash_tree(run / "preprocessed")
    second = preprocess_frames(run, config=cfg)
    assert second.status == "complete" and second.reused_frame_count == 4
    assert hash_tree(run / "preprocessed") == before
    assert all(r["reused_existing_output"] for r in load_out(second)["frames"])

    # corrupt one output and delete another: those two must be redone, the rest reused
    (run / "preprocessed" / "frame_000030.jpg").write_bytes(b"garbage")
    (run / "preprocessed" / "frame_000060.jpg").unlink()
    third = preprocess_frames(run, config=cfg)
    assert third.reused_frame_count == 2 and third.status == "complete"
    assert hash_tree(run / "preprocessed") == before
    assert verify_run(run) == []


def test_skip_does_not_reuse_when_settings_or_original_changed(tmp_path):
    run = make_run(tmp_path, n=3)
    preprocess_frames(run, config=PreprocessingConfig(max_width=800, max_height=450))
    changed = preprocess_frames(run, config=PreprocessingConfig(max_width=400, max_height=225,
                                                                existing_outputs="skip"))
    assert changed.reused_frame_count == 0
    assert all(r["processed_width"] == 400 for r in load_out(changed)["frames"])
    assert any("different settings" in w for w in changed.warnings)

    cv2.imwrite(str(run / "frames" / "frame_000030.jpg"), make_image(1920, 1080, 77))   # original changed
    again = preprocess_frames(run, config=PreprocessingConfig(max_width=400, max_height=225,
                                                              existing_outputs="skip"))
    assert again.reused_frame_count == 2
    assert verify_run(run) == []


# --------------------------------------------------------- separate output_dir
def test_separate_output_dir_keeps_run_dir_clean(tmp_path):
    run = make_run(tmp_path, n=3)
    before = hash_tree(run)
    out = tmp_path / "elsewhere" / "pp"
    res = preprocess_frames(run, output_dir=out)
    assert res.status == "complete" and res.output_root == out
    assert hash_tree(run) == before                          # run dir untouched
    assert (out / "preprocessed").is_dir() and (out / "metadata" / "preprocessing_manifest.json").is_file()
    m = load_out(res)
    assert m["source_run_dir"] == "../../runA"
    assert m["source_manifest_path"] == "../../runA/metadata/frame_manifest.json"
    assert not os.path.isabs(m["frames"][0]["processed_image_path"])
    assert verify_run(out) == []


def test_refuses_when_inputs_live_inside_output_directory(tmp_path):
    run = make_run(tmp_path, n=2)
    # pretend the source images are in preprocessed/ of the chosen output root
    (run / "preprocessed").mkdir()
    for p in (run / "frames").iterdir():
        p.rename(run / "preprocessed" / p.name)
    mp = run / "metadata" / "frame_manifest.json"
    m = json.loads(mp.read_text())
    for f in m["frames"]:
        f["image_path"] = "preprocessed/" + Path(f["image_path"]).name
    mp.write_text(json.dumps(m))
    originals = hash_tree(run / "preprocessed")
    res = preprocess_frames(run, config={"existing_outputs": "overwrite"})
    assert res.status == "failed" and res.error_type == "ConfigError"
    assert hash_tree(run / "preprocessed") == originals


# ---------------------------------------------------- comparison / contract / logs
def test_before_after_comparison_image(tmp_path):
    run = make_run(tmp_path, n=4)
    preprocess_frames(run, config=PreprocessingConfig(max_width=640, max_height=360, denoise=True))
    out = pp.make_comparison(run, num_pairs=3)
    assert out == run / "comparison" / "before_after.jpg" and out.is_file()
    img = read_img(out)
    assert img is not None and img.shape[1] <= 1800 and img.shape[0] > 360
    with pytest.raises(pp.PreprocessingError):
        pp.make_comparison(tmp_path / "empty_nothing")


def test_schema_file_matches_manifest_contract(tmp_path):
    schema = json.loads((Path(pp.__file__).parent / "preprocessing_manifest.schema.json").read_text())
    run = make_run(tmp_path, n=2)
    m = load_out(preprocess_frames(run))
    assert set(schema["required"]) <= set(m)
    assert set(schema["properties"]["frames"]["items"]["required"]) <= set(m["frames"][0])
    assert set(schema["required"]) == set(pp.REQUIRED_MANIFEST_KEYS)
    assert set(schema["properties"]["frames"]["items"]["required"]) == set(pp.REQUIRED_FRAME_KEYS)


def test_logging_summary(tmp_path, caplog):
    run = make_run(tmp_path, n=3)
    with caplog.at_level(logging.INFO, logger="trace_ai.preprocessing"):
        preprocess_frames(run)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "input=3" in text and "processed=3" in text and "failed=0" in text and "duration=" in text


def test_cli_exit_codes_and_verify(tmp_path, capsys):
    run = make_run(tmp_path, n=3)
    assert pp.main(["--run-dir", str(run), "--compare", "--pairs", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete" and payload["processed_frame_count"] == 3
    assert Path(payload["comparison_image"]).is_file()
    assert pp.main(["--verify-run", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert pp.main(["--run-dir", str(run)]) == 1                     # outputs exist, default policy
    capsys.readouterr()
    assert pp.main(["--run-dir", str(run), "--existing", "overwrite", "--max-width", "-3"]) == 2
    capsys.readouterr()
    (run / "frames" / "frame_000030.jpg").unlink()
    assert pp.main(["--run-dir", str(run), "--existing", "overwrite"]) == 3     # partial
    capsys.readouterr()
    assert pp.main(["--make-comparison", str(run), "--pairs", "1"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        pp.main([])


# ------------------------------------------------- integration with real Module 1
def test_integration_with_real_module1_cli(tmp_path):
    m1 = Path(__file__).resolve().parents[2] / "module1_frame_extraction" / "frame_extraction.py"
    if not m1.is_file():
        pytest.skip("Module 1 not found next to Module 2")
    video = tmp_path / "scene.avi"
    w, h = 960, 540
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(30):
        vw.write(make_image(w, h, i))
    vw.release()
    proc = subprocess.run([sys.executable, str(m1), "--video", str(video), "--interval", "1",
                           "--output-dir", str(tmp_path / "outputs"), "--run-id", "int1"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    run = tmp_path / "outputs" / "int1"
    res = preprocess_frames(run, config=PreprocessingConfig(max_width=480, max_height=270))
    assert res.status == "complete" and res.processed_frame_count == 3
    m = load_out(res)
    src = json.loads((run / "metadata" / "frame_manifest.json").read_text())
    assert [(f["frame_id"], f["source_frame_index"], f["timestamp_ms"]) for f in m["frames"]] == \
           [(f["frame_id"], f["source_frame_index"], f["timestamp_ms"]) for f in src["frames"]]
    assert m["source_video_id"] == src["source_video_id"]
    assert {(f["processed_width"], f["processed_height"]) for f in m["frames"]} == {(480, 270)}
    assert verify_run(run) == []
