"""Tests for TRACE-AI Module 5. Run from the module directory: ``pytest``.

The fixture writes a complete set of Module 1-4 outputs (manifests in the REAL schemas, plus image, crop and
embedding files), so every validation rule is tested against a deliberately broken variant. One integration
test runs on the real chain output shipped in Module 4's example folder when it is present.
"""
import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import evidence_indexing as ei
from evidence_indexing import EvidenceIndex, EvidenceIndexConfig, build_evidence_index, verify_index

W, H, DIM = 96, 64, 8
MANIFESTS = {"frame": "frame_manifest.json", "preprocessing": "preprocessing_manifest.json",
             "detection": "detection_manifest.json", "clustering": "clustering_manifest.json"}
# one list per frame; each item: "U01"/"U02" (clustered), "noise" (embedded, no cluster), "failed", "skipped"
SPEC = [["U01", "noise"], [], ["U01", "U02"], ["failed"], ["U02", "skipped", "noise"]]
# detection ids: f0: DET0=U01 DET1=noise | f1: none | f2: DET2=U01 DET3=U02 | f3: DET4=failed | f4: DET5=U02 DET6=skipped DET7=noise


# ----------------------------------------------------------------------- fixture
def _img(w, h, seed):
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 256, (max(2, h // 8), max(2, w // 8), 3), dtype=np.uint8)
    return cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)


def make_run(tmp_path, spec=None, run_id="runA", video="cam.mp4", video_id="VID_ABC123", fps=2.0, dim=DIM):
    """Write a consistent Module 1-4 output set under tmp_path/run_id and return the run directory."""
    spec = SPEC if spec is None else spec
    run = tmp_path / run_id
    for d in ("frames", "preprocessed", "faces", "embeddings", "metadata"):
        (run / d).mkdir(parents=True)
    f1, f2, f3, obs, rows = [], [], [], [], []
    n = 0
    members = {}
    for k, labels in enumerate(spec):
        idx, ts, fid = 2 * k, 1000 * k, f"FRAME_{k:06d}"
        name = f"frame_{idx:06d}.jpg"
        cv2.imwrite(str(run / "frames" / name), _img(W, H, 100 + k))
        cv2.imwrite(str(run / "preprocessed" / name), _img(W, H, 100 + k))
        f1.append({"frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts, "image_path": f"frames/{name}",
                   "width": W, "height": H})
        f2.append({"frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts, "original_image_path": f"frames/{name}",
                   "processed_image_path": f"preprocessed/{name}", "original_width": W, "original_height": H,
                   "processed_width": W, "processed_height": H, "operations_applied": [], "status": "success",
                   "original_sha256": "x", "reused_existing_output": False, "warnings": []})
        dets = []
        for j, label in enumerate(labels):
            did = f"DET_{n:06d}"
            x1 = 4 + 3 * j
            box = [x1, 6, x1 + 20, 26]
            cv2.imwrite(str(run / "faces" / f"{did}.png"), _img(24, 24, 500 + n))
            det = {"detection_id": did, "face_crop_path": f"faces/{did}.png", "bbox_xyxy": box, "confidence": 0.9,
                   "crop_width": 24, "crop_height": 24, "crop_bbox_xyxy": [x1 - 2, 4, x1 + 22, 28],
                   "landmarks_xy": None, "bbox_xyxy_original_frame": [float(v) for v in box]}
            dets.append(det)
            success = label not in ("failed", "skipped")
            o = {"detection_id": did, "frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts,
                 "face_crop_path": det["face_crop_path"], "embedding_path": None, "embedding_index": None,
                 "embedding_status": "success" if success else label,
                 "cluster_id": label if label.startswith("U") else None,
                 "processed_image_path": f"preprocessed/{name}", "bbox_xyxy": box, "detection_confidence": 0.9,
                 "crop_width": 24, "crop_height": 24, "alignment": "resize_only", "cluster_similarity": None,
                 "noise_reason": "no_dense_neighbourhood" if label == "noise" else None, "warnings": []}
            if success:
                o["embedding_path"], o["embedding_index"] = "embeddings/embeddings.npy", len(rows)
                rows.append(np.random.default_rng(900 + n).normal(size=dim))
            else:
                o["error"] = f"crop smaller than min_crop_size" if label == "skipped" else "embedding error: boom"
            if label.startswith("U"):
                members.setdefault(label, []).append((did, fid, ts))
            obs.append(o)
            n += 1
        f3.append({"frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts, "processed_image_path": f"preprocessed/{name}",
                   "status": "success", "detections": dets, "original_image_path": f"frames/{name}", "image_width": W,
                   "image_height": H, "original_width": W, "original_height": H, "num_detections": len(dets),
                   "rejected": {"invalid": 0, "below_confidence": 0, "below_min_size": 0}})
    arr = np.array(rows, dtype=np.float64).reshape(len(rows), dim)
    if len(rows):
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    np.save(run / "embeddings" / "embeddings.npy", arr.astype(np.float32))
    clusters = []
    for cid, mem in sorted(members.items()):
        per = {}
        for _, fid, _ in mem:
            per[fid] = per.get(fid, 0) + 1
        conflicts = sum(1 for v in per.values() if v > 1)
        clusters.append({"cluster_id": cid, "member_detection_ids": [m[0] for m in mem], "member_count": len(mem),
                         "first_observed_timestamp_ms": min(m[2] for m in mem), "last_observed_timestamp_ms": max(m[2] for m in mem),
                         "distinct_frame_count": len(per), "same_frame_conflict_count": conflicts,
                         "quality_flags": ["same_frame_conflict"] if conflicts else [], "representative_detection_id": mem[0][0]})
    video_info = {"source_video": video, "source_video_id": video_id}
    write = lambda name, data: (run / "metadata" / name).write_text(json.dumps(data, indent=1))
    write(MANIFESTS["frame"], {"schema_version": "1.0", "run_id": run_id, **video_info, "video_fps": fps,
                               "video_frame_count": 2 * len(spec), "video_width": W, "video_height": H,
                               "reported_duration_ms": 1000 * len(spec), "sampling_interval_seconds": 1.0,
                               "extraction_status": "success", "extracted_frame_count": len(spec), "frames": f1,
                               "timestamp_basis": "nominal"})
    write(MANIFESTS["preprocessing"], {"schema_version": "1.0", "run_id": run_id, "source_manifest_path": "metadata/frame_manifest.json",
                                       "processing_status": "complete", "input_frame_count": len(spec),
                                       "processed_frame_count": len(spec), "failed_frame_count": 0, "frames": f2,
                                       "source_run_dir": ".", "source_extraction_status": "success", **video_info})
    write(MANIFESTS["detection"], {"schema_version": "1.0", "run_id": run_id, "source_preprocessing_manifest": "metadata/preprocessing_manifest.json",
                                   "detector_name": "X", "detector_version": "1", "processing_status": "complete",
                                   "input_frame_count": len(spec), "frames_processed": len(spec), "total_faces_detected": n,
                                   "frames": f3, "source_run_dir": ".", "source_processing_status": "complete", **video_info})
    valid = sum(1 for o in obs if o["embedding_status"] == "success")
    write(MANIFESTS["clustering"], {"schema_version": "1.0", "run_id": run_id, "source_detection_manifest": "metadata/detection_manifest.json",
                                    "embedding_model": {"name": "X"}, "embedding_dimension": dim, "processing_status": "complete",
                                    "input_detection_count": n, "valid_embedding_count": valid,
                                    "failed_embedding_count": sum(1 for o in obs if o["embedding_status"] == "failed"),
                                    "cluster_count": len(clusters),
                                    "noise_observation_count": sum(1 for o in obs if o["embedding_status"] == "success" and o["cluster_id"] is None),
                                    "observations": obs, "clusters": clusters, "source_run_dir": ".",
                                    "source_processing_status": "complete", **video_info})
    return run


def edit(run, kind, fn):
    p = run / "metadata" / MANIFESTS[kind]
    data = json.loads(p.read_text())
    fn(data)
    p.write_text(json.dumps(data, indent=1))


def build(run, **kw):
    return build_evidence_index(EvidenceIndexConfig(run_dir=run, **kw))


def load(run):
    return json.loads((run / "metadata" / "evidence_index.json").read_text())


def rec_of(data, det):
    return next(r for r in data["evidence_records"] if r["detection_id"] == det)


def codes(data):
    return {i["code"] for i in data["validation"]["issues"]}


def hash_tree(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).rglob("*")) if p.is_file()}


# --------------------------------------------------------------------- basic build
def test_valid_four_module_set_builds_a_complete_index(tmp_path):
    run = make_run(tmp_path)
    res = build(run)
    assert res.status == "complete" and res.ok and res.error_count == 0 and res.warning_count == 2
    data = load(run)
    assert data["indexing_status"] == "complete" and data["schema_version"] == "1.0" and data["run_id"] == "runA"
    assert data["record_counts"] == {"frames": 5, "detections": 8, "evidence_records": 8, "orphan_observations": 0, "clusters": 2}
    assert set(data["source_manifests"]) == {"frame_manifest", "preprocessing_manifest", "detection_manifest", "clustering_manifest"}
    assert all(len(v["sha256"]) == 64 and v["path"].startswith("metadata/") for v in data["source_manifests"].values())
    assert data["source_video"]["source_video_path"] == "cam.mp4" and data["source_video"]["video_fps"] == 2.0
    for key in ("built_utc", "validation", "frames", "clusters", "evidence_records", "provisional_notice", "path_base"):
        assert key in data
    for name in ("evidence_index.json", "evidence_summary.json", "evidence_index.csv"):
        assert (run / "metadata" / name).is_file()
    assert verify_index(run) == []


def test_summary_counts_come_from_the_records(tmp_path):
    run = make_run(tmp_path)
    build(run)
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert (s["total_frames"], s["frames_with_detections"], s["total_detections"]) == (5, 4, 8)
    assert (s["embedded_detections"], s["clustered_detections"], s["unassigned_detections"], s["not_embedded_detections"]) == (6, 4, 2, 2)
    assert s["embedding_status_counts"] == {"success": 6, "failed": 1, "skipped": 1, "missing": 0}
    assert s["cluster_count"] == 2 and s["failed_or_missing_evidence_references"]["records_with_reference_errors"] == 0
    by = {c["cluster_id"]: c for c in s["clusters"]}
    assert (by["U01"]["member_count"], by["U01"]["first_observed_timestamp_ms"], by["U01"]["last_observed_timestamp_ms"]) == (2, 0, 2000)
    assert (by["U02"]["member_count"], by["U02"]["first_observed_timestamp_ms"], by["U02"]["last_observed_timestamp_ms"]) == (2, 2000, 4000)
    assert s["frames_by_detection_status"] == {"success": 5}
    assert s["evidence_validation"] == {"valid": 6, "warning": 2, "invalid": 0}


def test_declared_counts_are_compared_but_never_trusted(tmp_path):
    run = make_run(tmp_path)

    def lie(m):
        m.update(cluster_count=99, noise_observation_count=50, valid_embedding_count=7)

    edit(run, "clustering", lie)
    edit(run, "detection", lambda m: m.update(total_faces_detected=1000))
    res = build(run)
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert res.status == "complete"                                                   # warnings only
    assert s["cluster_count"] == 2 and s["embedded_detections"] == 6 and s["total_detections"] == 8
    fields = {m["field"]: m for m in s["declared_vs_computed"]["mismatches"]}
    assert set(fields) == {"clustering_manifest.cluster_count", "clustering_manifest.noise_observation_count",
                           "clustering_manifest.valid_embedding_count", "detection_manifest.total_faces_detected"}
    assert fields["clustering_manifest.cluster_count"] == {"field": "clustering_manifest.cluster_count", "declared": 99,
                                                           "computed_from_records": 2}
    assert "DECLARED_COUNT_MISMATCH" in codes(load(run))


# --------------------------------------------------------------- record content
def test_every_detection_has_one_complete_record(tmp_path):
    run = make_run(tmp_path)
    build(run)
    data = load(run)
    recs = data["evidence_records"]
    assert [r["detection_id"] for r in recs] == [f"DET_{i:06d}" for i in range(8)]
    assert len({r["record_id"] for r in recs}) == 8
    for key in ei.REQUIRED_RECORD_KEYS + ("crop_bbox_xyxy", "bbox_xyxy_original_frame", "embedding_dimension"):
        assert all(key in r for r in recs), key
    r0 = rec_of(data, "DET_000000")
    assert r0["run_id"] == "runA" and r0["source_video_id"] == "VID_ABC123" and r0["source_video_path"] == "cam.mp4"
    assert (r0["frame_id"], r0["source_frame_index"], r0["timestamp_ms"]) == ("FRAME_000000", 0, 0)
    assert r0["cluster_id"] == "U01" and r0["cluster_membership_status"] == "clustered" and r0["embedding_status"] == "success"
    assert r0["face_crop_path"] == "faces/DET_000000.png" and r0["processed_image_path"] == "preprocessed/frame_000000.jpg"
    assert r0["original_frame_path"] == "frames/frame_000000.jpg" and r0["bbox_xyxy"] == [4, 6, 24, 26]
    assert r0["detection_confidence"] == 0.9 and (r0["crop_width"], r0["crop_height"]) == (24, 24)
    assert (r0["embedding_path"], r0["embedding_index"], r0["embedding_dimension"]) == ("embeddings/embeddings.npy", 0, DIM)
    assert r0["evidence_validation_status"] == "valid" and r0["issue_codes"] == [] and r0["error"] is None
    # two detections in one frame stay two records
    assert [r["detection_id"] for r in recs if r["frame_id"] == "FRAME_000002"] == ["DET_000002", "DET_000003"]
    frames = {f["frame_id"]: f for f in data["frames"]}
    assert frames["FRAME_000001"]["detection_count"] == 0 and frames["FRAME_000002"]["detection_ids"] == ["DET_000002", "DET_000003"]
    assert frames["FRAME_000000"]["original_frame_path"] == "frames/frame_000000.jpg"


def test_empty_detection_lists(tmp_path):
    run = make_run(tmp_path, spec=[[], []])
    res = build(run)
    data = load(run)
    assert res.status == "complete" and data["record_counts"]["evidence_records"] == 0 and len(data["frames"]) == 2
    assert "NO_DETECTIONS" in codes(data)
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert (s["total_detections"], s["clustered_detections"], s["cluster_count"], s["total_frames"]) == (0, 0, 0, 2)
    idx = EvidenceIndex.load(run)
    assert idx.get_unassigned_observations() == [] and idx.get_observations_by_frame("FRAME_000000") == []
    assert idx.get_observations_in_time_range(0, 10 ** 9) == [] and idx.list_clusters() == []
    assert verify_index(run) == []


def test_noise_and_unembedded_observations_are_kept_with_clear_statuses(tmp_path):
    run = make_run(tmp_path)
    build(run)
    data = load(run)
    noise = rec_of(data, "DET_000001")
    assert noise["cluster_id"] is None and noise["cluster_membership_status"] == "unassigned"
    assert noise["embedding_status"] == "success" and noise["noise_reason"] == "no_dense_neighbourhood"
    for did, status in (("DET_000004", "failed"), ("DET_000006", "skipped")):
        r = rec_of(data, did)
        assert r["cluster_id"] is None and r["cluster_membership_status"] == "not_embedded"
        assert r["embedding_status"] == status and r["embedding_path"] is None and r["embedding_index"] is None
        assert "NOT_EMBEDDED" in r["issue_codes"] and r["evidence_validation_status"] == "warning" and r["error"]
    idx = EvidenceIndex.load(run)
    assert [o["detection_id"] for o in idx.get_unassigned_observations()] == ["DET_000001", "DET_000004", "DET_000006", "DET_000007"]
    assert [o["detection_id"] for o in idx.get_unassigned_observations(embedded_only=True)] == ["DET_000001", "DET_000007"]


# --------------------------------------------------------------- missing files
def test_missing_crop_processed_original_and_embedding_files(tmp_path):
    run = make_run(tmp_path, run_id="a")
    (run / "faces" / "DET_000002.png").unlink()
    res = build(run)
    data = load(run)
    r = rec_of(data, "DET_000002")
    assert res.status == "partial" and "MISSING_CROP_FILE" in r["issue_codes"] and r["evidence_validation_status"] == "invalid"
    assert rec_of(data, "DET_000003")["evidence_validation_status"] == "valid"
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    ref = s["failed_or_missing_evidence_references"]
    assert ref["records_with_reference_errors"] == 1 and ref["missing_files"] == ["faces/DET_000002.png"]
    assert s["evidence_validation"]["invalid"] == 1 and s["indexing_status"] == "partial"
    assert verify_index(run) == []

    run = make_run(tmp_path, run_id="b")
    (run / "preprocessed" / "frame_000004.jpg").unlink()                              # frame 2: two detections
    (run / "frames" / "frame_000008.jpg").unlink()                                    # frame 4: three detections
    res = build(run)
    data = load(run)
    bad = [r["detection_id"] for r in data["evidence_records"] if r["evidence_validation_status"] == "invalid"]
    assert bad == ["DET_000002", "DET_000003", "DET_000005", "DET_000006", "DET_000007"]
    assert "MISSING_PROCESSED_IMAGE" in rec_of(data, "DET_000002")["issue_codes"]
    assert "MISSING_ORIGINAL_FRAME" in rec_of(data, "DET_000005")["issue_codes"]
    assert res.status == "partial"

    run = make_run(tmp_path, run_id="c")
    (run / "embeddings" / "embeddings.npy").unlink()
    res = build(run)
    data = load(run)
    assert res.status == "partial" and "MISSING_EMBEDDING_FILE" in rec_of(data, "DET_000000")["issue_codes"]
    assert "MISSING_EMBEDDING_FILE" not in rec_of(data, "DET_000004")["issue_codes"]       # not embedded: nothing to reference

    run = make_run(tmp_path, run_id="d")                                                  # frame without detections
    (run / "frames" / "frame_000002.jpg").unlink()
    build(run)
    issue = [i for i in load(run)["validation"]["issues"] if i["code"] == "MISSING_ORIGINAL_FRAME"]
    assert len(issue) == 1 and issue[0]["frame_id"] == "FRAME_000001"


def test_embedding_reference_problems(tmp_path):
    run = make_run(tmp_path, run_id="a")
    edit(run, "clustering", lambda m: m["observations"][0].update(embedding_index=99))
    build(run)
    assert "EMBEDDING_INDEX_OUT_OF_RANGE" in codes(load(run))
    run = make_run(tmp_path, run_id="b")
    edit(run, "clustering", lambda m: m["observations"][1].update(embedding_index=0))
    build(run)
    assert "EMBEDDING_INDEX_DUPLICATE" in rec_of(load(run), "DET_000001")["issue_codes"]
    run = make_run(tmp_path, run_id="c")
    edit(run, "clustering", lambda m: m.update(embedding_dimension=5))
    build(run)
    assert "EMBEDDING_DIMENSION_MISMATCH" in codes(load(run))
    run = make_run(tmp_path, run_id="d")
    (run / "embeddings" / "embeddings.npy").write_bytes(b"not a numpy file")
    res = build(run)
    assert res.status == "partial" and "UNREADABLE_EMBEDDING_FILE" in codes(load(run))
    run = make_run(tmp_path, run_id="e")
    np.save(run / "embeddings" / "embeddings.npy", np.zeros((9, DIM), dtype=np.float32))
    res = build(run)
    assert res.status == "complete" and "EMBEDDING_ARRAY_ROWS_MISMATCH" in codes(load(run))
    run = make_run(tmp_path, run_id="f")
    edit(run, "clustering", lambda m: m["observations"][0].update(embedding_index=None))
    build(run)
    assert "MISSING_EMBEDDING_REFERENCE" in rec_of(load(run), "DET_000000")["issue_codes"]


def test_unreadable_crop_and_size_mismatch(tmp_path):
    run = make_run(tmp_path, run_id="a")
    (run / "faces" / "DET_000000.png").write_bytes(os.urandom(500))
    cv2.imwrite(str(run / "faces" / "DET_000001.png"), _img(30, 30, 1))                     # manifest says 24x24
    res = build(run)
    data = load(run)
    assert res.status == "partial"
    assert "UNREADABLE_CROP" in rec_of(data, "DET_000000")["issue_codes"]
    r1 = rec_of(data, "DET_000001")
    assert "CROP_SIZE_MISMATCH" in r1["issue_codes"] and r1["evidence_validation_status"] == "warning"
    run2 = make_run(tmp_path, run_id="b")
    (run2 / "faces" / "DET_000000.png").write_bytes(os.urandom(500))
    res = build(run2, verify_crop_dimensions=False)
    assert res.status == "complete" and "UNREADABLE_CROP" not in codes(load(run2))


# --------------------------------------------------------- cluster consistency
def test_invalid_cluster_reference(tmp_path):
    run = make_run(tmp_path)
    edit(run, "clustering", lambda m: m["observations"][1].update(cluster_id="U09"))
    res = build(run)
    data = load(run)
    r = rec_of(data, "DET_000001")
    assert res.status == "partial" and "INVALID_CLUSTER_REFERENCE" in r["issue_codes"]
    assert r["cluster_membership_status"] == "invalid_cluster_reference" and r["cluster_id"] == "U09"
    assert "U09" not in {c["cluster_id"] for c in data["clusters"]}


def test_cluster_member_missing_and_membership_mismatch(tmp_path):
    run = make_run(tmp_path, run_id="a")
    edit(run, "clustering", lambda m: m["clusters"][0]["member_detection_ids"].append("DET_999999"))
    res = build(run)
    assert res.status == "partial" and "CLUSTER_MEMBER_MISSING" in codes(load(run))
    assert load(run)["clusters"][0]["missing_member_detection_ids"] == ["DET_999999"]
    run = make_run(tmp_path, run_id="b")
    edit(run, "clustering", lambda m: m["clusters"][0]["member_detection_ids"].append("DET_000001"))   # a noise observation
    build(run)
    assert "CLUSTER_MEMBERSHIP_MISMATCH" in codes(load(run))
    run = make_run(tmp_path, run_id="c")
    edit(run, "clustering", lambda m: m["clusters"][0]["member_detection_ids"].remove("DET_000002"))   # says U01, cluster does not list it
    build(run)
    assert "CLUSTER_MEMBERSHIP_MISMATCH" in codes(load(run))
    run = make_run(tmp_path, run_id="d")
    edit(run, "clustering", lambda m: m["observations"][4].update(cluster_id="U01"))                  # failed embedding with a cluster
    build(run)
    assert "CLUSTER_ID_ON_UNEMBEDDED" in rec_of(load(run), "DET_000004")["issue_codes"]
    run = make_run(tmp_path, run_id="e")
    edit(run, "clustering", lambda m: m["clusters"].append(dict(m["clusters"][0])))
    build(run)
    assert "DUPLICATE_CLUSTER_ID" in codes(load(run))


def test_cluster_times_are_computed_not_copied(tmp_path):
    run = make_run(tmp_path)

    def tamper(m):
        m["clusters"][0].update(first_observed_timestamp_ms=7, last_observed_timestamp_ms=7777, member_count=9)

    edit(run, "clustering", tamper)
    res = build(run)
    c = {c["cluster_id"]: c for c in load(run)["clusters"]}["U01"]
    assert (c["first_observed_timestamp_ms"], c["last_observed_timestamp_ms"], c["member_count"]) == (0, 2000, 2)
    assert res.status == "complete" and "CLUSTER_DECLARED_VALUE_MISMATCH" in codes(load(run))


def test_same_frame_members_are_flagged(tmp_path):
    run = make_run(tmp_path, spec=[["U01", "U01"], ["U01"]])
    res = build(run)
    c = load(run)["clusters"][0]
    assert res.status == "complete" and c["same_frame_conflict_count"] == 1 and c["quality_flags"] == ["same_frame_conflict"]
    assert c["distinct_frame_count"] == 2 and "SAME_FRAME_CONFLICT" in codes(load(run))


# ---------------------------------------------------------------- duplicates, orphans
def test_duplicate_ids_are_kept_and_flagged(tmp_path):
    run = make_run(tmp_path, run_id="a")

    def dup(m):
        m["frames"][2]["detections"][1]["detection_id"] = "DET_000002"

    edit(run, "detection", dup)
    res = build(run)
    data = load(run)
    twins = [r for r in data["evidence_records"] if r["detection_id"] == "DET_000002"]
    assert res.status == "partial" and len(twins) == 2 and len({t["record_id"] for t in twins}) == 2
    assert all("DUPLICATE_DETECTION_ID" in t["issue_codes"] for t in twins[1:])
    idx = EvidenceIndex.load(run)
    assert idx.get_observation("DET_000002")["duplicate_record_ids"] == [twins[1]["record_id"]]
    # nothing is discarded: 8 detections + the clustering observation of the renamed one, now an orphan
    assert len(data["evidence_records"]) == 9 and data["record_counts"]["orphan_observations"] == 1
    assert rec_of(data, "DET_000003")["detection_source"] == "clustering_manifest_only"

    run = make_run(tmp_path, run_id="b")
    edit(run, "clustering", lambda m: m["observations"].append(dict(m["observations"][0])))
    build(run)
    assert "DUPLICATE_DETECTION_ID" in codes(load(run))
    run = make_run(tmp_path, run_id="c")
    edit(run, "detection", lambda m: m["frames"].append(dict(m["frames"][0])))
    build(run)
    assert "DUPLICATE_FRAME_ID" in codes(load(run))


def test_orphan_observation_and_missing_observation(tmp_path):
    run = make_run(tmp_path, run_id="a")

    def orphan(m):
        o = dict(m["observations"][0])
        o.update(detection_id="DET_000500", embedding_index=None, embedding_path=None, embedding_status="failed",
                 cluster_id=None, error="x")
        m["observations"].append(o)

    edit(run, "clustering", orphan)
    res = build(run)
    data = load(run)
    r = rec_of(data, "DET_000500")
    assert res.status == "partial" and r["detection_source"] == "clustering_manifest_only"
    assert "ORPHAN_OBSERVATION" in r["issue_codes"] and r["evidence_validation_status"] == "invalid"
    assert data["record_counts"]["orphan_observations"] == 1 and data["record_counts"]["detections"] == 8
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert s["orphan_observations"] == 1 and s["total_evidence_records"] == 9

    run = make_run(tmp_path, run_id="b")
    edit(run, "clustering", lambda m: m["observations"].pop(1))
    res = build(run)
    r = rec_of(load(run), "DET_000001")
    assert res.status == "partial" and r["embedding_status"] == "missing" and r["cluster_membership_status"] == "unknown"
    assert "MISSING_CLUSTERING_OBSERVATION" in r["issue_codes"]
    assert [o["detection_id"] for o in EvidenceIndex.load(run).get_unassigned_observations()].count("DET_000001") == 1


# ----------------------------------------------------- cross-manifest consistency
def test_identity_fields_must_agree_across_manifests(tmp_path):
    run = make_run(tmp_path, run_id="a")
    edit(run, "preprocessing", lambda m: m["frames"][2].update(timestamp_ms=2222))
    res = build(run)
    assert res.status == "partial" and "FRAME_IDENTITY_MISMATCH" in codes(load(run))
    run = make_run(tmp_path, run_id="b")
    edit(run, "clustering", lambda m: m["observations"][2].update(timestamp_ms=1234))
    build(run)
    assert "DETECTION_FIELD_MISMATCH" in rec_of(load(run), "DET_000002")["issue_codes"]
    run = make_run(tmp_path, run_id="c")
    edit(run, "clustering", lambda m: m["observations"][3].update(bbox_xyxy=[0, 0, 5, 5]))
    build(run)
    assert "DETECTION_FIELD_MISMATCH" in rec_of(load(run), "DET_000003")["issue_codes"]
    run = make_run(tmp_path, run_id="d")
    edit(run, "clustering", lambda m: m["observations"][3].update(detection_confidence=0.1))
    build(run)
    assert "DETECTION_FIELD_MISMATCH" in rec_of(load(run), "DET_000003")["issue_codes"]
    run = make_run(tmp_path, run_id="e")
    edit(run, "clustering", lambda m: m["observations"][3].update(face_crop_path="faces/DET_000001.png"))
    build(run)
    assert "DETECTION_FIELD_MISMATCH" in rec_of(load(run), "DET_000003")["issue_codes"]
    run = make_run(tmp_path, run_id="f")                                                      # timestamps vs fps
    edit(run, "frame", lambda m: m.update(video_fps=30.0))
    res = build(run)
    assert res.status == "complete" and "TIMESTAMP_FPS_MISMATCH" in codes(load(run))


def test_frame_sets_must_agree(tmp_path):
    run = make_run(tmp_path, run_id="a")
    edit(run, "preprocessing", lambda m: m["frames"].pop(2))                                  # frame 2 has detections
    res = build(run)
    assert res.status == "partial" and "FRAME_NOT_IN_UPSTREAM" in codes(load(run))
    run = make_run(tmp_path, run_id="b")
    edit(run, "detection", lambda m: m["frames"].pop(1))                                      # a zero-detection frame
    res = build(run)
    assert res.status == "complete" and "FRAME_MISSING_DOWNSTREAM" in codes(load(run))
    run = make_run(tmp_path, run_id="c")
    edit(run, "frame", lambda m: m["frames"].pop(0))
    res = build(run)
    assert res.status == "partial" and "FRAME_NOT_IN_UPSTREAM" in codes(load(run))


def test_invalid_bbox_and_confidence(tmp_path):
    run = make_run(tmp_path)

    def bad(m):
        d = m["frames"][0]["detections"]
        d[0]["bbox_xyxy"] = [10, 10, 5, 5]
        d[1]["bbox_xyxy"] = [0, 0, W + 50, H]
        m["frames"][2]["detections"][0]["confidence"] = 2.5

    edit(run, "detection", bad)
    res = build(run)
    data = load(run)
    assert res.status == "partial"
    assert "INVALID_BBOX" in rec_of(data, "DET_000000")["issue_codes"] and "INVALID_BBOX" in rec_of(data, "DET_000001")["issue_codes"]
    assert "INVALID_CONFIDENCE" in rec_of(data, "DET_000002")["issue_codes"]


def test_upstream_status_warnings_do_not_downgrade_the_index(tmp_path):
    run = make_run(tmp_path)
    edit(run, "detection", lambda m: m.update(processing_status="partial"))
    res = build(run)
    assert res.status == "complete" and "UPSTREAM_NOT_COMPLETE" in codes(load(run))
    assert load(run)["source_manifests"]["detection_manifest"]["status"] == "partial"


# ------------------------------------------------------------------ paths
def test_absolute_and_relative_recorded_paths_are_both_handled(tmp_path):
    run = make_run(tmp_path)
    absolute = lambda rel: str((run / rel).resolve())

    def m3(m):
        m["frames"][0]["detections"][0]["face_crop_path"] = absolute("faces/DET_000000.png")
        m["frames"][2]["processed_image_path"] = absolute("preprocessed/frame_000004.jpg")

    def m4(m):
        m["observations"][0]["face_crop_path"] = absolute("faces/DET_000000.png")
        m["observations"][0]["embedding_path"] = absolute("embeddings/embeddings.npy")

    edit(run, "detection", m3)
    edit(run, "clustering", m4)
    edit(run, "frame", lambda m: m["frames"][0].update(image_path=absolute("frames/frame_000000.jpg")))
    res = build(run)
    data = load(run)
    assert res.status == "complete" and res.error_count == 0
    r = rec_of(data, "DET_000000")
    assert (r["face_crop_path"], r["embedding_path"], r["original_frame_path"]) == (
        "faces/DET_000000.png", "embeddings/embeddings.npy", "frames/frame_000000.jpg")
    assert not any(os.path.isabs(v) for rr in data["evidence_records"] for v in
                   (rr["face_crop_path"], rr["processed_image_path"], rr["original_frame_path"]) if v)
    idx = EvidenceIndex.load(run)
    assert idx.resolve(r["face_crop_path"]).is_file() and idx.resolve(None) is None
    assert idx.resolve(absolute("faces/DET_000000.png")) == Path(absolute("faces/DET_000000.png"))


def test_separate_output_dir_uses_relative_paths_that_still_resolve(tmp_path):
    run = make_run(tmp_path)
    before = hash_tree(run)
    out = tmp_path / "elsewhere" / "idx"
    res = build(run, output_dir=out)
    assert res.status == "complete" and res.output_root == out.resolve()
    assert hash_tree(run) == before                                                       # run dir untouched
    data = json.loads((out / "metadata" / "evidence_index.json").read_text())
    r = rec_of(data, "DET_000000")
    assert r["face_crop_path"] == "../../runA/faces/DET_000000.png"
    assert data["source_manifests"]["detection_manifest"]["path"] == "../../runA/metadata/detection_manifest.json"
    idx = EvidenceIndex.load(out)
    assert idx.resolve(r["face_crop_path"]).is_file() and idx.resolve(r["original_frame_path"]).is_file()
    assert verify_index(out) == []


def test_explicit_manifest_paths_and_missing_ones(tmp_path):
    run = make_run(tmp_path)
    cfg = EvidenceIndexConfig(run_dir=run, **{f"{k}_manifest_path": run / "metadata" / v for k, v in MANIFESTS.items()})
    assert build_evidence_index(cfg).status == "complete"
    res = build_evidence_index(EvidenceIndexConfig(run_dir=run, frame_manifest_path=tmp_path / "nope.json",
                                                   existing_outputs="overwrite"))
    assert res.status == "failed" and res.error_type == "ManifestError" and "frame manifest not found" in res.error


def test_optional_manifests_may_be_absent(tmp_path):
    run = make_run(tmp_path)
    (run / "metadata" / "frame_manifest.json").unlink()
    (run / "metadata" / "preprocessing_manifest.json").unlink()
    res = build(run)
    data = load(run)
    assert res.status == "complete"
    c = codes(data)
    assert {"MISSING_OPTIONAL_MANIFEST", "ORIGINAL_FRAME_UNRESOLVED"} <= c
    assert sum(1 for i in data["validation"]["issues"] if i["code"] == "ORIGINAL_FRAME_UNRESOLVED") == 1
    r = rec_of(data, "DET_000000")
    assert r["original_frame_path"] is None and r["processed_image_path"] == "preprocessed/frame_000000.jpg"
    assert data["source_video"]["video_fps"] is None and r["source_video_id"] == "VID_ABC123"
    assert set(data["source_manifests"]) == {"detection_manifest", "clustering_manifest"}


# ----------------------------------------------------------------- failed runs
def test_failed_runs_for_unusable_inputs(tmp_path):
    def expect_failed(run, text):
        res = build(run)
        assert res.status == "failed" and res.error_type == "ManifestError", (res.error_type, res.error)
        assert text in res.error
        assert not (run / "metadata" / "evidence_index.json").exists()

    run = make_run(tmp_path, run_id="a")
    (run / "metadata" / "detection_manifest.json").unlink()
    expect_failed(run, "detection manifest not found")
    run = make_run(tmp_path, run_id="b")
    (run / "metadata" / "clustering_manifest.json").unlink()
    expect_failed(run, "clustering manifest not found")
    run = make_run(tmp_path, run_id="c")
    (run / "metadata" / "clustering_manifest.json").write_text("{nope")
    expect_failed(run, "not valid JSON")
    run = make_run(tmp_path, run_id="d")
    edit(run, "detection", lambda m: m.update(schema_version="9.9"))
    expect_failed(run, "unsupported schema_version")
    run = make_run(tmp_path, run_id="e")
    edit(run, "clustering", lambda m: m.update(run_id="OTHER"))
    expect_failed(run, "run_id differs")
    run = make_run(tmp_path, run_id="f")
    edit(run, "preprocessing", lambda m: m.update(source_video_id="VID_OTHER"))
    expect_failed(run, "source_video_id differs")
    run = make_run(tmp_path, run_id="g")
    edit(run, "clustering", lambda m: m["observations"][0].pop("embedding_status"))
    expect_failed(run, "embedding_status")
    run = make_run(tmp_path, run_id="h")
    edit(run, "detection", lambda m: m["frames"][0].pop("detections"))
    expect_failed(run, "detections")
    run = make_run(tmp_path, run_id="i")
    edit(run, "detection", lambda m: m["frames"][0].update(timestamp_ms="1000"))
    expect_failed(run, "timestamp_ms")
    run = make_run(tmp_path, run_id="j")
    edit(run, "clustering", lambda m: m.update(clusters="nope"))
    expect_failed(run, "'clusters' must be a list")


def test_config_validation(tmp_path):
    run = make_run(tmp_path)
    assert build_evidence_index({"run_dir": run, "existing_outputs": "skip"}).error_type == "ConfigError"
    assert build_evidence_index({"run_dir": run, "write_csv": "yes"}).error_type == "ConfigError"
    assert build_evidence_index({"run_dir": run, "bogus": 1}).error_type == "ConfigError"
    assert build_evidence_index({"run_dir": tmp_path / "missing"}).error_type == "ConfigError"
    assert build_evidence_index({"run_dir": None}).error_type == "ConfigError"
    assert build_evidence_index(42).error_type == "ConfigError"
    assert not (run / "metadata" / "evidence_index.json").exists()


# ------------------------------------------------------- safety and determinism
def test_sources_are_never_modified(tmp_path):
    run = make_run(tmp_path)
    keep = {k: v for k, v in hash_tree(run).items()}
    build(run)
    after = hash_tree(run)
    assert {k: v for k, v in after.items() if not k.startswith("metadata/evidence_")} == keep
    assert not any(k.startswith(("faces", "frames", "embeddings", "preprocessed")) and k not in keep for k in after)


def test_rebuild_is_deterministic(tmp_path):
    run = make_run(tmp_path)
    build(run)
    a = load(run)
    build(run, existing_outputs="overwrite")
    b = load(run)
    for d in (a, b):
        d.pop("built_utc")
    assert a == b
    assert [r["record_id"] for r in a["evidence_records"]] == [f"EV_{i:06d}" for i in range(8)]


def test_existing_output_policy(tmp_path):
    run = make_run(tmp_path)
    build(run)
    before = hash_tree(run / "metadata")
    res = build(run)
    assert res.status == "failed" and res.error_type == "OutputExistsError" and hash_tree(run / "metadata") == before
    assert build(run, existing_outputs="overwrite").status == "complete"
    assert verify_index(run) == []


def test_csv_export(tmp_path):
    run = make_run(tmp_path)
    res = build(run)
    rows = list(csv.DictReader(open(res.csv_path, newline="", encoding="utf-8")))
    assert len(rows) == 8 and tuple(rows[0]) == ei.CSV_COLUMNS
    r = rows[0]
    assert (r["detection_id"], r["cluster_id"], r["timestamp_ms"], r["bbox_x_min"], r["bbox_y_max"]) == ("DET_000000", "U01", "0", "4", "26")
    assert rows[1]["cluster_id"] == "" and rows[4]["issue_codes"] == "NOT_EMBEDDED"
    run2 = make_run(tmp_path, run_id="b")
    res2 = build(run2, write_csv=False)
    assert res2.csv_path is None and not (run2 / "metadata" / "evidence_index.csv").exists()


# ------------------------------------------------------------------ query interface
def test_get_cluster_evidence_and_traceability(tmp_path):
    run = make_run(tmp_path)
    build(run)
    idx = EvidenceIndex.load(run)
    ev = idx.get_cluster_evidence("U01")
    assert ev["provisional"] is True and ev["member_count"] == 2 and ev["source_video_ids"] == ["VID_ABC123"]
    assert (ev["first_observed_timestamp_ms"], ev["last_observed_timestamp_ms"], ev["distinct_frame_count"]) == (0, 2000, 2)
    assert [o["detection_id"] for o in ev["observations"]] == ["DET_000000", "DET_000002"] and "not proof" in ev["note"]
    for o in ev["observations"]:                                                         # cluster -> crop -> frame -> time -> video
        assert idx.resolve(o["face_crop_path"]).is_file() and idx.resolve(o["processed_image_path"]).is_file()
        orig = cv2.imread(str(idx.resolve(o["original_frame_path"])))
        assert orig is not None and orig.shape[:2] == (H, W)
        assert o["frame_id"].startswith("FRAME_") and isinstance(o["timestamp_ms"], int) and o["source_video_path"] == "cam.mp4"
        assert all(not isinstance(v, (bytes, bytearray)) for v in o.values())            # references, never image data
    assert idx.get_cluster_evidence("U99") is None


def test_get_observation_trace_and_frame(tmp_path):
    run = make_run(tmp_path)
    edit(run, "clustering", lambda m: None)
    build(run)
    idx = EvidenceIndex.load(run)
    o = idx.get_observation("DET_000004")
    assert o["embedding_status"] == "failed" and [i["code"] for i in o["issues"]] == ["NOT_EMBEDDED"] and "record_id" in o
    assert idx.get_observation("DET_999999") is None
    t = idx.trace("DET_000003")
    assert t["cluster_id"] == "U02" and t["face_crop"] == "faces/DET_000003.png" and t["original_frame"] == "frames/frame_000004.jpg"
    assert (t["frame_id"], t["source_frame_index"], t["timestamp_ms"], t["source_video_path"]) == ("FRAME_000002", 4, 2000, "cam.mp4")
    assert t["frame_detection_ids"] == ["DET_000002", "DET_000003"] and t["embedding"]["index"] == 3 and idx.trace("nope") is None
    f = idx.get_frame("FRAME_000002")
    assert f["timestamp_ms"] == 2000 and idx.get_frame("nope") is None
    assert [c["cluster_id"] for c in idx.list_clusters()] == ["U01", "U02"]
    o["cluster_id"] = "HACKED"                                                           # results are copies
    assert idx.get_observation("DET_000004")["cluster_id"] is None


def test_time_range_and_frame_queries(tmp_path):
    run = make_run(tmp_path)
    build(run)
    idx = EvidenceIndex.load(run)
    ids = lambda lst: [o["detection_id"] for o in lst]
    assert ids(idx.get_observations_in_time_range(0, 0)) == ["DET_000000", "DET_000001"]
    assert ids(idx.get_observations_in_time_range(1000, 2000)) == ["DET_000002", "DET_000003"]        # inclusive, frame 1 empty
    assert ids(idx.get_observations_in_time_range(2000, 3000)) == ["DET_000002", "DET_000003", "DET_000004"]
    assert ids(idx.get_observations_in_time_range(0, 10 ** 9)) == [f"DET_{i:06d}" for i in range(8)]
    assert idx.get_observations_in_time_range(5000, 9000) == [] and idx.get_observations_in_time_range(1, 999) == []
    for bad in ((5, 1), (1.5, 2), ("a", 2)):
        with pytest.raises(ValueError):
            idx.get_observations_in_time_range(*bad)
    assert ids(idx.get_observations_by_frame("FRAME_000004")) == ["DET_000005", "DET_000006", "DET_000007"]
    assert idx.get_observations_by_frame("FRAME_000001") == [] and idx.get_observations_by_frame("FRAME_NOPE") == []


def test_query_side_needs_only_the_standard_library():
    here = Path(ei.__file__).resolve().parent
    code = ("import sys, evidence_indexing; bad=[m for m in ('cv2','numpy','sklearn') if m in sys.modules]; "
            "assert not bad, bad; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(here), capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr
    src = Path(ei.__file__).read_text(encoding="utf-8")
    for name in ("frame_extraction", "preprocessing", "face_detection", "face_embedding_clustering"):
        assert f"import {name}" not in src and f"from {name}" not in src


# ----------------------------------------------------------------------- verify
def test_verify_index_detects_problems(tmp_path):
    run = make_run(tmp_path)
    build(run)
    assert verify_index(run) == []
    idxp, sump = run / "metadata" / "evidence_index.json", run / "metadata" / "evidence_summary.json"
    orig_i, orig_s = idxp.read_text(), sump.read_text()

    def tamper_index(fn):
        d = json.loads(orig_i)
        fn(d)
        idxp.write_text(json.dumps(d))
        out = verify_index(run)
        idxp.write_text(orig_i)
        return out

    assert any("record_counts" in p for p in tamper_index(lambda d: d["record_counts"].update(evidence_records=99)))
    assert any("not unique" in p for p in tamper_index(lambda d: d["evidence_records"][1].update(record_id="EV_000000")))
    assert any("members do not match" in p for p in tamper_index(lambda d: d["clusters"][0]["member_detection_ids"].pop()))
    assert any("first/last" in p for p in tamper_index(lambda d: d["clusters"][0].update(first_observed_timestamp_ms=5)))
    assert any("does not match the counts recomputed" in p for p in tamper_index(
        lambda d: d["evidence_records"][0].update(cluster_id=None, cluster_membership_status="unassigned")))
    s = json.loads(orig_s)
    s["clustered_detections"] = 99
    sump.write_text(json.dumps(s))
    assert any("clustered_detections" in p for p in verify_index(run))
    sump.write_text(orig_s)
    (run / "faces" / "DET_000000.png").unlink()
    assert any("no longer exists" in p for p in verify_index(run))
    cv2.imwrite(str(run / "faces" / "DET_000000.png"), _img(24, 24, 500))
    edit(run, "clustering", lambda m: m.update(note="edited after the index was built"))
    assert any("CHANGED since the index was built" in p for p in verify_index(run))
    (run / "metadata" / "evidence_index.json").unlink()
    assert verify_index(run) != []
    assert verify_index(tmp_path / "nothing") != []


def test_index_loading_errors(tmp_path):
    with pytest.raises(ei.IndexFormatError):
        EvidenceIndex.load(tmp_path / "nothing")
    (tmp_path / "metadata").mkdir()
    p = tmp_path / "metadata" / "evidence_index.json"
    p.write_text("{x")
    with pytest.raises(ei.IndexFormatError):
        EvidenceIndex.load(tmp_path)
    p.write_text(json.dumps({"schema_version": "1.0"}))
    with pytest.raises(ei.IndexFormatError):
        EvidenceIndex.load(tmp_path)
    p.write_text(json.dumps({"schema_version": "7"}))
    with pytest.raises(ei.IndexFormatError):
        EvidenceIndex.load(p)


# ------------------------------------------------- schema, logging, CLI, integration
def test_schema_files_match_the_contract(tmp_path):
    here = Path(ei.__file__).resolve().parent
    si = json.loads((here / "evidence_index.schema.json").read_text())
    ss = json.loads((here / "evidence_summary.schema.json").read_text())
    run = make_run(tmp_path)
    build(run)
    data = load(run)
    summary = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert set(si["required"]) == set(ei.REQUIRED_INDEX_KEYS) <= set(data)
    rschema = si["properties"]["evidence_records"]["items"]
    assert set(rschema["required"]) == set(ei.REQUIRED_RECORD_KEYS) <= set(data["evidence_records"][0])
    assert set(ss["required"]) <= set(summary)
    assert set(ss["properties"]["clusters"]["items"]["required"]) <= set(summary["clusters"][0])


def test_logging_summary(tmp_path, caplog):
    run = make_run(tmp_path)
    with caplog.at_level(logging.INFO, logger="trace_ai.evidence_indexing"):
        build(run)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "records=8" in text and "frames=5" in text and "clusters=2" in text and "errors=0" in text and "duration=" in text


def test_cli_build_and_queries(tmp_path, capsys):
    run = make_run(tmp_path)
    assert ei.main(["--run-dir", str(run)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete" and payload["record_count"] == 8
    assert ei.main(["--run-dir", str(run)]) == 1                                         # outputs exist
    capsys.readouterr()
    out = lambda: json.loads(capsys.readouterr().out)
    assert ei.main(["--run-dir", str(run), "--cluster", "U01"]) == 0 and out()["member_count"] == 2
    assert ei.main(["--run-dir", str(run), "--cluster", "U77"]) == 1 and out()["found"] is False
    assert ei.main(["--run-dir", str(run), "--observation", "DET_000001"]) == 0 and out()["cluster_membership_status"] == "unassigned"
    assert ei.main(["--run-dir", str(run), "--trace", "DET_000002"]) == 0 and out()["original_frame"] == "frames/frame_000004.jpg"
    assert ei.main(["--run-dir", str(run), "--time-range", "0", "1000"]) == 0 and len(out()["observations"]) == 2
    assert ei.main(["--run-dir", str(run), "--time-range", "9", "1"]) == 2
    capsys.readouterr()
    assert ei.main(["--run-dir", str(run), "--frame", "FRAME_000002"]) == 0 and len(out()["observations"]) == 2
    assert ei.main(["--run-dir", str(run), "--unassigned", "--embedded-only"]) == 0 and len(out()["observations"]) == 2
    assert ei.main(["--run-dir", str(run), "--list-clusters"]) == 0 and len(out()["clusters"]) == 2
    assert ei.main(["--run-dir", str(run), "--summary"]) == 0 and out()["total_detections"] == 8
    assert ei.main(["--run-dir", str(run), "--verify"]) == 0 and out()["verified"] is True
    assert ei.main(["--index", str(run / "metadata" / "evidence_index.json"), "--list-clusters"]) == 0
    capsys.readouterr()
    (run / "faces" / "DET_000002.png").unlink()
    assert ei.main(["--run-dir", str(run), "--existing", "overwrite"]) == 3            # partial
    capsys.readouterr()
    assert ei.main(["--run-dir", str(tmp_path / "nothing"), "--cluster", "U01"]) == 1
    capsys.readouterr()
    (run / "metadata" / "detection_manifest.json").unlink()
    assert ei.main(["--run-dir", str(run), "--existing", "overwrite"]) == 1            # failed
    capsys.readouterr()
    assert ei.main(["--run-dir", str(tmp_path / "gone"), "--existing", "overwrite"]) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit):
        ei.main([])
    with pytest.raises(SystemExit):
        ei.main(["--cluster", "U01"])


def test_integration_with_real_chain_output(tmp_path):
    src = Path(__file__).resolve().parents[2] / "module4_embedding_clustering" / "examples" / "sample_run"
    if not (src / "metadata" / "clustering_manifest.json").is_file():
        pytest.skip("Module 4's example run (real Module 1-4 outputs) not found next to Module 5")
    run = tmp_path / "sample_run"
    shutil.copytree(src, run)
    for name in ("evidence_index.json", "evidence_summary.json", "evidence_index.csv"):
        (run / "metadata" / name).unlink(missing_ok=True)
    res = build(run)
    assert res.status == "complete" and res.error_count == 0, res.messages
    s = json.loads((run / "metadata" / "evidence_summary.json").read_text())
    assert (s["total_frames"], s["total_detections"], s["clustered_detections"], s["unassigned_detections"], s["cluster_count"]) == (3, 3, 2, 1, 1)
    idx = EvidenceIndex.load(run)
    ev = idx.get_cluster_evidence("U01")
    assert [o["detection_id"] for o in ev["observations"]] == ["DET_000000", "DET_000001"]
    for o in ev["observations"]:
        assert idx.resolve(o["face_crop_path"]).is_file() and idx.resolve(o["original_frame_path"]).is_file()
    assert [o["detection_id"] for o in idx.get_unassigned_observations()] == ["DET_000002"]
    assert verify_index(run) == []
