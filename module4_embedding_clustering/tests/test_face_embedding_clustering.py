"""Tests for TRACE-AI Module 4. Run from the module directory: ``pytest``.

Most tests use a scriptable fake embedder whose "identities" are encoded in the crop colour, so clustering,
ID assignment and evidence rules are tested exactly without model weights. The SFace adapter is tested
against a fake ``cv2.FaceRecognizerSF`` that follows OpenCV's documented API. An integration test runs on the
real face crops of Module 3's example run (with a test-only stand-in embedder); a real-model test runs only
when the SFace file is present. None of this measures real recognition accuracy.
"""
import csv
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import face_embedding_clustering as fe
from face_embedding_clustering import (EmbeddingClusteringConfig, EmbeddingOutput, FaceEmbedder,
                                       generate_embeddings_and_cluster, verify_run)

DIM = 16
LM_CROP = [[20, 25], [44, 25], [32, 35], [24, 48], [40, 48]]        # landmarks in crop coordinates


# ----------------------------------------------------------------------- helpers
def make_crop(identity, seed, size=64):
    """Solid colour encodes the identity (blue = 20*id+10); per-crop noise makes every crop unique."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 0] = 20 * identity + 10
    img[:, :, 1] = 120
    img[:, :, 2] = 200
    img += rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class ColorEmbedder(FaceEmbedder):
    """Embedding = one-hot of the colour-coded identity + per-crop noise (amplitude 0.2), unit-ish length."""
    name = "ColorEmbedder"

    def __init__(self, dim=DIM, hook=None):
        self._dim, self.hook, self.calls, self.landmarks_seen, self.closed = dim, hook, 0, [], False

    @property
    def version(self):
        return "color-1.0"

    @property
    def dimension(self):
        return self._dim

    def describe(self):
        return {"model_file": "none"}

    def embed(self, crop_bgr, landmarks_xy=None):
        i = self.calls
        self.calls += 1
        self.landmarks_seen.append(landmarks_xy)
        if self.hook is not None:
            forced = self.hook(i, crop_bgr)
            if forced is not None:
                return forced
        ident = int(round((float(crop_bgr[:, :, 0].mean()) - 10) / 20))
        rng = np.random.default_rng(int(crop_bgr.astype(np.int64).sum()) % (2 ** 32))
        v = rng.normal(0, 1, self._dim)
        v = 0.2 * v / np.linalg.norm(v)
        v[ident % self._dim] += 1.0
        return EmbeddingOutput(v.astype(np.float32), "landmarks_5pt" if landmarks_xy else "resize_only")

    def close(self):
        self.closed = True


def make_det_run(tmp_path, frames, run_id="runA", size=64, with_landmarks=False, unusable=(), det_status=None,
                 crop_fmt="png"):
    """Create a Module-3-style run. ``frames`` = list (one per frame) of lists of identity ints."""
    run = tmp_path / run_id
    (run / "faces").mkdir(parents=True)
    (run / "metadata").mkdir()
    frame_recs, n = [], 0
    for k, idents in enumerate(frames):
        base = {"frame_id": f"FRAME_{k:06d}", "source_frame_index": k * 30, "timestamp_ms": k * 1000,
                "processed_image_path": f"preprocessed/frame_{k * 30:06d}.png"}
        if k in unusable:
            frame_recs.append({**base, "status": "failed", "error": "input image not found", "detections": []})
            continue
        dets = []
        for ident in idents:
            did = f"DET_{n:06d}"
            name = f"{did}.{crop_fmt}"
            ok, buf = cv2.imencode("." + crop_fmt, make_crop(ident, n, size))
            assert ok
            (run / "faces" / name).write_bytes(buf.tobytes())
            det = {"detection_id": did, "face_crop_path": f"faces/{name}", "bbox_xyxy": [10 + n, 10, 10 + n + size, 10 + size],
                   "confidence": round(0.9 - 0.001 * n, 3), "crop_width": size, "crop_height": size,
                   "crop_bbox_xyxy": [8, 8, 8 + size, 8 + size]}
            if with_landmarks:
                det["landmarks_xy"] = [[x + 8, y + 8] for x, y in LM_CROP]
            dets.append(det)
            n += 1
        frame_recs.append({**base, "status": "success", "detections": dets})
    status = det_status or ("partial" if unusable else "complete")
    manifest = {"schema_version": "1.0", "run_id": run_id, "processing_status": status,
                "source_video": "cam.mp4", "source_video_id": "VID_ABC123", "frames": frame_recs,
                "input_frame_count": len(frames), "total_faces_detected": n,
                "frames_processed": len(frames) - len(unusable), "detector_name": "X", "detector_version": "1",
                "detector_config": {}, "source_preprocessing_manifest": "metadata/preprocessing_manifest.json"}
    (run / "metadata" / "detection_manifest.json").write_text(json.dumps(manifest))
    return run


def cfg(**kw):
    kw.setdefault("min_crop_size", 0)
    kw.setdefault("make_contact_sheet", False)
    return EmbeddingClusteringConfig(**kw)


def run_fake(run, embedder=None, **kw):
    return generate_embeddings_and_cluster(run, config=cfg(**kw), embedder=embedder or ColorEmbedder())


def load_out(res):
    return json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hash_tree(d):
    return {str(p.relative_to(d)): sha_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def by_cluster(m):
    out = {}
    for o in m["observations"]:
        out.setdefault(o["cluster_id"], []).append(o["detection_id"])
    return out


# identities across frames: A=0 (4 obs), B=1 (3 obs), C=2 (5 obs), 2 singletons (3, 4), spread over 8 frames
FRAMES = [[0, 1], [0, 2], [3, 2], [1, 0], [2, 1], [0], [2, 4], [2]]


# ------------------------------------------------------------ basic flow / schema
def test_embeds_clusters_and_writes_valid_manifest(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    assert res.status == "complete" and res.ok
    m = load_out(res)
    for key in fe.REQUIRED_MANIFEST_KEYS:
        assert key in m, key
    assert m["schema_version"] == "1.0" and m["run_id"] == "runA"
    assert m["source_detection_manifest"] == "metadata/detection_manifest.json"
    assert m["embedding_model"]["name"] == "ColorEmbedder" and m["embedding_dimension"] == DIM
    assert m["clustering_algorithm"] == "dbscan" and m["clustering_parameters"]["eps"] == 0.5
    assert "cosine" in m["similarity_metric"] and "l2" in m["embedding_normalization"]
    assert (m["input_detection_count"], m["valid_embedding_count"], m["failed_embedding_count"]) == (14, 14, 0)
    for o in m["observations"]:
        for key in fe.REQUIRED_OBSERVATION_KEYS:
            assert key in o, key
    for c in m["clusters"]:
        for key in fe.REQUIRED_CLUSTER_KEYS:
            assert key in c, key
    assert verify_run(run) == []


def test_clusters_identities_and_leaves_outliers_as_noise(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    m = load_out(res)
    groups = by_cluster(m)
    noise = groups.pop(None)
    # det ids by construction (frame: identities): 0:[0,1] 1:[0,2] 2:[3,2] 3:[1,0] 4:[2,1] 5:[0] 6:[2,4] 7:[2]
    #   -> DET0..13 in order; identity 0 = DET 0,2,7,10  identity 1 = DET 1,6,9  identity 2 = DET 3,5,8,11,13
    ident = {0: [0, 2, 7, 10], 1: [1, 6, 9], 2: [3, 5, 8, 11, 13]}
    expected = {tuple(f"DET_{d:06d}" for d in ds) for ds in ident.values()}
    assert {tuple(v) for v in groups.values()} == expected
    assert sorted(noise) == ["DET_000004", "DET_000012"]                 # the two singletons (identities 3 and 4)
    assert res.cluster_count == 3 and res.noise_observation_count == 2
    assert m["cluster_count"] == 3 and m["noise_observation_count"] == 2
    assert all(o["noise_reason"] == "no_dense_neighbourhood" for o in m["observations"] if o["cluster_id"] is None)


def test_frames_without_detections_and_unusable_frames(tmp_path):
    run = make_det_run(tmp_path, [[0], [], [0], [1], [1]], unusable=(3,))
    res = run_fake(run)
    m = load_out(res)
    assert res.status == "complete" and m["input_detection_count"] == 3             # zero-face + unusable frames add none
    assert m["source_processing_status"] == "partial"
    assert any("unusable upstream" in w for w in m["warnings"])
    assert verify_run(run) == []


def test_no_detections_at_all_is_complete_with_warning(tmp_path):
    run = make_det_run(tmp_path, [[], []])
    res = run_fake(run)
    m = load_out(res)
    assert res.status == "complete" and m["input_detection_count"] == 0 and m["cluster_count"] == 0
    assert any("no detections" in w for w in m["warnings"])
    assert np.load(run / "embeddings" / "embeddings.npy").shape == (0, DIM)
    assert verify_run(run) == []


# ---------------------------------------------------------- invalid / small crops
def test_missing_corrupt_empty_and_unsafe_crops_fail_per_observation(tmp_path):
    run = make_det_run(tmp_path, [[0, 0, 0, 0, 0, 0]])
    (run / "faces" / "DET_000001.png").unlink()
    (run / "faces" / "DET_000002.png").write_bytes(os.urandom(2000))
    (run / "faces" / "DET_000003.png").write_bytes(b"")
    mp = run / "metadata" / "detection_manifest.json"
    d = json.loads(mp.read_text())
    d["frames"][0]["detections"][4]["face_crop_path"] = "../outside.png"
    mp.write_text(json.dumps(d))
    res = run_fake(run)
    m = load_out(res)
    st = [o["embedding_status"] for o in m["observations"]]
    assert st == ["success", "failed", "failed", "failed", "failed", "success"]
    assert res.status == "partial" and (res.valid_embedding_count, res.failed_embedding_count) == (2, 4)
    errs = [o.get("error", "") for o in m["observations"]]
    assert "not found" in errs[1] and "decoded" in errs[2] and "empty" in errs[3] and "unsafe" in errs[4]
    assert all(o["cluster_id"] is None and o["embedding_index"] is None for o in m["observations"][1:5])
    assert m["observations"][1]["detection_id"] == "DET_000001"                     # identity kept
    assert verify_run(run) == []


def test_all_crops_failing_is_failed_but_manifest_is_written(tmp_path):
    run = make_det_run(tmp_path, [[0, 0]])
    for p in (run / "faces").iterdir():
        p.unlink()
    res = run_fake(run)
    assert res.status == "failed" and res.error_type == "NoEmbeddingsError"
    m = load_out(res)
    assert m["processing_status"] == "failed" and all(o["error"] for o in m["observations"])
    assert verify_run(run) == []


def test_small_crops_are_skipped_but_kept(tmp_path):
    run = make_det_run(tmp_path, [[0], [0], [0]], size=64)
    # replace the middle crop with a 30x30 one
    (run / "faces" / "DET_000001.png").write_bytes(cv2.imencode(".png", make_crop(0, 1, 30))[1].tobytes())
    res = run_fake(run, min_crop_size=40)
    m = load_out(res)
    mid = m["observations"][1]
    assert mid["embedding_status"] == "skipped" and "smaller than min_crop_size" in mid["error"]
    assert mid["cluster_id"] is None and mid["embedding_index"] is None
    assert (res.valid_embedding_count, res.skipped_embedding_count, res.failed_embedding_count) == (2, 1, 0)
    assert res.status == "complete" and any("skipped" in w for w in m["warnings"])
    assert m["input_detection_count"] == 3 and verify_run(run) == []


# ------------------------------------------------ embeddings: validity, normalisation
def test_bad_embedding_vectors_are_rejected_per_observation(tmp_path):
    def hook(i, crop):
        bad = {0: np.full(DIM, np.nan, np.float32), 1: np.full(DIM, np.inf, np.float32),
               2: np.zeros(DIM, np.float32), 3: np.ones(DIM + 3, np.float32)}
        return EmbeddingOutput(bad[i], "x") if i in bad else None

    run = make_det_run(tmp_path, [[0, 0, 0, 0, 1, 1]])
    res = run_fake(run, ColorEmbedder(hook=hook))
    m = load_out(res)
    assert [o["embedding_status"] for o in m["observations"]] == ["failed"] * 4 + ["success"] * 2
    errs = [o["error"] for o in m["observations"][:4]]
    assert "non-finite" in errs[0] and "non-finite" in errs[1] and "zero length" in errs[2] and "expected" in errs[3]
    assert res.status == "partial" and verify_run(run) == []


def test_embedder_exception_is_isolated(tmp_path):
    def hook(i, crop):
        if i == 1:
            raise RuntimeError("inference blew up")

    run = make_det_run(tmp_path, [[0, 0, 0]])
    res = run_fake(run, ColorEmbedder(hook=hook))
    m = load_out(res)
    assert [o["embedding_status"] for o in m["observations"]] == ["success", "failed", "success"]
    assert "inference blew up" in m["observations"][1]["error"] and res.status == "partial"


def test_normalisation_is_consistent_and_raw_is_kept(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    xn = np.load(run / "embeddings" / "embeddings.npy")
    xr = np.load(run / "embeddings" / "embeddings_raw.npy")
    assert xn.dtype == np.float32 and xn.shape == xr.shape == (14, DIM)
    assert np.allclose(np.linalg.norm(xn.astype(np.float64), axis=1), 1.0, atol=1e-5)
    assert np.allclose(xn, fe.l2_normalize(xr.astype(np.float64)), atol=1e-6)
    assert not np.allclose(np.linalg.norm(xr, axis=1), 1.0, atol=1e-3)               # raw really was not normalised
    assert np.isfinite(xn).all()
    assert verify_run(run) == []


def test_similarity_and_normalisation_helpers():
    e = np.eye(3)
    s = fe.cosine_similarity_matrix(e)
    assert np.allclose(s, np.eye(3))
    assert np.isclose(fe.cosine_similarity_matrix(np.array([[1.0, 0], [-1.0, 0]]))[0, 1], -1.0)
    v = fe.l2_normalize(np.array([3.0, 4.0]))
    assert np.allclose(v, [0.6, 0.8]) and np.isclose(np.linalg.norm(fe.l2_normalize(np.array([[2.0, 0, 0]]))), 1.0)
    for bad in (np.zeros(4), np.array([np.nan, 1.0])):
        with pytest.raises(ValueError):
            fe.l2_normalize(bad)
    a = fe.l2_normalize(np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))
    assert np.isclose(fe.cosine_similarity_matrix(a)[0, 1], 1 / np.sqrt(2))


# ------------------------------------------------ ID assignment and evidence rules
def test_id_assignment_rule_is_independent_of_dbscan_label_numbering():
    ts = [5000, 5000, 1000, 1000, 3000, 3000]
    frames = ["F5", "F6", "F1", "F2", "F3", "F4"]
    dets = ["DET_000010", "DET_000011", "DET_000020", "DET_000021", "DET_000005", "DET_000006"]
    base = [0, 0, 1, 1, 2, 2]
    perms = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]]
    results = []
    for p in perms:
        raw = [p[b] for b in base]
        ids, reasons, dissolved = fe.finalize_clusters(raw, ts, frames, dets, 2, 2)
        results.append(ids)
    assert all(r == results[0] for r in results)
    assert results[0] == ["U03", "U03", "U01", "U01", "U02", "U02"]               # by first timestamp: 1000, 3000, 5000


def test_id_tie_break_uses_smallest_detection_number_and_noise_stays_none():
    ts = [1000, 1000, 1000, 1000, 2000]
    frames = ["F1", "F2", "F1", "F2", "F9"]
    dets = ["DET_000030", "DET_000031", "DET_000002", "DET_000003", "DET_000050"]
    ids, reasons, _ = fe.finalize_clusters([0, 0, 1, 1, -1], ts, frames, dets, 2, 2)
    assert ids == ["U02", "U02", "U01", "U01", None]                              # tie on timestamp -> DET_000002 first
    assert reasons[4] == "no_dense_neighbourhood" and reasons[0] is None


def test_id_width_for_many_clusters():
    n = 120
    raw = [i // 2 for i in range(2 * n)]
    ts = [i // 2 * 10 for i in range(2 * n)]
    frames = [f"F{i}" for i in range(2 * n)]
    dets = [f"DET_{i:06d}" for i in range(2 * n)]
    ids, _, _ = fe.finalize_clusters(raw, ts, frames, dets, 2, 2)
    assert ids[0] == "U001" and ids[-1] == "U120" and len(set(ids)) == n
    ids2, _, _ = fe.finalize_clusters([0, 0, 1, 1], [0, 0, 5, 5], ["a", "b", "c", "d"], dets[:4], 2, 2)
    assert set(ids2) == {"U01", "U02"}


def test_evidence_rules_dissolve_weak_clusters(tmp_path):
    # identity 0: two faces in ONE frame only; identity 1: three faces in three frames; identity 2: one face
    run = make_det_run(tmp_path, [[0, 0, 1], [1], [1, 2]])
    res = run_fake(run)                                                           # min_distinct_frames=2 (default)
    m = load_out(res)
    g = by_cluster(m)
    assert sorted(g[None]) == ["DET_000000", "DET_000001", "DET_000005"]
    assert g["U01"] == ["DET_000002", "DET_000003", "DET_000004"]
    assert res.cluster_count == 1
    dis = m["dissolved_clusters"]
    assert len(dis) == 1 and dis[0]["reason"] == "dissolved_below_min_distinct_frames"
    assert dis[0]["member_detection_ids"] == ["DET_000000", "DET_000001"]
    reasons = {o["detection_id"]: o["noise_reason"] for o in m["observations"]}
    assert reasons["DET_000000"] == "dissolved_below_min_distinct_frames" and reasons["DET_000005"] == "no_dense_neighbourhood"
    res2 = run_fake(run, min_distinct_frames=1, existing_outputs="overwrite")
    assert res2.cluster_count == 2                                                # rule relaxed: the one-frame group survives
    res3 = run_fake(run, min_cluster_size=4, existing_outputs="overwrite")
    assert res3.cluster_count == 0
    assert {d["reason"] for d in load_out(res3)["dissolved_clusters"]} == {"dissolved_below_min_cluster_size"}


def test_same_frame_members_are_flagged_not_silently_trusted(tmp_path):
    # identity 0 appears in 3 frames, but frame 1 holds two faces of it (e.g. a duplicate/lookalike)
    run = make_det_run(tmp_path, [[0], [0, 0], [0]])
    res = run_fake(run)
    m = load_out(res)
    c = m["clusters"][0]
    assert c["member_count"] == 4 and c["distinct_frame_count"] == 3
    assert c["same_frame_conflict_count"] == 1 and c["quality_flags"] == ["same_frame_conflict"]
    assert any("more than one member" in w for w in m["warnings"])


# ------------------------------------------------ metadata, counts, determinism
def test_source_metadata_is_preserved_for_every_observation(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    m = load_out(res)
    src = json.loads((run / "metadata" / "detection_manifest.json").read_text())
    expected = {}
    for fr in src["frames"]:
        for d in fr["detections"]:
            expected[d["detection_id"]] = (fr["frame_id"], fr["source_frame_index"], fr["timestamp_ms"],
                                           fr["processed_image_path"], d["face_crop_path"], d["bbox_xyxy"], d["confidence"])
    assert [o["detection_id"] for o in m["observations"]] == list(expected)
    for o in m["observations"]:
        e = expected[o["detection_id"]]
        assert (o["frame_id"], o["source_frame_index"], o["timestamp_ms"], o["processed_image_path"],
                o["face_crop_path"], o["bbox_xyxy"], o["detection_confidence"]) == e
    assert m["source_video_id"] == "VID_ABC123" and m["source_video"] == "cam.mp4"


def test_cluster_records_counts_and_timestamps(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    m = load_out(run_fake(run))
    obs = {o["detection_id"]: o for o in m["observations"]}
    assert [c["cluster_id"] for c in m["clusters"]] == ["U01", "U02", "U03"]
    assert sum(c["member_count"] for c in m["clusters"]) == m["valid_embedding_count"] - m["noise_observation_count"] == 12
    for c in m["clusters"]:
        ts = [obs[d]["timestamp_ms"] for d in c["member_detection_ids"]]
        assert (c["first_observed_timestamp_ms"], c["last_observed_timestamp_ms"]) == (min(ts), max(ts))
        assert c["member_count"] == len(c["member_detection_ids"])
        assert c["representative_detection_id"] in c["member_detection_ids"]
        assert 0.9 < c["mean_pairwise_similarity"] <= 1.0
        for d in c["member_detection_ids"]:
            assert obs[d]["cluster_id"] == c["cluster_id"] and obs[d]["cluster_similarity"] > 0.9
    # U01 is the cluster seen first: identity A and B both first appear at t=0 -> tie -> smallest detection number
    assert m["clusters"][0]["first_observed_timestamp_ms"] == 0 and "DET_000000" in m["clusters"][0]["member_detection_ids"]


def test_repeat_runs_are_identical(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    a = generate_embeddings_and_cluster(run, output_dir=tmp_path / "A", config=cfg(), embedder=ColorEmbedder())
    b = generate_embeddings_and_cluster(run, output_dir=tmp_path / "B", config=cfg(), embedder=ColorEmbedder())
    ma, mb = load_out(a), load_out(b)
    assert ma["observations"] == mb["observations"] and ma["clusters"] == mb["clusters"]
    assert hash_tree(tmp_path / "A" / "embeddings") == hash_tree(tmp_path / "B" / "embeddings")
    assert verify_run(tmp_path / "A") == []


def test_embeddings_on_disk_match_re_embedding_the_crops(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    m = load_out(res)
    xn = np.load(run / "embeddings" / "embeddings.npy")
    emb = ColorEmbedder()
    for o in m["observations"]:
        crop = cv2.imdecode(np.fromfile(str(run / o["face_crop_path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        v = fe.l2_normalize(emb.embed(crop).vector.astype(np.float64))
        assert np.allclose(xn[o["embedding_index"]], v, atol=1e-6)
        assert o["embedding_path"] == "embeddings/embeddings.npy"
    assert sorted(o["embedding_index"] for o in m["observations"]) == list(range(14))


def test_landmarks_are_shifted_into_crop_coordinates(tmp_path):
    run = make_det_run(tmp_path, [[0, 0]], with_landmarks=True)
    emb = ColorEmbedder()
    res = run_fake(run, emb)
    assert emb.landmarks_seen[0] == [[float(x), float(y)] for x, y in LM_CROP]        # processed coords minus crop origin (8, 8)
    assert load_out(res)["alignment_counts"] == {"landmarks_5pt": 2}
    run2 = make_det_run(tmp_path, [[0, 0]], run_id="runB")                            # no landmarks in the manifest
    emb2 = ColorEmbedder()
    res2 = run_fake(run2, emb2)
    assert emb2.landmarks_seen == [None, None] and load_out(res2)["alignment_counts"] == {"resize_only": 2}
    assert emb.calls == 2


def test_mixed_alignment_methods_warn(tmp_path):
    run = make_det_run(tmp_path, [[0, 0, 0]], with_landmarks=True)
    mp = run / "metadata" / "detection_manifest.json"
    d = json.loads(mp.read_text())
    d["frames"][0]["detections"][1]["landmarks_xy"] = None
    mp.write_text(json.dumps(d))
    m = load_out(run_fake(run))
    assert m["alignment_counts"] == {"landmarks_5pt": 2, "resize_only": 1}
    assert any("mixed alignment" in w for w in m["warnings"])


# ------------------------------------------------------- policy, config, manifests
def test_existing_output_policy_and_owned_files_only(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    run_fake(run)
    before = hash_tree(run / "embeddings")
    mbefore = sha_file(run / "metadata" / "clustering_manifest.json")
    res = run_fake(run)
    assert res.status == "failed" and res.error_type == "OutputExistsError"
    assert hash_tree(run / "embeddings") == before and sha_file(run / "metadata" / "clustering_manifest.json") == mbefore
    (run / "clusters").mkdir(exist_ok=True)
    labels = run / "clusters" / "my_labels.csv"
    labels.write_text("detection_id,identity_label\nDET_000000,A\n")
    res = run_fake(run, eps=0.3, existing_outputs="overwrite")
    assert res.status == "complete" and labels.is_file()                              # user files are never deleted
    assert any("overwrote" in w for w in load_out(res)["warnings"]) and verify_run(run) == []


def test_embedder_problems_do_not_touch_old_outputs(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    run_fake(run)
    before = hash_tree(run)
    res = generate_embeddings_and_cluster(run, config=EmbeddingClusteringConfig(
        model_path=tmp_path / "missing.onnx", existing_outputs="overwrite"))
    assert res.status == "failed" and res.error_type == "EmbedderError" and "never downloaded automatically" in res.error
    assert hash_tree(run) == before


def test_invalid_detection_manifests_fail_cleanly(tmp_path):
    def broken(mutate, rid):
        run = make_det_run(tmp_path, [[0, 0], [1]], run_id=rid)
        mp = run / "metadata" / "detection_manifest.json"
        d = json.loads(mp.read_text())
        mutate(d)
        mp.write_text(json.dumps(d))
        return run

    dets = lambda d: d["frames"][0]["detections"]
    cases = {
        "nokey": lambda d: d.pop("frames"), "schema": lambda d: d.update(schema_version="9"),
        "failedstatus": lambda d: d.update(processing_status="failed"),
        "dupdet": lambda d: dets(d)[1].update(detection_id=dets(d)[0]["detection_id"]),
        "nobbox": lambda d: dets(d)[0].pop("bbox_xyxy"), "badbbox": lambda d: dets(d)[0].update(bbox_xyxy=[1, 2, 3]),
        "badconf": lambda d: dets(d)[0].update(confidence=7), "nopath": lambda d: dets(d)[0].update(face_crop_path=""),
        "nots": lambda d: d["frames"][0].pop("timestamp_ms"), "badframestatus": lambda d: d["frames"][0].update(status="odd"),
        "nodets": lambda d: d["frames"][0].pop("detections"),
    }
    for name, mutate in cases.items():
        run = broken(mutate, "r_" + name)
        res = run_fake(run)
        assert res.status == "failed" and res.error_type == "ManifestError", name
        assert not (run / "embeddings").exists() and not (run / "metadata" / "clustering_manifest.json").exists(), name
    run = make_det_run(tmp_path, [[0]], run_id="r_json")
    (run / "metadata" / "detection_manifest.json").write_text("{x")
    assert run_fake(run).error_type == "ManifestError"
    run = make_det_run(tmp_path, [[0]], run_id="r_gone")
    (run / "metadata" / "detection_manifest.json").unlink()
    assert run_fake(run).error_type == "ManifestError"


def test_config_validation(tmp_path):
    run = make_det_run(tmp_path, [[0, 0]])
    bad = [dict(eps=0), dict(eps=2.5), dict(eps=float("nan")), dict(min_samples=0), dict(min_samples=1.5),
           dict(min_cluster_size=0), dict(min_distinct_frames=0), dict(min_crop_size=-1), dict(device="tpu"),
           dict(similarity_metric="euclidean"), dict(clustering_algorithm="kmeans"), dict(embedder="arcface"),
           dict(existing_outputs="skip"), dict(random_seed=-1), dict(make_contact_sheet=1), dict(eps=True)]
    for kw in bad:
        res = generate_embeddings_and_cluster(run, config=kw, embedder=ColorEmbedder())
        assert res.status == "failed" and res.error_type == "ConfigError", kw
    assert generate_embeddings_and_cluster(run, config={"zzz": 1}).error_type == "ConfigError"
    assert generate_embeddings_and_cluster(run, config=3).error_type == "ConfigError"
    assert generate_embeddings_and_cluster(tmp_path / "nope").error_type == "ConfigError"
    assert generate_embeddings_and_cluster(None).error_type == "ConfigError"
    assert not (run / "embeddings").exists()


# ------------------------------------------------------------------ contact sheet
def test_contact_sheet_created_and_describes_clusters(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = generate_embeddings_and_cluster(run, config=cfg(make_contact_sheet=True), embedder=ColorEmbedder())
    sheet = run / "clusters" / "contact_sheet.jpg"
    assert res.contact_sheet_path == sheet and sheet.is_file()
    img = cv2.imdecode(np.fromfile(str(sheet), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == 10 * 100 + 4 and img.shape[0] > 3 * 130      # 10 thumbnails wide
    assert load_out(res)["contact_sheet"] == "clusters/contact_sheet.jpg" and verify_run(run) == []


def test_contact_sheet_is_never_narrower_than_its_text(tmp_path):
    run = make_det_run(tmp_path, [[0], [0]])
    res = generate_embeddings_and_cluster(run, config=cfg(make_contact_sheet=True, sheet_per_cluster=2), embedder=ColorEmbedder())
    img = cv2.imdecode(np.fromfile(str(res.contact_sheet_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] >= 900


def test_contact_sheet_edge_cases(tmp_path):
    run = make_det_run(tmp_path, [[0], [1]])                                        # everything is noise
    res = generate_embeddings_and_cluster(run, config=cfg(make_contact_sheet=True), embedder=ColorEmbedder())
    assert res.cluster_count == 0 and res.contact_sheet_path.is_file()
    run2 = make_det_run(tmp_path, [[], []], run_id="runB")
    r2 = generate_embeddings_and_cluster(run2, config=cfg(make_contact_sheet=True), embedder=ColorEmbedder())
    assert r2.contact_sheet_path.is_file()
    run3 = make_det_run(tmp_path, [[i, i] for i in range(6)], run_id="runC")
    r3 = generate_embeddings_and_cluster(run3, config=cfg(make_contact_sheet=True, sheet_max_clusters=2, min_distinct_frames=1),
                                         embedder=ColorEmbedder())
    assert r3.cluster_count == 6 and r3.contact_sheet_path.is_file()
    r4 = run_fake(make_det_run(tmp_path, [[0, 0]], run_id="runD"))
    assert r4.contact_sheet_path is None and not (tmp_path / "runD" / "clusters").exists()
    with pytest.raises(fe.EmbeddingClusteringError):
        fe.make_contact_sheet(tmp_path / "nothing")


# -------------------------------------------------------------------- verifier
def test_verify_run_catches_tampering(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    generate_embeddings_and_cluster(run, config=cfg(make_contact_sheet=True), embedder=ColorEmbedder())
    assert verify_run(run) == []
    mp = run / "metadata" / "clustering_manifest.json"
    orig = mp.read_text()

    def tamper(fn):
        m = json.loads(orig)
        fn(m)
        mp.write_text(json.dumps(m))
        out = verify_run(run)
        mp.write_text(orig)
        return out

    assert any("do not all carry" in p for p in tamper(lambda m: m["clusters"][0]["member_detection_ids"].pop()) + tamper(
        lambda m: m["observations"][0].update(cluster_id="U02")))
    assert any("timestamp" in p for p in tamper(lambda m: m["observations"][3].update(timestamp_ms=999)))
    assert any("first/last" in p for p in tamper(lambda m: m["clusters"][0].update(first_observed_timestamp_ms=7)))
    # parameters edited without re-running: the manifest stays self-consistent but no longer reproduces
    assert any("reproduce" in p for p in tamper(lambda m: m["clustering_parameters"].update(eps=0.0001)))
    assert any("counts" in p or "valid" in p for p in tamper(lambda m: m.update(valid_embedding_count=99)))
    assert any("not ordered" in p for p in tamper(lambda m: (m["clusters"].reverse())))
    xn = np.load(run / "embeddings" / "embeddings.npy")
    np.save(run / "embeddings" / "embeddings.npy", xn * 2.0)
    assert any("unit length" in p for p in verify_run(run))
    np.save(run / "embeddings" / "embeddings.npy", xn[:-1])
    assert any("shapes" in p for p in verify_run(run))
    np.save(run / "embeddings" / "embeddings.npy", xn)
    assert verify_run(run) == []
    (run / "embeddings" / "embeddings_raw.npy").unlink()
    assert any("unreadable" in p for p in verify_run(run))
    assert verify_run(tmp_path / "nothing") != []


# --------------------------------------------------- SFace adapter (fake OpenCV class)
class FakeSFInstance:
    def __init__(self, dim):
        self.dim, self.align_calls, self.feature_shapes = dim, [], []

    def alignCrop(self, img, row):
        self.align_calls.append((img.shape, np.array(row, dtype=np.float32)))
        return np.full((112, 112, 3), 77, dtype=np.uint8)

    def feature(self, aligned):
        self.feature_shapes.append(aligned.shape)
        rng = np.random.default_rng(int(aligned.mean()) + len(self.feature_shapes))
        return rng.normal(size=(1, self.dim)).astype(np.float32)


class FakeSF:
    created, error, dim = [], None, 128

    @staticmethod
    def create(model, config, backend_id=0, target_id=0):
        if FakeSF.error is not None:
            raise FakeSF.error
        inst = FakeSFInstance(FakeSF.dim)
        FakeSF.created.append({"model": model, "config": config, "backend": backend_id, "target": target_id, "inst": inst})
        return inst


def reset_sf(error=None, dim=128):
    FakeSF.created, FakeSF.error, FakeSF.dim = [], error, dim


def fake_model(tmp_path, content=None):
    p = tmp_path / "fake_sface.onnx"
    p.write_bytes(content if content is not None else b"FAKE-ONNX" * 200)
    return p


def test_sface_adapter_uses_alignment_when_landmarks_exist_and_resize_otherwise(tmp_path, monkeypatch):
    reset_sf()
    monkeypatch.setattr(fe.cv2, "FaceRecognizerSF", FakeSF)
    model = fake_model(tmp_path)
    emb = fe.SFaceEmbedder(model, "cpu")
    assert emb.dimension == 128 and emb.name == "SFace" and "OpenCV" in emb.version
    created = FakeSF.created[0]
    assert created["model"] == str(model) and created["config"] == ""
    assert (created["backend"], created["target"]) == (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
    crop = make_crop(0, 1, 80)
    out = emb.embed(crop, LM_CROP)
    inst = created["inst"]
    shape, row = inst.align_calls[0]
    assert shape == (80, 80, 3) and row.shape == (15,) and row.dtype == np.float32
    assert list(row[:4]) == [0, 0, 80, 80] and list(row[4:14]) == [v for p in LM_CROP for v in p] and row[14] == 1.0
    assert out.alignment == "landmarks_5pt" and out.vector.shape == (128,) and out.vector.dtype == np.float32
    out2 = emb.embed(crop, None)
    assert out2.alignment == "resize_only" and len(inst.align_calls) == 1 and inst.feature_shapes[-1] == (112, 112, 3)
    out3 = emb.embed(make_crop(0, 2, 50), [[1, 2]] * 3)                              # wrong landmark count -> fallback
    assert out3.alignment == "resize_only"
    out4 = emb.embed(crop, [[float("nan"), 0]] * 5)
    assert out4.alignment == "resize_only"


def test_sface_end_to_end_records_model_identity(tmp_path, monkeypatch):
    reset_sf()
    monkeypatch.setattr(fe.cv2, "FaceRecognizerSF", FakeSF)
    model = fake_model(tmp_path)
    run = make_det_run(tmp_path, [[0, 0], [1]], with_landmarks=True)
    res = generate_embeddings_and_cluster(run, config=EmbeddingClusteringConfig(model_path=model, min_crop_size=0,
                                                                                make_contact_sheet=False))
    m = load_out(res)
    em = m["embedding_model"]
    assert res.status == "complete" and em["name"] == "SFace" and m["embedding_dimension"] == 128
    assert em["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest() and em["model_file"] == "fake_sface.onnx"
    assert m["alignment_counts"] == {"landmarks_5pt": 3} and verify_run(run) == []


def test_sface_dimension_mismatch_is_a_per_observation_failure(tmp_path, monkeypatch):
    reset_sf(dim=64)
    monkeypatch.setattr(fe.cv2, "FaceRecognizerSF", FakeSF)
    run = make_det_run(tmp_path, [[0, 0]])
    res = generate_embeddings_and_cluster(run, config=EmbeddingClusteringConfig(
        model_path=fake_model(tmp_path), min_crop_size=0, make_contact_sheet=False))
    assert res.status == "failed" and "expected 128" in load_out(res)["observations"][0]["error"]


def test_sface_model_problems_fail_clearly(tmp_path, monkeypatch):
    reset_sf()
    monkeypatch.setattr(fe.cv2, "FaceRecognizerSF", FakeSF)
    lfs = fake_model(tmp_path, b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 38696353\n")
    for model, text in [(tmp_path / "missing.onnx", "not found"), (lfs, "not a valid model"),
                        (fake_model(tmp_path, b"tiny"), "not a valid model")]:
        with pytest.raises(fe.EmbedderError) as info:
            fe.SFaceEmbedder(model, "cpu")
        assert text in str(info.value) and "never downloaded automatically" in str(info.value)
    reset_sf(error=cv2.error("bad onnx"))
    with pytest.raises(fe.EmbedderError):
        fe.SFaceEmbedder(fake_model(tmp_path), "cpu")

    class NoCuda:
        @staticmethod
        def getCudaEnabledDeviceCount():
            return 0

    reset_sf()
    monkeypatch.setattr(fe.cv2, "cuda", NoCuda)
    with pytest.raises(fe.EmbedderError):
        fe.SFaceEmbedder(fake_model(tmp_path), "cuda")


def test_model_path_resolution_order(tmp_path):
    default = fe._resolve_model_path(EmbeddingClusteringConfig())
    assert default.name == fe.DEFAULT_MODEL_FILENAME and default.parent.name == "models"
    old = os.environ.get(fe.MODEL_ENV_VAR)
    try:
        os.environ[fe.MODEL_ENV_VAR] = str(tmp_path / "env.onnx")
        assert fe._resolve_model_path(EmbeddingClusteringConfig()) == tmp_path / "env.onnx"
        assert fe._resolve_model_path(EmbeddingClusteringConfig(model_path=tmp_path / "c.onnx")) == tmp_path / "c.onnx"
    finally:
        if old is None:
            os.environ.pop(fe.MODEL_ENV_VAR, None)
        else:
            os.environ[fe.MODEL_ENV_VAR] = old


def test_check_model_function(tmp_path, monkeypatch):
    reset_sf()
    monkeypatch.setattr(fe.cv2, "FaceRecognizerSF", FakeSF)
    model = fake_model(tmp_path)
    info = fe.check_model({"model_path": model})
    assert info["ok"] and info["embedder"] == "SFace" and info["images"][0]["dimension"] == 128
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(cv2.imencode(".png", make_crop(0, 1, 70))[1].tobytes())
    b.write_bytes(cv2.imencode(".png", make_crop(1, 2, 70))[1].tobytes())
    two = fe.check_model({"model_path": model}, [a, b])
    assert -1.0 <= two["cosine_similarity"] <= 1.0 and "0.363" in two["note"]
    with pytest.raises(fe.ConfigError):
        fe.check_model({"model_path": model}, [tmp_path / "nope.png"])
    with pytest.raises(fe.EmbedderError):
        fe.check_model({"model_path": tmp_path / "missing.onnx"})


# ------------------------------------------------- evaluation, labels, calibration
def fake_manifest(preds):
    return {"observations": [{"detection_id": f"DET_{i:06d}", "embedding_status": "success", "cluster_id": c}
                             for i, c in enumerate(preds)]}


def test_evaluate_labels_exact_numbers():
    m = fake_manifest(["U01", "U01", "U01", "U01", "U02", None])
    labels = {f"DET_{i:06d}": l for i, l in enumerate(["A", "A", "A", "B", "B", "C"])}
    ev = fe.evaluate_labels(m, labels)
    assert ev["labeled_observations_used"] == 6 and ev["identities_in_labels"] == 3 and ev["predicted_clusters"] == 2
    assert ev["noise_among_labeled"] == 1 and ev["noise_rate"] == pytest.approx(1 / 6)
    assert ev["pairwise_precision"] == pytest.approx(3 / 6) and ev["pairwise_recall"] == pytest.approx(3 / 4)
    assert ev["pairwise_f1"] == pytest.approx(0.6)
    from sklearn.metrics import adjusted_rand_score
    pred = ["U01", "U01", "U01", "U01", "U02", "noise::DET_000005"]
    assert ev["adjusted_rand_index"] == pytest.approx(adjusted_rand_score(["A", "A", "A", "B", "B", "C"], pred))
    assert any("noisy" in w for w in ev["warnings"])                                  # tiny sample warning


def test_evaluate_labels_perfect_unknown_ids_and_edge_cases():
    m = fake_manifest(["U01"] * 20 + ["U02"] * 20)
    labels = {f"DET_{i:06d}": ("A" if i < 20 else "B") for i in range(40)}
    labels["DET_999999"] = "A"
    ev = fe.evaluate_labels(m, labels)
    assert ev["adjusted_rand_index"] == pytest.approx(1.0) and ev["v_measure"] == pytest.approx(1.0)
    assert ev["pairwise_precision"] == pytest.approx(1.0) and ev["pairwise_recall"] == pytest.approx(1.0)
    assert ev["labels_unknown_to_manifest"] == ["DET_999999"] and not ev["warnings"]
    one = fe.evaluate_labels(fake_manifest(["U01"]), {"DET_000000": "A"})
    assert one["adjusted_rand_index"] is None and any("fewer than 2" in w for w in one["warnings"])
    m2 = fake_manifest([None, None, None])
    m2["observations"][0]["embedding_status"] = "failed"
    ev2 = fe.evaluate_labels(m2, {f"DET_{i:06d}": "A" for i in range(3)})
    assert ev2["labeled_observations_used"] == 2 and ev2["labeled_without_embedding"] == 1
    assert ev2["pairwise_precision"] is None and ev2["pairwise_recall"] == pytest.approx(0.0)


def test_load_labels_csv(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("\ufeffDetection_ID, identity_label ,extra\nDET_000001,A,x\nDET_000002,,y\nDET_000003,B,\n")
    assert fe.load_labels_csv(p) == {"DET_000001": "A", "DET_000003": "B"}
    p.write_text("detection_id,identity_label\nDET_000001,A\nDET_000001,B\n")
    with pytest.raises(fe.EvaluationError):
        fe.load_labels_csv(p)
    p.write_text("id,label\n1,A\n")
    with pytest.raises(fe.EvaluationError):
        fe.load_labels_csv(p)
    with pytest.raises(fe.EvaluationError):
        fe.load_labels_csv(tmp_path / "nope.csv")


def test_sweep_parameters_shows_the_eps_trade_off_and_uses_labels(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    run_fake(run)
    before = hash_tree(run)
    truth = {0: [0, 2, 7, 10], 1: [1, 6, 9], 2: [3, 5, 8, 11, 13], 3: [4], 4: [12]}
    labels = {f"DET_{d:06d}": f"P{k}" for k, ds in truth.items() for d in ds}
    rows = fe.sweep_parameters(run, [0.001, 0.5, 1.6], labels=labels)
    assert [r["eps"] for r in rows] == [0.001, 0.5, 1.6]
    assert rows[0]["clusters"] == 0 and rows[0]["noise"] == 14                         # too strict: everything is noise
    assert rows[1]["clusters"] == 3 and rows[1]["noise"] == 2
    assert rows[1]["adjusted_rand_index"] > 0.9 and rows[1]["pairwise_precision"] == pytest.approx(1.0)
    assert rows[2]["clusters"] == 1 and rows[2]["noise"] == 0                          # too loose: different people merged
    assert rows[2]["clusters_with_same_frame_conflict"] == 1 and rows[2]["pairwise_precision"] < 0.5
    assert rows[1]["adjusted_rand_index"] > rows[2]["adjusted_rand_index"]
    two = fe.sweep_parameters(run, [0.5], min_samples_values=[2, 5])
    assert [r["min_samples"] for r in two] == [2, 5] and two[1]["clusters"] <= two[0]["clusters"]
    assert hash_tree(run) == before                                                    # sweeps never modify files
    with pytest.raises(fe.EvaluationError):
        fe.sweep_parameters(tmp_path / "nothing", [0.5])


def test_labels_template(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    run_fake(run)
    out = fe.write_labels_template(run)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    assert out == run / "clusters" / "labels_template.csv" and len(rows) == 14
    assert list(rows[0]) == ["detection_id", "face_crop_path", "cluster_id_at_export", "identity_label"]
    assert all(r["identity_label"] == "" for r in rows)
    with pytest.raises(fe.EvaluationError):
        fe.write_labels_template(run)
    assert fe.write_labels_template(run, overwrite=True) == out


def test_join_observations_gives_the_next_stage_everything_it_needs(tmp_path):
    run = make_det_run(tmp_path, FRAMES)
    res = run_fake(run)
    cm = load_out(res)
    dm = json.loads((run / "metadata" / "detection_manifest.json").read_text())
    joined = fe.join_observations(cm, dm)
    assert len(joined) == 14
    need = {"detection_id", "cluster_id", "face_crop_path", "embedding_path", "embedding_index", "detection_confidence",
            "bbox_xyxy", "frame_id", "source_frame_index", "timestamp_ms", "source_video_id", "source_video"}
    assert need <= set(joined[0])
    assert sum(j["cluster_id"] is None for j in joined) == 2                            # unassigned observations are kept
    assert joined[0]["source_video_id"] == "VID_ABC123" and joined[0]["processed_image_path"].startswith("preprocessed/")


# --------------------------------------------------- schema, logging, CLI
def test_schema_file_matches_manifest_contract(tmp_path):
    schema = json.loads((Path(fe.__file__).parent / "clustering_manifest.schema.json").read_text())
    run = make_det_run(tmp_path, FRAMES)
    m = load_out(run_fake(run))
    assert set(schema["required"]) == set(fe.REQUIRED_MANIFEST_KEYS) <= set(m)
    o = schema["properties"]["observations"]["items"]
    c = schema["properties"]["clusters"]["items"]
    assert set(o["required"]) == set(fe.REQUIRED_OBSERVATION_KEYS) <= set(m["observations"][0])
    assert set(c["required"]) == set(fe.REQUIRED_CLUSTER_KEYS) <= set(m["clusters"][0])


def test_logging_summary(tmp_path, caplog):
    run = make_det_run(tmp_path, FRAMES)
    with caplog.at_level(logging.INFO, logger="trace_ai.face_embedding_clustering"):
        run_fake(run)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "input=14" in text and "valid=14" in text and "clusters=3" in text and "noise=2" in text and "duration=" in text


def test_cli_exit_codes_and_utilities(tmp_path, capsys):
    run = make_det_run(tmp_path, FRAMES)
    old = fe.EMBEDDER_REGISTRY["sface"]
    fe.EMBEDDER_REGISTRY["sface"] = lambda c: ColorEmbedder()
    try:
        assert fe.main(["--run-dir", str(run), "--min-crop-size", "0"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "complete" and payload["cluster_count"] == 3
        assert Path(payload["contact_sheet_path"]).is_file()
        assert fe.main(["--verify-run", str(run)]) == 0
        assert json.loads(capsys.readouterr().out)["verified"] is True
        assert fe.main(["--run-dir", str(run)]) == 1                                    # outputs already exist
        capsys.readouterr()
        assert fe.main(["--run-dir", str(run), "--existing", "overwrite", "--eps", "9"]) == 2
        capsys.readouterr()
        (run / "faces" / "DET_000003.png").unlink()
        assert fe.main(["--run-dir", str(run), "--existing", "overwrite", "--min-crop-size", "0"]) == 3
        capsys.readouterr()
        assert fe.main(["--sweep", str(run), "--eps-values", "0.3,0.5"]) == 0
        assert len(json.loads(capsys.readouterr().out)["rows"]) == 2
        assert fe.main(["--export-labels-template", str(run)]) == 0
        capsys.readouterr()
        assert fe.main(["--export-labels-template", str(run)]) == 1                     # refuses to overwrite
        capsys.readouterr()
        lab = run / "my_labels.csv"
        lab.write_text("detection_id,identity_label\nDET_000000,A\nDET_000001,B\nDET_000002,A\n")
        assert fe.main(["--evaluate", str(run), "--labels", str(lab)]) == 0
        assert json.loads(capsys.readouterr().out)["labeled_observations_used"] == 3
        assert fe.main(["--make-contact-sheet", str(run)]) == 0
        capsys.readouterr()
        assert fe.main(["--check-model"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
    finally:
        fe.EMBEDDER_REGISTRY["sface"] = old
    assert fe.main(["--check-model", "--model", str(tmp_path / "missing.onnx")]) == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "EmbedderError"
    with pytest.raises(SystemExit):
        fe.main([])
    with pytest.raises(SystemExit):
        fe.main(["--evaluate", str(run)])


# ------------------------------------------- integration and optional real-data tests
def _sibling_example():
    return Path(__file__).resolve().parents[2] / "module3_face_detection" / "examples" / "sample_run"


def test_integration_with_real_module3_example_output(tmp_path):
    src = _sibling_example()
    if not (src / "metadata" / "detection_manifest.json").is_file():
        pytest.skip("Module 3's example run not found next to Module 4")
    run = tmp_path / "sample_run"
    shutil.copytree(src, run)
    from standin_embedder import PixelStandInEmbedder
    res = generate_embeddings_and_cluster(run, config=EmbeddingClusteringConfig(min_crop_size=40, min_distinct_frames=1),
                                          embedder=PixelStandInEmbedder())
    assert res.status == "complete" and res.input_detection_count == 3 and res.valid_embedding_count == 3
    m = load_out(res)
    dm = json.loads((run / "metadata" / "detection_manifest.json").read_text())
    assert [o["detection_id"] for o in m["observations"]] == ["DET_000000", "DET_000001", "DET_000002"]
    assert m["source_video_id"] == dm["source_video_id"] and m["source_detection_manifest"] == "metadata/detection_manifest.json"
    for o in m["observations"]:
        assert (run / o["face_crop_path"]).is_file() and o["alignment"] == "pixel_stand_in"
    assert verify_run(run) == [] and (run / "clusters" / "contact_sheet.jpg").is_file()
    assert len(fe.join_observations(m, dm)) == 3


def test_real_sface_model_if_available(tmp_path):
    model = fe._resolve_model_path(EmbeddingClusteringConfig())
    if not model.is_file():
        pytest.skip(f"SFace model not found at {model}; see models/README.md")
    info = fe.check_model({"model_path": model})
    assert info["ok"] and info["images"][0]["dimension"] == 128
    crop = _sibling_example() / "faces" / "DET_000000.jpg"
    if crop.is_file():
        same = fe.check_model({"model_path": model}, [crop, crop])
        assert same["cosine_similarity"] > 0.999                                        # identical input -> identical embedding
