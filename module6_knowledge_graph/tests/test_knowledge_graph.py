"""Tests for TRACE-AI Module 6. Run from the module directory: ``pytest``.

The fixture writes evidence indexes in the exact Module 5 schema (with designed embeddings), so each graph rule is
tested against valid and deliberately broken inputs. One integration test uses the real chain output shipped in
Module 5's example folder when present.
"""
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import knowledge_graph as kgm
from knowledge_graph import KnowledgeGraph, KnowledgeGraphConfig, build_knowledge_graph, verify_graph

DIM = 8
# one list per frame (frame k at k*1000 ms); items: "U01"/"U02"/... clustered, "noise" (embedded, no cluster), "failed", "skipped"
SPEC = [["U01", "noise"], [], ["U01", "U02"], ["failed"], ["U02", "skipped", "noise"]]
# DET0=U01@0 DET1=noise@0 | DET2=U01@2000 DET3=U02@2000 | DET4=failed@3000 | DET5=U02@4000 DET6=skipped@4000 DET7=noise@4000


# ----------------------------------------------------------------------- fixture
def _unit(i, dim=DIM):
    v = np.zeros(dim)
    v[i % dim] = 1.0
    return v


def make_index(tmp_path, spec=None, run_id="runA", video_id="VID_ABC", video_path="cam.mp4", centers=None, status="complete"):
    """Write <tmp>/<run_id>/metadata/evidence_index.json (+ embeddings) in the Module 5 schema; return the run dir."""
    spec = SPEC if spec is None else spec
    run = tmp_path / run_id
    (run / "metadata").mkdir(parents=True)
    (run / "embeddings").mkdir()
    rng = np.random.default_rng(7)
    labels = sorted({l for fr in spec for l in fr if l.startswith("U")})
    default_centers = {l: _unit(i) for i, l in enumerate(labels)}
    default_centers.update(centers or {})
    frames, records, rows, n = [], [], [], 0
    members = {}
    for k, items in enumerate(spec):
        fid, idx, ts = f"FRAME_{k:06d}", 2 * k, 1000 * k
        dets = []
        for j, label in enumerate(items):
            did = f"DET_{n:06d}"
            success = label not in ("failed", "skipped")
            clustered = label.startswith("U")
            rec = {"record_id": f"EV_{n:06d}", "run_id": run_id, "source_video_id": video_id, "source_video_path": video_path,
                   "frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts, "detection_id": did,
                   "cluster_id": label if clustered else None, "face_crop_path": f"faces/{did}.png",
                   "processed_image_path": f"preprocessed/frame_{idx:06d}.jpg", "original_frame_path": f"frames/frame_{idx:06d}.jpg",
                   "bbox_xyxy": [4 + 3 * j, 6, 24 + 3 * j, 26], "detection_confidence": round(0.9 - 0.01 * n, 2), "crop_width": 24,
                   "crop_height": 24, "embedding_path": None, "embedding_index": None, "embedding_dimension": None,
                   "embedding_status": "success" if success else label,
                   "cluster_membership_status": "clustered" if clustered else ("unassigned" if success else "not_embedded"),
                   "evidence_validation_status": "valid" if success else "warning", "issue_codes": [] if success else ["NOT_EMBEDDED"],
                   "error": None if success else "x", "detection_source": "detection_manifest", "crop_bbox_xyxy": [2, 4, 26, 28],
                   "bbox_xyxy_original_frame": [4.0, 6.0, 24.0, 26.0], "cluster_similarity": 0.8 if clustered else None,
                   "noise_reason": "no_dense_neighbourhood" if label == "noise" else None, "alignment": "resize_only"}
            if success:
                base = default_centers[label] if clustered else rng.normal(size=DIM)
                v = np.asarray(base, dtype=float) + 0.01 * rng.normal(size=DIM)
                rec.update(embedding_path="embeddings/embeddings.npy", embedding_index=len(rows), embedding_dimension=DIM)
                rows.append(v / np.linalg.norm(v))
            if clustered:
                members.setdefault(label, []).append(rec)
            records.append(rec)
            dets.append(did)
            n += 1
        frames.append({"frame_id": fid, "source_frame_index": idx, "timestamp_ms": ts,
                       "original_frame_path": f"frames/frame_{idx:06d}.jpg", "processed_image_path": f"preprocessed/frame_{idx:06d}.jpg",
                       "extraction_status": "extracted", "preprocessing_status": "success", "detection_status": "success",
                       "detection_count": len(dets), "detection_ids": dets, "original_width": 96, "original_height": 64,
                       "processed_width": 96, "processed_height": 64})
    np.save(run / "embeddings" / "embeddings.npy", np.array(rows, dtype=np.float32).reshape(len(rows), DIM))
    clusters = []
    for cid in sorted(members):
        recs = members[cid]
        per = {}
        for r in recs:
            per[r["frame_id"]] = per.get(r["frame_id"], 0) + 1
        conflicts = sum(1 for v in per.values() if v > 1)
        clusters.append({"cluster_id": cid, "member_detection_ids": [r["detection_id"] for r in recs], "member_count": len(recs),
                         "first_observed_timestamp_ms": min(r["timestamp_ms"] for r in recs),
                         "last_observed_timestamp_ms": max(r["timestamp_ms"] for r in recs), "distinct_frame_count": len(per),
                         "same_frame_conflict_count": conflicts, "frame_ids": sorted(per),
                         "quality_flags": ["same_frame_conflict"] if conflicts else [], "representative_detection_id": recs[0]["detection_id"],
                         "missing_member_detection_ids": []})
    index = {"schema_version": "1.0", "module": "evidence_indexing", "run_id": run_id, "built_utc": "2026-01-01T00:00:00+00:00",
             "indexing_status": status, "path_base": "x", "source_manifests": {},
             "source_video": {"source_video_id": video_id, "source_video_path": video_path, "video_fps": 2.0, "video_width": 96,
                              "video_height": 64, "video_frame_count": 2 * len(spec), "reported_duration_ms": 1000 * len(spec),
                              "timestamp_basis": "nominal"},
             "record_counts": {"frames": len(frames), "detections": len(records), "evidence_records": len(records),
                               "orphan_observations": 0, "clusters": len(clusters)},
             "validation": {"error_count": 0, "warning_count": 0, "issues": []}, "provisional_notice": "x",
             "frames": frames, "clusters": clusters, "evidence_records": records}
    (run / "metadata" / "evidence_index.json").write_text(json.dumps(index, indent=1))
    return run


def edit_index(run, fn):
    p = run / "metadata" / "evidence_index.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d, indent=1))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1))
    return Path(path)


def build(run, **kw):
    return build_knowledge_graph(KnowledgeGraphConfig(run_dir=run, **kw))


def load(run):
    return json.loads((run / "metadata" / "knowledge_graph.json").read_text())


def corr(run):
    return json.loads((run / "metadata" / "event_correlation.json").read_text())


def codes(g):
    return {i["code"] for i in g["validation"]["issues"]}


def by_type(g, t):
    return [n for n in g["nodes"] if n["type"] == t]


def edges_of(g, rel):
    return [e for e in g["edges"] if e["relation"] == rel]


def sha_tree(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).rglob("*")) if p.is_file()}


CAMERA = {"locations": [{"location_id": "LOC_X", "name": "Test location"}],
          "cameras": [{"camera_id": "CAM_X", "name": "Test camera", "location_id": "LOC_X"}],
          "videos": [{"source_video_id": "VID_ABC", "camera_id": "CAM_X"}]}


def events_file(tmp_path, events, name="events.json"):
    return write_json(tmp_path / name, {"schema_version": "1.0", "events": events})


EV_A = {"event_id": "EVT_A", "label": "Annotator label A", "start_ms": 1000, "end_ms": 2000,
        "detection_ids": ["DET_000003"], "cluster_ids": ["U01"]}
EV_B = {"event_id": "EVT_B", "label": "Annotator label B", "start_ms": 3000, "end_ms": 3500}
EV_C = {"event_id": "EVT_C", "label": "Annotator label C", "start_ms": 4000, "end_ms": 4000}


# ------------------------------------------------------------ default (identity + time) graph
def test_default_graph_from_the_evidence_index(tmp_path):
    run = make_index(tmp_path)
    res = build(run)
    assert res.status == "complete" and res.ok and res.error_count == 0 and (res.node_count, res.edge_count) == (16, 21)
    g = load(run)
    assert g["schema_version"] == "1.0" and g["run_id"] == "runA" and g["graph_status"] == "complete"
    assert g["counts"]["nodes_by_type"] == {"Video": 1, "Frame": 5, "Observation": 8, "AnonymousPerson": 2}
    assert g["counts"]["edges_by_relation"] == {"CONTAINS_FRAME": 5, "HAS_OBSERVATION": 8, "OBSERVED_AS": 4, "PRECEDES": 4}
    assert g["counts"]["edges_by_evidence_class"] == {"inferred": 8, "observed": 13}
    assert not by_type(g, "Camera") and not by_type(g, "Location") and not by_type(g, "Event")
    assert g["source"]["camera_metadata"] is None and g["source"]["event_annotations"] is None
    assert g["source"]["evidence_index"]["sha256"] == hashlib.sha256((run / "metadata" / "evidence_index.json").read_bytes()).hexdigest()
    assert set(g["graph_model"]["relations"]) == set(kgm.RELATION_MODEL) and "provisional" in g["provisional_notice"].lower()
    for name in ("knowledge_graph.json", "event_correlation.json"):
        assert (run / "metadata" / name).is_file()
    assert (run / "graph" / "knowledge_graph.graphml").is_file() and (run / "graph" / "knowledge_graph.html").is_file()
    assert verify_graph(run) == []


def test_node_and_edge_ids_are_stable_and_run_scoped(tmp_path):
    run = make_index(tmp_path)
    build(run)
    a = load(run)
    ids = {n["id"] for n in a["nodes"]}
    assert {"Video:VID_ABC", "Frame:runA:FRAME_000002", "Observation:runA:DET_000003", "AnonymousPerson:runA:U02"} <= ids
    for e in a["edges"]:
        assert e["edge_id"] == kgm._edge_id(e["relation"], e["source"], e["target"]) and e["edge_id"].startswith("EDGE_")
    build(run, existing_outputs="overwrite")
    b = load(run)
    for d in (a, b):
        d.pop("built_utc")
    assert a == b                                                           # deterministic, ordering included
    other = make_index(tmp_path, run_id="runB")                             # same cluster id, different run: never confusable
    build(other)
    assert "AnonymousPerson:runB:U01" in {n["id"] for n in load(other)["nodes"]}


def test_every_observation_links_back_to_its_frame_and_record(tmp_path):
    run = make_index(tmp_path)
    build(run)
    g = load(run)
    nodes = {n["id"]: n for n in g["nodes"]}
    has = {e["target"]: e for e in edges_of(g, "HAS_OBSERVATION")}
    for o in by_type(g, "Observation"):
        e = has[o["id"]]
        frame = nodes[e["source"]]
        assert frame["attributes"]["frame_id"] == o["attributes"]["frame_id"]
        assert frame["attributes"]["timestamp_ms"] == o["attributes"]["timestamp_ms"] and e["evidence_class"] == "observed"
        kinds = {(r["kind"], r.get("record_id") or r.get("frame_id")) for r in e["evidence"]}
        assert ("evidence_record", o["attributes"]["record_id"]) in kinds and ("evidence_frame", o["attributes"]["frame_id"]) in kinds
        assert o["provenance"]["record_id"] == o["attributes"]["record_id"]
    o3 = nodes["Observation:runA:DET_000003"]["attributes"]
    assert (o3["timestamp_ms"], o3["bbox_xyxy"], o3["face_crop_path"], o3["detection_confidence"]) == (2000, [7, 6, 27, 26], "faces/DET_000003.png", 0.87)
    assert nodes["Frame:runA:FRAME_000002"]["attributes"]["original_frame_path"] == "frames/frame_000004.jpg"


def test_cluster_membership_matches_the_evidence_index(tmp_path):
    run = make_index(tmp_path)
    build(run)
    g = load(run)
    idx = json.loads((run / "metadata" / "evidence_index.json").read_text())
    want = {(f"Observation:runA:{r['detection_id']}", f"AnonymousPerson:runA:{r['cluster_id']}")
            for r in idx["evidence_records"] if r["cluster_membership_status"] == "clustered"}
    assert {(e["source"], e["target"]) for e in edges_of(g, "OBSERVED_AS")} == want and len(want) == 4
    people = {n["attributes"]["cluster_id"]: n["attributes"] for n in by_type(g, "AnonymousPerson")}
    assert people["U01"]["member_count"] == 2 and (people["U01"]["first_observed_timestamp_ms"], people["U01"]["last_observed_timestamp_ms"]) == (0, 2000)
    assert people["U02"]["member_count"] == 2 and people["U02"]["provisional"] is True
    for e in edges_of(g, "OBSERVED_AS"):
        assert e["evidence_class"] == "inferred" and e["uncertainty"]["level"] == "provisional"
        assert e["attributes"]["cluster_similarity"] == 0.8 and "not a verified identity" in e["provenance"]["explanation"]
    unlinked = {n["attributes"]["detection_id"] for n in by_type(g, "Observation")} - {s.split(":")[-1] for s, _ in want}
    assert unlinked == {"DET_000001", "DET_000004", "DET_000006", "DET_000007"}                # noise + not embedded: kept, not linked


def test_every_edge_declares_its_class_rule_and_evidence(tmp_path):
    run = make_index(tmp_path)
    build(run)
    for e in load(run)["edges"]:
        model = kgm.RELATION_MODEL[e["relation"]]
        assert e["evidence_class"] in ("observed", "inferred", "uncertain") and e["evidence"]
        assert e["provenance"]["rule"] and e["provenance"]["explanation"] and e["provenance"]["source"] == "evidence_index"
        assert e["directed"] is model["directed"]


def test_precedes_is_only_adjacency_of_frames(tmp_path):
    run = make_index(tmp_path)

    def shuffle(d):
        d["frames"].reverse()                                                         # index order must not matter
        d["evidence_records"].reverse()

    edit_index(run, shuffle)
    build(run)
    g = load(run)
    nodes = {n["id"]: n for n in g["nodes"]}
    pre = sorted((nodes[e["source"]]["attributes"]["source_frame_index"], nodes[e["target"]]["attributes"]["source_frame_index"],
                  e["attributes"]["gap_ms"], e["attributes"]["gap_source_frames"]) for e in edges_of(g, "PRECEDES"))
    assert pre == [(0, 2, 1000, 2), (2, 4, 1000, 2), (4, 6, 1000, 2), (6, 8, 1000, 2)]
    assert all(nodes[e["source"]]["type"] == "Frame" == nodes[e["target"]]["type"] for e in edges_of(g, "PRECEDES"))
    assert all(e["evidence_class"] == "inferred" and "movement" in e["provenance"]["explanation"] for e in edges_of(g, "PRECEDES"))
    assert verify_graph(run) == []


def test_unsupported_relationships_are_not_created(tmp_path):
    run = make_index(tmp_path)
    build(run)
    g = load(run)
    assert set(g["counts"]["edges_by_relation"]) <= {"CONTAINS_FRAME", "HAS_OBSERVATION", "OBSERVED_AS", "PRECEDES"}
    assert not edges_of(g, "POSSIBLY_SAME_PERSON_AS") and not edges_of(g, "OBSERVED_BY_CAMERA") and not edges_of(g, "ASSOCIATED_WITH_EVENT")
    nodes = {n["id"]: n["type"] for n in g["nodes"]}
    assert not any(nodes[e["source"]] == "Observation" and nodes[e["target"]] == "Observation" for e in g["edges"])
    assert not any(nodes[e["source"]] == "AnonymousPerson" and nodes[e["target"]] == "AnonymousPerson" for e in g["edges"])
    text = " ".join(g["not_supported"]).lower()
    for phrase in ("movement", "cross-video", "identity", "no camera metadata", "no event annotations", "never merged", "wall-clock"):
        assert phrase in text, phrase


# ------------------------------------------------------------------- camera metadata
def test_camera_metadata_creates_camera_location_and_edges(tmp_path):
    run = make_index(tmp_path)
    cam = write_json(tmp_path / "cam.json", CAMERA)
    res = build(run, camera_metadata_path=cam)
    g = load(run)
    assert res.status == "complete" and (res.node_count, res.edge_count) == (18, 30)
    assert [n["id"] for n in by_type(g, "Camera")] == ["Camera:CAM_X"] and [n["id"] for n in by_type(g, "Location")] == ["Location:LOC_X"]
    assert len(edges_of(g, "OBSERVED_BY_CAMERA")) == 8 and len(edges_of(g, "LOCATED_AT")) == 1
    assert {e["evidence_class"] for e in edges_of(g, "OBSERVED_BY_CAMERA")} == {"inferred"}
    assert edges_of(g, "LOCATED_AT")[0]["evidence_class"] == "observed"
    assert g["source"]["camera_metadata"]["sha256"] and "no camera" not in " ".join(g["not_supported"]).lower()
    assert not edges_of(g, "PRECEDES")[0]["source"].startswith("Camera")                       # no movement/topology edges
    assert verify_graph(run) == []


def test_camera_metadata_mapping_problems(tmp_path):
    run = make_index(tmp_path, run_id="a")
    other = dict(CAMERA, videos=[{"source_video_id": "VID_OTHER", "camera_id": "CAM_X"}])
    res = build(run, camera_metadata_path=write_json(tmp_path / "c1.json", other))
    g = load(run)
    assert res.status == "complete" and not by_type(g, "Camera")
    assert {"VIDEO_NOT_MAPPED_TO_CAMERA", "CAMERA_METADATA_UNUSED"} <= codes(g)
    run = make_index(tmp_path, run_id="b")
    bypath = dict(CAMERA, videos=[{"source_video_path": "cam.mp4", "camera_id": "CAM_X"}])           # matched by recorded path
    build(run, camera_metadata_path=write_json(tmp_path / "c2.json", bypath))
    assert by_type(load(run), "Camera")
    run = make_index(tmp_path, run_id="c")
    nolocation = {"cameras": [{"camera_id": "CAM_Y"}], "videos": [{"source_video_id": "VID_ABC", "camera_id": "CAM_Y"}]}
    build(run, camera_metadata_path=write_json(tmp_path / "c3.json", nolocation))
    g = load(run)
    assert by_type(g, "Camera") and not by_type(g, "Location") and not edges_of(g, "LOCATED_AT")
    bad = {"c4": {"cameras": [{"camera_id": "A"}, {"camera_id": "A"}]}, "c5": {"cameras": [{"camera_id": "A", "location_id": "NOPE"}]},
           "c6": {"cameras": [{"camera_id": "A"}], "videos": [{"source_video_id": "V", "camera_id": "ZZ"}]},
           "c7": {"cameras": "x"}, "c8": {"cameras": [{"camera_id": "A"}], "videos": [{"camera_id": "A"}]}}
    for name, data in bad.items():
        r = build(make_index(tmp_path, run_id=name), camera_metadata_path=write_json(tmp_path / f"{name}.json", data))
        assert r.status == "failed" and r.error_type == "InputError", name


# ----------------------------------------------------------------------- events
def test_event_annotations_link_frames_by_time_range(tmp_path):
    run = make_index(tmp_path)
    res = build(run, event_annotations_path=events_file(tmp_path, [EV_A, EV_B, EV_C]))
    g = load(run)
    assert res.status == "complete"
    assert {n["attributes"]["label"] for n in by_type(g, "Event")} == {"Annotator label A", "Annotator label B", "Annotator label C"}
    assert by_type(g, "Event")[0]["id"].startswith("Event:EVT_")
    time_edges = [e for e in edges_of(g, "ASSOCIATED_WITH_EVENT") if e["attributes"]["basis"] == "time_overlap"]
    got = sorted((e["target"].split(":")[1], e["source"].split(":")[-1]) for e in time_edges)
    assert got == [("EVT_A", "FRAME_000001"), ("EVT_A", "FRAME_000002"), ("EVT_B", "FRAME_000003"), ("EVT_C", "FRAME_000004")]   # inclusive ends
    assert {e["evidence_class"] for e in time_edges} == {"inferred"}
    assert all("does not mean anyone in the frame is involved" in e["provenance"]["explanation"] for e in time_edges)
    assert all(any(r["kind"] == "event_annotation" and r["event_id"] == e["target"].split(":")[1] for r in e["evidence"]) for e in time_edges)
    assert "no event annotations" not in " ".join(g["not_supported"]).lower()
    assert verify_graph(run) == []


def test_explicit_event_links_are_observed_and_unknown_ones_are_not_created(tmp_path):
    run = make_index(tmp_path)
    bad = dict(EV_B, detection_ids=["DET_999999"], cluster_ids=["U77"])
    build(run, event_annotations_path=events_file(tmp_path, [EV_A, bad]))
    g = load(run)
    explicit = [e for e in edges_of(g, "ASSOCIATED_WITH_EVENT") if e["attributes"]["basis"].startswith("annotation_")]
    assert sorted((e["attributes"]["basis"], e["source"].split(":")[-1]) for e in explicit) == [
        ("annotation_cluster_ids", "U01"), ("annotation_detection_ids", "DET_000003")]
    assert {e["evidence_class"] for e in explicit} == {"observed"}
    cl = next(e for e in explicit if e["attributes"]["basis"] == "annotation_cluster_ids")
    assert cl["uncertainty"]["level"] == "provisional"
    assert "EVENT_REFERENCE_UNKNOWN" in codes(g)
    assert len([i for i in g["validation"]["issues"] if i["code"] == "EVENT_REFERENCE_UNKNOWN"]) == 2
    assert not any("U77" in e["source"] or "DET_999999" in e["source"] for e in g["edges"])


def test_event_warnings_and_video_mismatch(tmp_path):
    run = make_index(tmp_path)
    far = {"event_id": "EVT_FAR", "label": "far away", "start_ms": 90000, "end_ms": 99000}
    elsewhere = {"event_id": "EVT_VID", "label": "other video", "start_ms": 0, "end_ms": 9999, "source_video_id": "VID_OTHER"}
    build(run, event_annotations_path=events_file(tmp_path, [far, elsewhere]))
    g = load(run)
    assert {"EVENT_NO_FRAMES", "EVENT_VIDEO_MISMATCH"} <= codes(g)
    assert {n["attributes"]["event_id"] for n in by_type(g, "Event")} == {"EVT_FAR", "EVT_VID"}      # nodes exist: they were annotated
    assert not edges_of(g, "ASSOCIATED_WITH_EVENT")


def test_invalid_event_annotation_files_fail_cleanly(tmp_path):
    cases = {"dup": [EV_A, EV_A], "range": [dict(EV_A, start_ms=5, end_ms=1)], "label": [dict(EV_A, label=" ")],
             "noid": [{"label": "x", "start_ms": 1, "end_ms": 2}], "neg": [dict(EV_A, start_ms=-1)],
             "floats": [dict(EV_A, start_ms=1.5)], "ids": [dict(EV_A, detection_ids="DET_1")]}
    for name, evs in cases.items():
        res = build(make_index(tmp_path, run_id=name), event_annotations_path=events_file(tmp_path, evs, name + ".json"))
        assert res.status == "failed" and res.error_type == "InputError", name
    res = build(make_index(tmp_path, run_id="nofile"), event_annotations_path=tmp_path / "nope.json")
    assert res.status == "failed" and "not found" in res.error
    bad = write_json(tmp_path / "notlist.json", {"events": "x"})
    assert build(make_index(tmp_path, run_id="nl"), event_annotations_path=bad).error_type == "InputError"


def test_get_related_events_separates_explicit_links_from_time_overlap(tmp_path):
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A, EV_B, EV_C]))
    kg = KnowledgeGraph.load(run)
    u01 = {e["event_id"]: e for e in kg.get_related_events("U01")["events"]}
    assert set(u01) == {"EVT_A"} and u01["EVT_A"]["link_bases"] == ["annotation_cluster_ids", "time_overlap"]
    assert u01["EVT_A"]["evidence_class"] == "observed" and u01["EVT_A"]["label"] == "Annotator label A"
    assert u01["EVT_A"]["supporting_observation_ids"] == ["DET_000002"] and u01["EVT_A"]["supporting_frame_ids"] == ["FRAME_000002"]
    u02 = {e["event_id"]: e for e in kg.get_related_events("U02")["events"]}
    assert set(u02) == {"EVT_A", "EVT_C"}
    assert u02["EVT_A"]["link_bases"] == ["annotation_detection_ids", "time_overlap"]
    assert u02["EVT_C"]["link_bases"] == ["time_overlap"] and u02["EVT_C"]["evidence_class"] == "inferred"
    assert "does not imply involvement" in u02["EVT_C"]["note"] and u02["EVT_C"]["supporting_observation_ids"] == ["DET_000005"]
    assert all(x["evidence"] and x["edge_ids"] for x in u02.values())
    assert "none are generated" in kg.get_related_events("U02")["note"]
    assert kg.get_related_events("U99") is None
    run2 = make_index(tmp_path, run_id="b")
    build(run2)
    assert KnowledgeGraph.load(run2).get_related_events("U01")["events"] == []                 # no annotations -> no events


# ----------------------------------------------------- temporal ordering and correlation
def test_person_observations_are_time_ordered_with_evidence(tmp_path):
    run = make_index(tmp_path)
    edit_index(run, lambda d: d["evidence_records"].reverse())
    build(run)
    kg = KnowledgeGraph.load(run)
    p = kg.get_person_observations("U02")
    assert [o["detection_id"] for o in p["observations"]] == ["DET_000003", "DET_000005"]
    assert (p["first_observed_timestamp_ms"], p["last_observed_timestamp_ms"], p["observation_count"], p["distinct_frame_count"]) == (2000, 4000, 2, 2)
    o = p["observations"][0]
    assert o["face_crop_path"] == "faces/DET_000003.png" and o["original_frame_path"] == "frames/frame_000004.jpg"
    assert o["cluster_id"] == "U02" and o["edges"]["frame"].startswith("EDGE_") and o["edges"]["person"].startswith("EDGE_")
    assert p["provisional"] is True and p["evidence_class"] == "inferred" and len(p["evidence"]) == 2
    assert "not proof of continuous presence" in p["note"] and kg.get_person_observations("U99") is None


def test_time_range_query(tmp_path):
    run = make_index(tmp_path)
    build(run)
    kg = KnowledgeGraph.load(run)
    ids = lambda lst: [o["detection_id"] for o in lst]
    assert ids(kg.get_observations_in_time_range(0, 0)) == ["DET_000000", "DET_000001"]
    assert ids(kg.get_observations_in_time_range(1000, 2000)) == ["DET_000002", "DET_000003"]
    assert ids(kg.get_observations_in_time_range(0, 10 ** 9)) == [f"DET_{i:06d}" for i in range(8)]
    assert kg.get_observations_in_time_range(5000, 9000) == [] and kg.get_observations_in_time_range(1, 999) == []
    assert kg.get_observations_in_time_range(2000, 2000)[1]["cluster_id"] == "U02"
    for bad in ((5, 1), (1.5, 2), ("a", 2)):
        with pytest.raises(ValueError):
            kg.get_observations_in_time_range(*bad)


def test_correlation_groups_persons_bursts_and_co_observation(tmp_path):
    run = make_index(tmp_path, spec=[["U01"], ["U01"], [], [], ["U01", "U02"], ["U02"]])
    build(run, burst_gap_ms=1500)
    c = corr(run)
    assert c["parameters"]["burst_gap_ms"] == 1500 and set(c["rules"]) >= {"provisional_person", "co_observation", "possible_same_person"}
    groups = {g["group_id"]: g for g in c["candidate_groups"]}
    u01 = groups["GRP:person:U01"]
    assert u01["timestamps_ms"] == [0, 1000, 4000] and u01["supporting_observation_ids"] == ["DET_000000", "DET_000001", "DET_000002"]
    assert u01["observation_bursts"] == [{"start_ms": 0, "end_ms": 1000, "observation_count": 2, "detection_ids": ["DET_000000", "DET_000001"]},
                                         {"start_ms": 4000, "end_ms": 4000, "observation_count": 1, "detection_ids": ["DET_000002"]}]
    assert u01["evidence_class"] == "inferred" and "continuous presence" in u01["note"]
    co = groups["GRP:co:U01+U02"]
    assert co["frame_ids"] == ["FRAME_000004"] and co["timestamps_ms"] == [4000] and "does not establish any relationship" in co["note"]
    assert co["supporting_observation_ids"] == ["DET_000002", "DET_000003"]
    assert [g["group_type"] for g in c["candidate_groups"]] == ["provisional_person", "provisional_person", "co_observation"]
    build(run, burst_gap_ms=5000, existing_outputs="overwrite")
    assert len(corr(run)["candidate_groups"][0]["observation_bursts"]) == 1


def test_correlation_event_groups(tmp_path):
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A, EV_C]))
    groups = {g["group_id"]: g for g in corr(run)["candidate_groups"]}
    a = groups["GRP:event:EVT_A"]
    assert a["evidence_class"] == "observed" and a["explicit_links"] == {"detection_ids": ["DET_000003"], "cluster_ids": ["U01"], "evidence_class": "observed"}
    assert a["temporal_overlap"]["frame_ids"] == ["FRAME_000001", "FRAME_000002"] and a["temporal_overlap"]["cluster_ids"] == ["U01", "U02"]
    assert a["temporal_overlap"]["evidence_class"] == "inferred" and "does not imply involvement" in a["temporal_overlap"]["note"]
    assert a["supporting_observation_ids"] == ["DET_000002", "DET_000003"] and a["timestamps_ms"] == [2000]
    c = groups["GRP:event:EVT_C"]
    assert c["evidence_class"] == "inferred" and c["explicit_links"]["detection_ids"] == [] and c["temporal_overlap"]["cluster_ids"] == ["U02"]


# ------------------------------------------------------------ candidate matching (uncertain)
def _near_spec():
    return [["U01"], ["U01"], ["U02"], ["U02"], ["U03"], ["U03"]]


def test_candidate_matching_is_off_by_default(tmp_path):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": 0.97 * _unit(0) + 0.03 * _unit(1)})
    build(run)
    g = load(run)
    assert not edges_of(g, "POSSIBLY_SAME_PERSON_AS") and not [x for x in corr(run)["candidate_groups"] if x["group_type"] == "possible_same_person"]
    assert "candidate matching is disabled" in " ".join(g["not_supported"]).lower()


def test_candidate_matching_creates_only_labelled_uncertain_edges(tmp_path):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": 0.97 * _unit(0) + 0.03 * _unit(1), "U03": _unit(2)})
    before = {p: v for p, v in sha_tree(run / "embeddings").items()}
    res = build(run, enable_candidate_matching=True, candidate_min_similarity=0.8)
    g = load(run)
    cand = edges_of(g, "POSSIBLY_SAME_PERSON_AS")
    assert res.status == "complete" and len(cand) == 1
    e = cand[0]
    assert e["source"].endswith(":U01") and e["target"].endswith(":U02") and e["directed"] is False       # canonical, undirected
    assert e["evidence_class"] == "uncertain" and e["uncertainty"]["level"] == "uncertain" and "similar-looking" in e["uncertainty"]["reason"]
    assert e["provenance"]["rule"] == kgm.CANDIDATE_RULE_ID and e["provenance"]["source"] == "embedding_matching"
    assert e["attributes"]["centroid_cosine_similarity"] > 0.99 and e["attributes"]["threshold"] == 0.8
    assert "NOT merged" in e["provenance"]["explanation"] and len(e["evidence"]) == 3
    group = next(x for x in corr(run)["candidate_groups"] if x["group_type"] == "possible_same_person")
    assert group["uncertain"] is True and group["evidence_class"] == "uncertain" and group["cluster_ids"] == ["U01", "U02"]
    assert group["rule_id"] == kgm.CANDIDATE_RULE_ID and len(group["supporting_observation_ids"]) == 2 and group["timestamps_ms"] == [0, 1000, 2000, 3000]
    # never merges: persons, memberships and counts are exactly as in the evidence index
    assert {n["attributes"]["cluster_id"]: n["attributes"]["member_count"] for n in by_type(g, "AnonymousPerson")} == {"U01": 2, "U02": 2, "U03": 2}
    assert len(edges_of(g, "OBSERVED_AS")) == 6
    assert sha_tree(run / "embeddings") == before                                                           # embeddings untouched
    assert verify_graph(run) == []
    assert KnowledgeGraph.load(run).get_graph_neighbors("AnonymousPerson:runA:U01", "POSSIBLY_SAME_PERSON_AS")[0]["evidence_class"] == "uncertain"


def test_candidate_matching_rules_veto_threshold_and_min_members(tmp_path):
    near = {"U02": 0.97 * _unit(0) + 0.03 * _unit(1)}
    run = make_index(tmp_path, run_id="veto", spec=[["U01"], ["U01", "U02"], ["U02"]], centers=near)        # share a frame: vetoed
    build(run, enable_candidate_matching=True, candidate_min_similarity=0.5)
    assert not edges_of(load(run), "POSSIBLY_SAME_PERSON_AS")
    run = make_index(tmp_path, run_id="thr", spec=_near_spec(), centers={"U02": _unit(3), "U03": _unit(4)})  # nothing similar
    build(run, enable_candidate_matching=True, candidate_min_similarity=0.5)
    assert not edges_of(load(run), "POSSIBLY_SAME_PERSON_AS")
    run = make_index(tmp_path, run_id="mem", spec=[["U01"], ["U01"], ["U02"]], centers=near)                 # U02 has one member
    build(run, enable_candidate_matching=True, candidate_min_similarity=0.5)
    assert not edges_of(load(run), "POSSIBLY_SAME_PERSON_AS")
    build(run, enable_candidate_matching=True, candidate_min_similarity=0.5, candidate_min_members=1, existing_outputs="overwrite")
    assert len(edges_of(load(run), "POSSIBLY_SAME_PERSON_AS")) == 1


def test_candidate_matching_skips_gracefully_without_embeddings(tmp_path):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": _unit(0)})
    (run / "embeddings" / "embeddings.npy").unlink()
    res = build(run, enable_candidate_matching=True)
    g = load(run)
    assert res.status == "complete" and "CANDIDATE_MATCHING_SKIPPED" in codes(g) and not edges_of(g, "POSSIBLY_SAME_PERSON_AS")


# -------------------------------------------------------------- empty and partial inputs
def test_empty_and_minimal_inputs_produce_valid_output(tmp_path):
    run = make_index(tmp_path, run_id="a", spec=[[], []])
    res = build(run)
    g = load(run)
    assert res.status == "complete" and (res.node_count, res.edge_count) == (3, 3) and "NO_OBSERVATIONS" in codes(g)
    assert corr(run)["candidate_groups"] == [] and verify_graph(run) == []
    kg = KnowledgeGraph.load(run)
    assert kg.list_persons() == [] and kg.get_observations_in_time_range(0, 10 ** 6) == []
    run = make_index(tmp_path, run_id="b", spec=[])
    res = build(run)
    assert res.status == "complete" and res.node_count == 1 and verify_graph(run) == []
    run = make_index(tmp_path, run_id="c", spec=[["noise", "failed"], ["skipped"]])                       # nothing clustered
    res = build(run)
    g = load(run)
    assert res.status == "complete" and not by_type(g, "AnonymousPerson") and len(by_type(g, "Observation")) == 3 and verify_graph(run) == []


def test_inconsistent_index_gives_partial_graph_with_errors(tmp_path):
    run = make_index(tmp_path, run_id="a")
    edit_index(run, lambda d: d["evidence_records"][3].update(frame_id="FRAME_000099"))
    res = build(run)
    g = load(run)
    assert res.status == "partial" and "OBSERVATION_FRAME_MISSING" in codes(g)
    node = next(n for n in by_type(g, "Observation") if n["attributes"]["detection_id"] == "DET_000003")
    assert not [e for e in g["edges"] if e["target"] == node["id"] and e["relation"] == "HAS_OBSERVATION"]      # no invented link
    assert verify_graph(run) == []
    run = make_index(tmp_path, run_id="b")
    edit_index(run, lambda d: d["evidence_records"][0].update(timestamp_ms=999))
    build(run)
    assert "OBSERVATION_FRAME_MISMATCH" in codes(load(run))
    run = make_index(tmp_path, run_id="c")
    edit_index(run, lambda d: d["evidence_records"][1].update(cluster_id="U09", cluster_membership_status="invalid_cluster_reference"))
    res = build(run)
    assert res.status == "partial" and "MEMBERSHIP_MISMATCH" in codes(load(run))
    assert not any(e["source"].endswith("DET_000001") for e in edges_of(load(run), "OBSERVED_AS"))
    run = make_index(tmp_path, run_id="d")
    edit_index(run, lambda d: d["clusters"][0]["member_detection_ids"].append("DET_000001"))
    build(run)
    assert "PERSON_MEMBER_MISSING" in codes(load(run))
    run = make_index(tmp_path, run_id="e")
    edit_index(run, lambda d: d["clusters"][0]["member_detection_ids"].remove("DET_000002"))
    build(run)
    assert "MEMBERSHIP_MISMATCH" in codes(load(run))
    run = make_index(tmp_path, run_id="f")
    edit_index(run, lambda d: d["evidence_records"].append(dict(d["evidence_records"][0])))
    build(run)
    assert "DUPLICATE_OBSERVATION_ID" in codes(load(run)) and "Observation:f:DET_000000~2" in {n["id"] for n in load(run)["nodes"]}
    run = make_index(tmp_path, run_id="g")
    edit_index(run, lambda d: d["frames"].append(dict(d["frames"][0])))
    build(run)
    assert "DUPLICATE_FRAME" in codes(load(run))
    run = make_index(tmp_path, run_id="h")
    edit_index(run, lambda d: d["clusters"].append(dict(d["clusters"][0])))
    build(run)
    assert "DUPLICATE_CLUSTER" in codes(load(run))


def test_warnings_do_not_downgrade_the_graph(tmp_path):
    run = make_index(tmp_path, status="partial")
    edit_index(run, lambda d: d["evidence_records"][2].update(evidence_validation_status="invalid", issue_codes=["MISSING_CROP_FILE"]))
    res = build(run)
    g = load(run)
    assert res.status == "complete" and {"INDEX_NOT_COMPLETE", "EVIDENCE_RECORD_INVALID", "SAME_FRAME_CONFLICT"} - codes(g) == {"SAME_FRAME_CONFLICT"}
    assert next(n for n in by_type(g, "Observation") if n["attributes"]["detection_id"] == "DET_000002")["attributes"]["evidence_validation_status"] == "invalid"
    run2 = make_index(tmp_path, run_id="b", spec=[["U01", "U01"], ["U01"]])
    build(run2)
    g2 = load(run2)
    assert "SAME_FRAME_CONFLICT" in codes(g2) and by_type(g2, "AnonymousPerson")[0]["attributes"]["quality_flags"] == ["same_frame_conflict"]


def test_missing_video_id_uses_a_run_scoped_video_node(tmp_path):
    run = make_index(tmp_path)
    edit_index(run, lambda d: d["source_video"].update(source_video_id=None))
    build(run)
    g = load(run)
    assert "Video:unknown:runA" in {n["id"] for n in g["nodes"]} and "VIDEO_ID_MISSING" in codes(g)


# -------------------------------------------------------------------- failed builds
def test_failed_builds_for_unusable_inputs(tmp_path):
    def fails(run, text):
        res = build(run)
        assert res.status == "failed" and res.error_type == "InputError", (res.error_type, res.error)
        assert text in res.error
        assert not (run / "metadata" / "knowledge_graph.json").exists()

    run = make_index(tmp_path, run_id="a")
    (run / "metadata" / "evidence_index.json").unlink()
    fails(run, "evidence index not found")
    run = make_index(tmp_path, run_id="b")
    (run / "metadata" / "evidence_index.json").write_text("{nope")
    fails(run, "not valid JSON")
    run = make_index(tmp_path, run_id="c")
    edit_index(run, lambda d: d.update(schema_version="9.9"))
    fails(run, "unsupported evidence index schema_version")
    run = make_index(tmp_path, run_id="d")
    edit_index(run, lambda d: d.pop("clusters"))
    fails(run, "missing keys")
    run = make_index(tmp_path, run_id="e")
    edit_index(run, lambda d: d["frames"][0].update(timestamp_ms="x"))
    fails(run, "non-integer")
    run = make_index(tmp_path, run_id="f")
    edit_index(run, lambda d: d["evidence_records"][0].pop("cluster_membership_status"))
    fails(run, "cluster_membership_status")
    run = make_index(tmp_path, run_id="g")
    edit_index(run, lambda d: d.update(run_id=""))
    fails(run, "run_id")


def test_config_validation(tmp_path):
    run = make_index(tmp_path)
    for bad in ({"existing_outputs": "skip"}, {"write_graphml": 1}, {"burst_gap_ms": -1}, {"burst_gap_ms": 1.5},
                {"candidate_min_similarity": 2}, {"candidate_min_similarity": float("nan")}, {"candidate_min_members": 0},
                {"enable_candidate_matching": "yes"}):
        assert build_knowledge_graph({"run_dir": run, **bad}).error_type == "ConfigError", bad
    assert build_knowledge_graph({"run_dir": run, "bogus": 1}).error_type == "ConfigError"
    assert build_knowledge_graph({"run_dir": tmp_path / "nope"}).error_type == "ConfigError"
    assert build_knowledge_graph({"run_dir": None}).error_type == "ConfigError"
    assert build_knowledge_graph(3).error_type == "ConfigError"
    assert not (run / "metadata" / "knowledge_graph.json").exists()


# ------------------------------------------------------------------------ exports
def test_graph_exports_can_be_loaded_and_inspected(tmp_path):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": 0.97 * _unit(0) + 0.03 * _unit(1)})
    nasty = {"event_id": "EVT_X", "label": "</script><b>label & more", "start_ms": 0, "end_ms": 5000}
    build(run, enable_candidate_matching=True, event_annotations_path=events_file(tmp_path, [nasty]), camera_metadata_path=write_json(tmp_path / "c.json", CAMERA))
    g = load(run)
    kg = KnowledgeGraph.load(run)                                                         # JSON loads into the query class
    assert kg.data["counts"] == g["counts"]
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    tree = ET.parse(run / "graph" / "knowledge_graph.graphml").getroot()
    gnodes, gedges = tree.findall(f".//{ns}node"), tree.findall(f".//{ns}edge")
    assert len(gnodes) == g["counts"]["nodes"] and len(gedges) == g["counts"]["edges"]
    assert {e.get("id") for e in gedges} == {e["edge_id"] for e in g["edges"]}
    assert all(e.get("directed") is None for e in gedges)                                   # no directed/undirected mix
    undirected = [e for e in gedges if any(d.get("key") == "e_directed" and d.text == "false" for d in e.findall(f"{ns}data"))]
    assert len(undirected) == 1 and any(d.text == "POSSIBLY_SAME_PERSON_AS" for d in undirected[0].findall(f"{ns}data"))
    labels = {d.text for n in gnodes for d in n.findall(f"{ns}data") if d.get("key") == "n_label"}
    assert "</script><b>label & more" in labels                                           # XML-escaped round trip
    html = (run / "graph" / "knowledge_graph.html").read_text(encoding="utf-8")
    assert html.count("</script>") == 2 and "<b>label" not in html                        # embedded data cannot break out of the script tag
    data = json.loads(html.split('type="application/json">', 1)[1].split("</script>", 1)[0])
    assert data["graph"]["counts"]["nodes"] == g["counts"]["nodes"] and data["view"]["img_prefix"] == "../"
    assert "bursts" in data["view"] and "provisional" in html.lower()
    try:
        import networkx as nx
    except ImportError:
        nx = None
    if nx is not None:
        net = nx.read_graphml(run / "graph" / "knowledge_graph.graphml")
        assert net.number_of_nodes() == g["counts"]["nodes"] and net.number_of_edges() == g["counts"]["edges"]


def test_html_script_runs_against_a_fake_dom(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed; the generated HTML script was not executed")
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A, EV_B]))
    html = run / "graph" / "knowledge_graph.html"
    out = subprocess.run(["node", str(Path(__file__).parent / "html_smoke.js"), str(html)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout)
    assert info["circles"] == info["observations"] == 8 and info["event_rects"] == 2 and info["detail_rows_after_last_click"] >= 8
    assert info["notice_present"] and "errors 0" in info["summary"]


def test_exports_can_be_switched_off(tmp_path):
    run = make_index(tmp_path)
    res = build(run, write_graphml=False, write_html=False)
    assert res.graphml_path is None and res.html_path is None and not (run / "graph").exists()
    assert verify_graph(run) == []


# ----------------------------------------------------------------- query interface
def test_graph_neighbors_and_relationship_evidence(tmp_path):
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A]))
    kg = KnowledgeGraph.load(run)
    nb = kg.get_graph_neighbors("Observation:runA:DET_000003")
    rel = [(n["direction"], n["relation"], n["neighbor"]["id"], n["evidence_class"]) for n in nb]
    assert ("in", "HAS_OBSERVATION", "Frame:runA:FRAME_000002", "observed") in rel
    assert ("out", "OBSERVED_AS", "AnonymousPerson:runA:U02", "inferred") in rel
    assert ("out", "ASSOCIATED_WITH_EVENT", "Event:EVT_A", "observed") in rel
    assert all(n["evidence"] for n in nb)
    assert [n["relation"] for n in kg.get_graph_neighbors("Frame:runA:FRAME_000002", "PRECEDES", "out")] == ["PRECEDES"]
    assert kg.get_graph_neighbors("Frame:runA:FRAME_000002", direction="in")[0]["relation"] in ("CONTAINS_FRAME", "PRECEDES")
    assert kg.get_graph_neighbors("nope") is None
    with pytest.raises(ValueError):
        kg.get_graph_neighbors("Video:VID_ABC", direction="sideways")
    edge = next(n["edge_id"] for n in nb if n["relation"] == "OBSERVED_AS")
    ev = kg.get_evidence_for_relationship(edge)
    assert ev["relation"] == "OBSERVED_AS" and ev["evidence_class"] == "inferred" and ev["source"]["type"] == "Observation"
    assert ev["target"]["id"] == "AnonymousPerson:runA:U02" and ev["provenance"]["rule"] == "cluster_membership_from_module_4"
    assert ev["evidence"][0]["detection_id"] == "DET_000003" and ev["uncertainty"]["level"] == "provisional"
    assert "Module 4" in ev["provenance"]["explanation"] and ev["model"]["description"]
    assert kg.get_evidence_for_relationship("EDGE_nope") is None
    for g_edge in kg.data["edges"]:                                                       # every edge can be explained
        assert kg.get_evidence_for_relationship(g_edge["edge_id"])["evidence"]


def test_listing_and_node_lookup(tmp_path):
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A, EV_B]))
    kg = KnowledgeGraph.load(run)
    assert [p["cluster_id"] for p in kg.list_persons()] == ["U01", "U02"] and all(p["provisional"] for p in kg.list_persons())
    assert [e["event_id"] for e in kg.list_events()] == ["EVT_A", "EVT_B"]
    assert kg.get_node("Video:VID_ABC")["attributes"]["video_fps"] == 2.0 and kg.get_node("nope") is None
    copy_ = kg.get_node("Video:VID_ABC")
    copy_["attributes"]["video_fps"] = 99
    assert kg.get_node("Video:VID_ABC")["attributes"]["video_fps"] == 2.0                 # results are copies
    assert kg.resolve("faces/DET_000000.png") == (run / "faces" / "DET_000000.png") and kg.resolve(None) is None


def test_graph_loading_errors(tmp_path):
    with pytest.raises(kgm.GraphFormatError):
        KnowledgeGraph.load(tmp_path / "nothing")
    (tmp_path / "metadata").mkdir()
    p = tmp_path / "metadata" / "knowledge_graph.json"
    p.write_text("{x")
    with pytest.raises(kgm.GraphFormatError):
        KnowledgeGraph.load(tmp_path)
    p.write_text(json.dumps({"schema_version": "1.0"}))
    with pytest.raises(kgm.GraphFormatError):
        KnowledgeGraph.load(tmp_path)
    p.write_text(json.dumps({"schema_version": "7", "run_id": "x", "nodes": [], "edges": [], "counts": {}, "validation": {}}))
    with pytest.raises(kgm.GraphFormatError):
        KnowledgeGraph.load(p)


# --------------------------------------------------------------- verify, safety, paths
def test_verify_graph_detects_tampering_and_staleness(tmp_path):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": 0.97 * _unit(0) + 0.03 * _unit(1)})
    build(run, enable_candidate_matching=True, event_annotations_path=events_file(tmp_path, [EV_B]))
    assert verify_graph(run) == []
    gp = run / "metadata" / "knowledge_graph.json"
    orig = gp.read_text()

    def tamper(fn):
        d = json.loads(orig)
        fn(d)
        gp.write_text(json.dumps(d))
        out = verify_graph(run)
        gp.write_text(orig)
        return out

    assert any("not unique" in p for p in tamper(lambda d: d["nodes"].append(dict(d["nodes"][0]))))
    assert any("endpoint missing" in p for p in tamper(lambda d: d["edges"][0].update(target="Frame:runA:NOPE")))
    assert any("deterministic id" in p for p in tamper(lambda d: d["edges"][0].update(edge_id="EDGE_000000000000")))
    assert any("should be 'inferred'" in p for p in tamper(lambda d: next(e for e in d["edges"] if e["relation"] == "OBSERVED_AS").update(evidence_class="observed")))
    assert any("no uncertainty label" in p for p in tamper(lambda d: next(e for e in d["edges"] if e["relation"] == "POSSIBLY_SAME_PERSON_AS").update(uncertainty=None)))
    assert any("provisional label" in p for p in tamper(lambda d: next(e for e in d["edges"] if e["relation"] == "OBSERVED_AS").update(uncertainty=None)))
    assert any("not allowed" in p for p in tamper(lambda d: next(e for e in d["edges"] if e["relation"] == "HAS_OBSERVATION").update(
        source=next(n["id"] for n in d["nodes"] if n["type"] == "AnonymousPerson"))))
    assert any("adjacent-frame chain" in p for p in tamper(lambda d: d["edges"].remove(next(e for e in d["edges"] if e["relation"] == "PRECEDES"))))
    assert any("exactly one source-frame edge" in p for p in tamper(lambda d: d["edges"].remove(next(e for e in d["edges"] if e["relation"] == "HAS_OBSERVATION"))))
    assert any("counts do not match" in p for p in tamper(lambda d: d["counts"].update(nodes=1)))
    assert any("without supplied camera metadata" in p for p in tamper(lambda d: d["nodes"].append(
        {"id": "Camera:FAKE", "type": "Camera", "label": "x", "attributes": {}, "provenance": {}})))
    assert any("OBSERVED_AS edges do not match" in p for p in tamper(lambda d: d["edges"].remove(next(e for e in d["edges"] if e["relation"] == "OBSERVED_AS"))))
    cp = run / "metadata" / "event_correlation.json"
    corig = cp.read_text()
    c = json.loads(corig)
    c["candidate_groups"][0]["observation_count"] = 99
    cp.write_text(json.dumps(c))
    assert any("observation count differs" in p for p in verify_graph(run))
    cp.write_text(corig)
    edit_index(run, lambda d: d["evidence_records"][0].update(detection_confidence=0.1))
    assert any("CHANGED since the graph was built" in p for p in verify_graph(run))
    (run / "metadata" / "evidence_index.json").unlink()
    assert any("could not be read" in p for p in verify_graph(run))
    gp.unlink()
    assert verify_graph(run) != [] and verify_graph(tmp_path / "nothing") != []


def test_sources_are_never_modified(tmp_path):
    run = make_index(tmp_path)
    before = sha_tree(run)
    build(run, enable_candidate_matching=True)
    after = sha_tree(run)
    assert {k: v for k, v in after.items() if not k.startswith(("metadata/knowledge_graph", "metadata/event_correlation", "graph/"))} == before


def test_separate_output_dir_rebases_paths(tmp_path):
    run = make_index(tmp_path)
    before = sha_tree(run)
    out = tmp_path / "elsewhere" / "kg"
    res = build(run, output_dir=out)
    assert res.status == "complete" and res.output_root == out.resolve() and sha_tree(run) == before
    g = json.loads((out / "metadata" / "knowledge_graph.json").read_text())
    o = next(n for n in g["nodes"] if n["id"] == "Observation:runA:DET_000000")
    assert o["attributes"]["face_crop_path"] == "../../runA/faces/DET_000000.png"
    assert g["source"]["evidence_index"]["path"] == "../../runA/metadata/evidence_index.json"
    kg = KnowledgeGraph.load(out)
    assert kg.resolve(o["attributes"]["face_crop_path"]) == (run / "faces" / "DET_000000.png")
    assert verify_graph(out) == []


def test_explicit_evidence_index_path(tmp_path):
    run = make_index(tmp_path)
    res = build_knowledge_graph(KnowledgeGraphConfig(run_dir=run, evidence_index_path=run / "metadata" / "evidence_index.json"))
    assert res.status == "complete"
    res = build_knowledge_graph(KnowledgeGraphConfig(run_dir=run, evidence_index_path=tmp_path / "x.json", existing_outputs="overwrite"))
    assert res.status == "failed" and res.error_type == "InputError"


def test_existing_output_policy(tmp_path):
    run = make_index(tmp_path)
    build(run)
    before = sha_tree(run / "metadata")
    res = build(run)
    assert res.status == "failed" and res.error_type == "OutputExistsError" and sha_tree(run / "metadata") == before
    assert build(run, existing_outputs="overwrite").status == "complete" and verify_graph(run) == []


def test_query_side_needs_only_the_standard_library():
    here = Path(kgm.__file__).resolve().parent
    code = "import sys, knowledge_graph; bad=[m for m in ('numpy','cv2','sklearn','networkx') if m in sys.modules]; assert not bad, bad; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], cwd=str(here), capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr
    src = Path(kgm.__file__).read_text(encoding="utf-8")
    for name in ("frame_extraction", "preprocessing", "face_detection", "face_embedding_clustering", "evidence_indexing"):
        assert f"import {name}" not in src and f"from {name}" not in src


# ------------------------------------------------------- schema, logging, CLI, integration
def test_schema_files_match_the_output(tmp_path):
    here = Path(kgm.__file__).resolve().parent
    sg = json.loads((here / "knowledge_graph.schema.json").read_text())
    sc = json.loads((here / "event_correlation.schema.json").read_text())
    run = make_index(tmp_path)
    build(run, event_annotations_path=events_file(tmp_path, [EV_A]))
    g, c = load(run), corr(run)
    assert set(sg["required"]) <= set(g) and set(sc["required"]) <= set(c)
    assert set(sg["properties"]["nodes"]["items"]["required"]) <= set(g["nodes"][0])
    assert set(sg["properties"]["edges"]["items"]["required"]) <= set(g["edges"][0])
    assert set(sg["properties"]["edges"]["items"]["properties"]["relation"]["enum"]) == set(kgm.RELATION_MODEL)
    assert set(sg["properties"]["nodes"]["items"]["properties"]["type"]["enum"]) == set(kgm.TYPE_ORDER)
    assert set(sc["properties"]["candidate_groups"]["items"]["required"]) <= set(c["candidate_groups"][0])


def test_logging_summary(tmp_path, caplog):
    run = make_index(tmp_path)
    with caplog.at_level(logging.INFO, logger="trace_ai.knowledge_graph"):
        build(run)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "nodes=16" in text and "edges=21" in text and "errors=0" in text and "duration=" in text


def test_cli_build_and_queries(tmp_path, capsys):
    run = make_index(tmp_path)
    cam = write_json(tmp_path / "cam.json", CAMERA)
    ev = events_file(tmp_path, [EV_A, EV_C])
    assert kgm.main(["--run-dir", str(run), "--camera-metadata", str(cam), "--events", str(ev)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete" and payload["node_count"] == 20 and payload["error_count"] == 0
    assert kgm.main(["--run-dir", str(run)]) == 1                                         # exists
    capsys.readouterr()
    out = lambda: json.loads(capsys.readouterr().out)
    assert kgm.main(["--run-dir", str(run), "--person", "U01"]) == 0 and out()["observation_count"] == 2
    assert kgm.main(["--run-dir", str(run), "--person", "U77"]) == 1 and out()["found"] is False
    assert kgm.main(["--run-dir", str(run), "--events-for", "U02"]) == 0 and len(out()["events"]) == 2
    assert kgm.main(["--run-dir", str(run), "--time-range", "0", "1000"]) == 0 and len(out()["observations"]) == 2
    assert kgm.main(["--run-dir", str(run), "--time-range", "9", "1"]) == 2
    capsys.readouterr()
    assert kgm.main(["--run-dir", str(run), "--neighbors", "Observation:runA:DET_000003", "--relation", "OBSERVED_AS"]) == 0
    nb = out()
    assert [n["relation"] for n in nb["neighbors"]] == ["OBSERVED_AS"]
    assert kgm.main(["--run-dir", str(run), "--edge", nb["neighbors"][0]["edge_id"]]) == 0 and out()["evidence_class"] == "inferred"
    assert kgm.main(["--run-dir", str(run), "--edge", "EDGE_nope"]) == 1
    assert kgm.main(["--run-dir", str(run), "--neighbors", "nope"]) == 1
    capsys.readouterr()
    assert kgm.main(["--run-dir", str(run), "--list-persons"]) == 0 and len(out()["persons"]) == 2
    assert kgm.main(["--run-dir", str(run), "--list-events"]) == 0 and len(out()["events"]) == 2
    assert kgm.main(["--run-dir", str(run), "--summary"]) == 0 and out()["counts"]["nodes"] == 20
    assert kgm.main(["--run-dir", str(run), "--verify"]) == 0 and out()["verified"] is True
    assert kgm.main(["--graph", str(run / "metadata" / "knowledge_graph.json"), "--list-persons"]) == 0
    capsys.readouterr()
    assert kgm.main(["--run-dir", str(tmp_path / "nothing"), "--person", "U01"]) == 1
    capsys.readouterr()
    (run / "metadata" / "evidence_index.json").unlink()
    assert kgm.main(["--run-dir", str(run), "--existing", "overwrite"]) == 1                # failed build
    capsys.readouterr()
    assert kgm.main(["--run-dir", str(tmp_path / "gone"), "--existing", "overwrite"]) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit):
        kgm.main([])
    with pytest.raises(SystemExit):
        kgm.main(["--person", "U01"])


def test_cli_partial_and_candidate_flags(tmp_path, capsys):
    run = make_index(tmp_path, spec=_near_spec(), centers={"U02": 0.97 * _unit(0) + 0.03 * _unit(1)})
    edit_index(run, lambda d: d["evidence_records"][0].update(frame_id="FRAME_000099"))
    assert kgm.main(["--run-dir", str(run), "--candidate-matching", "--candidate-min-similarity", "0.8", "--no-html", "--no-graphml"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "partial" and payload["html_path"] is None
    assert len(edges_of(load(run), "POSSIBLY_SAME_PERSON_AS")) == 1


def _sibling_example():
    return Path(__file__).resolve().parents[2] / "module5_evidence_indexing" / "examples" / "sample_run"


def test_integration_with_real_module5_output(tmp_path):
    src = _sibling_example()
    if not (src / "metadata" / "evidence_index.json").is_file():
        pytest.skip("Module 5's example run (real chain output) not found next to Module 6")
    run = tmp_path / "sample_run"
    shutil.copytree(src, run)
    res = build(run)
    assert res.status == "complete" and res.error_count == 0, res.messages
    g = load(run)
    assert g["counts"]["nodes_by_type"] == {"Video": 1, "Frame": 3, "Observation": 3, "AnonymousPerson": 1}
    assert g["counts"]["edges_by_relation"] == {"CONTAINS_FRAME": 3, "HAS_OBSERVATION": 3, "OBSERVED_AS": 2, "PRECEDES": 2}
    assert not by_type(g, "Camera") and not by_type(g, "Event")
    kg = KnowledgeGraph.load(run)
    p = kg.get_person_observations("U01")
    assert [o["detection_id"] for o in p["observations"]] == ["DET_000000", "DET_000001"]
    for o in p["observations"]:
        assert kg.resolve(o["face_crop_path"]).is_file() and kg.resolve(o["original_frame_path"]).is_file()
    assert verify_graph(run) == []
