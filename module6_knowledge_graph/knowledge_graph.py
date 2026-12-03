"""TRACE-AI Module 6: event correlation and knowledge graph.

Turns the Module 5 evidence index into an explicit, documented graph of what the evidence supports, and a
deterministic event-correlation report. Every edge says how it is known:

  observed   stated verbatim by an input (the evidence index, or a file you supplied)
  inferred   produced by a deterministic rule from those inputs (cluster membership, time overlap, frame order)
  uncertain  a candidate that is NOT established (opt-in POSSIBLY_SAME_PERSON_AS)

A face observation is not an event. An AnonymousPerson is a provisional cluster of visually similar faces, never
an identity. Timestamps alone never create movement, travel, causality or identity claims: no such edges exist.
Camera, location and event information appears ONLY if you supply it in separate, clearly identified files.

Reads the evidence index only (no imports from Modules 1-5). Querying (``KnowledgeGraph``) uses the standard
library; building uses numpy only for the opt-in candidate matching.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "KnowledgeGraphConfig", "GraphResult", "build_knowledge_graph", "KnowledgeGraph", "verify_graph", "main",
    "KnowledgeGraphError", "ConfigError", "InputError", "GraphFormatError", "OutputExistsError",
]

SCHEMA_VERSION = "1.0"
MODULE_NAME = "knowledge_graph"
SUPPORTED_INDEX_SCHEMA_VERSIONS = ("1.0",)
METADATA_DIRNAME = "metadata"
GRAPH_DIRNAME = "graph"
GRAPH_FILENAME = "knowledge_graph.json"
CORRELATION_FILENAME = "event_correlation.json"
GRAPHML_FILENAME = "knowledge_graph.graphml"
HTML_FILENAME = "knowledge_graph.html"
INDEX_FILENAME = "evidence_index.json"
EXISTING_POLICIES = ("fail", "overwrite")
PROVISIONAL_NOTICE = ("AnonymousPerson nodes are provisional groups of visually similar face observations from one run. "
                      "They are not verified identities. A relationship in this graph shows what evidence supports it; it "
                      "does not prove identity, presence, movement or causality.")
TYPE_ORDER = ("Video", "Frame", "Observation", "AnonymousPerson", "Camera", "Location", "Event")
RELATION_ORDER = ("CONTAINS_FRAME", "HAS_OBSERVATION", "OBSERVED_AS", "PRECEDES", "OBSERVED_BY_CAMERA", "LOCATED_AT",
                  "ASSOCIATED_WITH_EVENT", "POSSIBLY_SAME_PERSON_AS")

#: The documented graph model. ``endpoints`` are the only (source type, target type) pairs allowed.
RELATION_MODEL: Dict[str, Dict[str, Any]] = {
    "CONTAINS_FRAME": {
        "endpoints": [["Video", "Frame"]], "evidence_class": "observed", "directed": True, "created": "always",
        "description": "The evidence index lists this extracted frame as belonging to the video."},
    "HAS_OBSERVATION": {
        "endpoints": [["Frame", "Observation"]], "evidence_class": "observed", "directed": True, "created": "always",
        "description": "A face detection was recorded in this frame."},
    "OBSERVED_AS": {
        "endpoints": [["Observation", "AnonymousPerson"]], "evidence_class": "inferred", "directed": True,
        "created": "always, for clustered observations only",
        "description": "Module 4 assigned the observation to a provisional cluster (DBSCAN on cosine distance). An "
                       "algorithmic grouping of similar faces, not an identity."},
    "PRECEDES": {
        "endpoints": [["Frame", "Frame"]], "evidence_class": "inferred", "directed": True, "created": "always",
        "description": "Adjacent in the video's extracted-frame order (earlier -> next). Says nothing about movement or "
                       "about what happens between frames."},
    "OBSERVED_BY_CAMERA": {
        "endpoints": [["Observation", "Camera"]], "evidence_class": "inferred", "directed": True,
        "created": "only with camera metadata",
        "description": "The observation's video is mapped to this camera in the camera metadata you supplied."},
    "LOCATED_AT": {
        "endpoints": [["Camera", "Location"]], "evidence_class": "observed", "directed": True,
        "created": "only with camera metadata", "description": "Stated by the camera metadata you supplied."},
    "ASSOCIATED_WITH_EVENT": {
        "endpoints": [["Frame", "Event"], ["Observation", "Event"], ["AnonymousPerson", "Event"]],
        "evidence_class": {"time_overlap": "inferred", "annotation_detection_ids": "observed",
                           "annotation_cluster_ids": "observed"},
        "directed": True, "created": "only with event annotations",
        "description": "Frame -> Event: the frame time lies inside the annotated range (does not imply involvement). "
                       "Observation/AnonymousPerson -> Event: the annotation names that detection or cluster explicitly."},
    "POSSIBLY_SAME_PERSON_AS": {
        "endpoints": [["AnonymousPerson", "AnonymousPerson"]], "evidence_class": "uncertain", "directed": False,
        "created": "only when candidate matching is enabled",
        "description": "Candidate only: centroid similarity of two provisional clusters that never share a frame. Not "
                       "evidence of identity; clusters are never merged."},
}
CANDIDATE_RULE_ID = "centroid_cosine_similarity_without_cooccurrence_v1"

logger = logging.getLogger("trace_ai.knowledge_graph")


# --------------------------------------------------------------------------- errors
class KnowledgeGraphError(Exception):
    """Base class for expected, reportable failures."""


class ConfigError(KnowledgeGraphError):
    """Invalid configuration or arguments."""


class InputError(KnowledgeGraphError):
    """The evidence index, or a supplied metadata/annotation file, is missing or malformed."""


class GraphFormatError(KnowledgeGraphError):
    """A knowledge graph file is missing or malformed."""


class OutputExistsError(KnowledgeGraphError):
    """Output already exists and the policy is 'fail'."""


# ------------------------------------------------------------------- configuration
@dataclass
class KnowledgeGraphConfig:
    """Inputs for :func:`build_knowledge_graph`.

    The evidence index is the primary source. ``camera_metadata_path`` and ``event_annotations_path`` are OPTIONAL,
    separate inputs; without them no Camera, Location or Event node exists.
    """
    run_dir: Any
    evidence_index_path: Optional[Any] = None          # default <run_dir>/metadata/evidence_index.json
    camera_metadata_path: Optional[Any] = None
    event_annotations_path: Optional[Any] = None
    output_dir: Optional[Any] = None                   # default = run_dir
    existing_outputs: str = "fail"                     # "fail" | "overwrite"
    write_graphml: bool = True
    write_html: bool = True
    burst_gap_ms: int = 3000                           # max gap inside one "observation burst" (a grouping, not presence)
    enable_candidate_matching: bool = False            # opt-in POSSIBLY_SAME_PERSON_AS (uncertain)
    candidate_min_similarity: float = 0.5              # uncalibrated; cosine similarity of cluster centroids
    candidate_min_members: int = 2

    def validated(self) -> "KnowledgeGraphConfig":
        if self.run_dir is None or str(self.run_dir).strip() == "":
            raise ConfigError("run_dir is required")
        if self.existing_outputs not in EXISTING_POLICIES:
            raise ConfigError(f"existing_outputs must be one of {EXISTING_POLICIES}, got {self.existing_outputs!r}")
        for name in ("write_graphml", "write_html", "enable_candidate_matching"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be a bool, got {getattr(self, name)!r}")
        g = self.burst_gap_ms
        if isinstance(g, bool) or not isinstance(g, int) or g < 0:
            raise ConfigError(f"burst_gap_ms must be an integer >= 0, got {g!r}")
        s = self.candidate_min_similarity
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not -1.0 <= s <= 1.0:
            raise ConfigError(f"candidate_min_similarity must be a number in [-1, 1], got {s!r}")
        m = self.candidate_min_members
        if isinstance(m, bool) or not isinstance(m, int) or m < 1:
            raise ConfigError(f"candidate_min_members must be an integer >= 1, got {m!r}")
        return self


@dataclass
class GraphResult:
    status: str                              # "complete" | "partial" | "failed"
    run_id: Optional[str] = None
    output_root: Optional[Path] = None
    graph_path: Optional[Path] = None
    correlation_path: Optional[Path] = None
    graphml_path: Optional[Path] = None
    html_path: Optional[Path] = None
    node_count: int = 0
    edge_count: int = 0
    error_count: int = 0
    warning_count: int = 0
    duration_seconds: float = 0.0
    error: Optional[str] = None
    error_type: Optional[str] = None
    messages: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("complete", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("output_root", "graph_path", "correlation_path", "graphml_path", "html_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


# ------------------------------------------------------------------ small helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json_atomic(path: Path, data: Any) -> None:
    _write_text_atomic(path, json.dumps(data, indent=2) + "\n")


def _rel(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _det_key(detection_id: str) -> Tuple[int, str]:
    import re
    m = re.search(r"(\d+)$", detection_id or "")
    return (int(m.group(1)), detection_id) if m else (10 ** 18, detection_id or "")


def _edge_id(relation: str, source: str, target: str) -> str:
    return "EDGE_" + hashlib.sha1(f"{relation}|{source}|{target}".encode("utf-8")).hexdigest()[:12]


class _Issues:
    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []

    def add(self, severity: str, code: str, message: str, **refs: Any) -> None:
        item: Dict[str, Any] = {"severity": severity, "code": code, "message": message}
        item.update({k: v for k, v in refs.items() if v is not None})
        self.items.append(item)


# --------------------------------------------------------------------- input loading
def _read_json(path: Path, what: str) -> Tuple[dict, str]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"{what} not found: {path}") from exc
    except (OSError, ValueError) as exc:
        raise InputError(f"{what} unreadable or not valid JSON ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise InputError(f"{what} root must be a JSON object ({path})")
    return data, _sha256_bytes(raw)


def _load_evidence_index(path: Path) -> Tuple[dict, str]:
    data, sha = _read_json(path, "evidence index")
    missing = [k for k in ("schema_version", "run_id", "indexing_status", "frames", "clusters", "evidence_records") if k not in data]
    if missing:
        raise InputError(f"evidence index is missing keys {missing}")
    if data["schema_version"] not in SUPPORTED_INDEX_SCHEMA_VERSIONS:
        raise InputError(f"unsupported evidence index schema_version {data['schema_version']!r} "
                         f"(supported: {SUPPORTED_INDEX_SCHEMA_VERSIONS})")
    if not isinstance(data["run_id"], str) or not data["run_id"]:
        raise InputError("evidence index run_id must be a non-empty string")
    for key in ("frames", "clusters", "evidence_records"):
        if not isinstance(data[key], list):
            raise InputError(f"evidence index '{key}' must be a list")
    for i, f in enumerate(data["frames"]):
        for k in ("frame_id", "source_frame_index", "timestamp_ms"):
            if not isinstance(f, dict) or k not in f:
                raise InputError(f"evidence index frames[{i}] is missing '{k}'")
        if not _is_int(f["source_frame_index"]) or not _is_int(f["timestamp_ms"]):
            raise InputError(f"evidence index frames[{i}] has a non-integer index/timestamp")
    for i, r in enumerate(data["evidence_records"]):
        for k in ("detection_id", "frame_id", "timestamp_ms", "cluster_id", "cluster_membership_status"):
            if not isinstance(r, dict) or k not in r:
                raise InputError(f"evidence index evidence_records[{i}] is missing '{k}'")
    for i, c in enumerate(data["clusters"]):
        for k in ("cluster_id", "member_detection_ids"):
            if not isinstance(c, dict) or k not in c:
                raise InputError(f"evidence index clusters[{i}] is missing '{k}'")
    return data, sha


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and v.strip() != ""


def _load_camera_metadata(path: Path) -> Tuple[dict, str]:
    """Optional camera metadata. Format: {"locations": [...], "cameras": [...], "videos": [...]} (see README)."""
    data, sha = _read_json(path, "camera metadata")
    locs, cams, vids = data.get("locations", []), data.get("cameras", []), data.get("videos", [])
    if not all(isinstance(x, list) for x in (locs, cams, vids)):
        raise InputError("camera metadata: 'locations', 'cameras' and 'videos' must be lists")
    loc_by: Dict[str, dict] = {}
    for i, l in enumerate(locs):
        if not isinstance(l, dict) or not _nonempty_str(l.get("location_id")):
            raise InputError(f"camera metadata locations[{i}] needs a non-empty 'location_id'")
        if l["location_id"] in loc_by:
            raise InputError(f"camera metadata: duplicate location_id {l['location_id']}")
        loc_by[l["location_id"]] = l
    cam_by: Dict[str, dict] = {}
    for i, c in enumerate(cams):
        if not isinstance(c, dict) or not _nonempty_str(c.get("camera_id")):
            raise InputError(f"camera metadata cameras[{i}] needs a non-empty 'camera_id'")
        if c["camera_id"] in cam_by:
            raise InputError(f"camera metadata: duplicate camera_id {c['camera_id']}")
        if c.get("location_id") is not None and c["location_id"] not in loc_by:
            raise InputError(f"camera metadata: camera {c['camera_id']} refers to unknown location_id {c['location_id']!r}")
        cam_by[c["camera_id"]] = c
    for i, v in enumerate(vids):
        if not isinstance(v, dict) or not (_nonempty_str(v.get("source_video_id")) or _nonempty_str(v.get("source_video_path"))):
            raise InputError(f"camera metadata videos[{i}] needs 'source_video_id' or 'source_video_path'")
        if v.get("camera_id") not in cam_by:
            raise InputError(f"camera metadata videos[{i}] refers to unknown camera_id {v.get('camera_id')!r}")
    return {"locations": loc_by, "cameras": cam_by, "videos": vids}, sha


def _load_event_annotations(path: Path) -> Tuple[List[dict], str]:
    """Optional manual event annotations. Labels are the annotator's own words; none are ever generated."""
    data, sha = _read_json(path, "event annotations")
    events = data.get("events")
    if not isinstance(events, list):
        raise InputError("event annotations: 'events' must be a list")
    seen, out = set(), []
    for i, e in enumerate(events):
        where = f"event annotations events[{i}]"
        if not isinstance(e, dict) or not _nonempty_str(e.get("event_id")):
            raise InputError(f"{where} needs a non-empty 'event_id'")
        if e["event_id"] in seen:
            raise InputError(f"event annotations: duplicate event_id {e['event_id']}")
        seen.add(e["event_id"])
        if not _nonempty_str(e.get("label")):
            raise InputError(f"{where} ({e['event_id']}) needs a non-empty 'label' written by the annotator")
        if not _is_int(e.get("start_ms")) or not _is_int(e.get("end_ms")) or e["start_ms"] < 0 or e["end_ms"] < e["start_ms"]:
            raise InputError(f"{where} ({e['event_id']}) needs integer start_ms >= 0 and end_ms >= start_ms")
        for key in ("detection_ids", "cluster_ids"):
            if key in e and (not isinstance(e[key], list) or not all(_nonempty_str(x) for x in e[key])):
                raise InputError(f"{where} ({e['event_id']}): '{key}' must be a list of strings")
        out.append(e)
    return out, sha


# ----------------------------------------------------------------- graph container
class _Graph:
    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: Dict[str, Dict[str, Any]] = {}

    def node(self, ntype: str, nid: str, label: str, attributes: Dict[str, Any], provenance: Dict[str, Any]) -> None:
        self.nodes[nid] = {"id": nid, "type": ntype, "label": label, "attributes": attributes, "provenance": provenance}

    def edge(self, relation: str, source: str, target: str, evidence: List[Dict[str, Any]], provenance: Dict[str, Any],
             evidence_class: str, attributes: Optional[Dict[str, Any]] = None,
             uncertainty: Optional[Dict[str, Any]] = None) -> None:
        eid = _edge_id(relation, source, target)
        self.edges[eid] = {
            "edge_id": eid, "source": source, "target": target, "relation": relation,
            "directed": RELATION_MODEL[relation]["directed"], "evidence_class": evidence_class,
            "evidence": evidence, "provenance": provenance, "attributes": attributes or {}, "uncertainty": uncertainty}


# ---------------------------------------------------------------------- build
def build_knowledge_graph(config: Any) -> GraphResult:
    """Build ``knowledge_graph.json`` and ``event_correlation.json`` (plus GraphML and an HTML timeline).

    ``config`` is a :class:`KnowledgeGraphConfig` or a mapping. Never raises for expected failures: inspect
    ``result.status`` ("complete", "partial", "failed").
    """
    started = time.perf_counter()
    root: Optional[Path] = None
    try:
        if isinstance(config, Mapping):
            try:
                config = KnowledgeGraphConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, KnowledgeGraphConfig):
            raise ConfigError("config must be a KnowledgeGraphConfig or a mapping")
        cfg = config.validated()
        run_dir = Path(cfg.run_dir).resolve()
        if not run_dir.is_dir():
            raise ConfigError(f"run_dir does not exist or is not a directory: {run_dir}")
        root = Path(cfg.output_dir).resolve() if cfg.output_dir else run_dir
        return _build(cfg, run_dir, root, started)
    except KnowledgeGraphError as exc:
        logger.error("knowledge graph build failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:
        logger.exception("unexpected error while building the knowledge graph")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return GraphResult(status="failed", output_root=root, duration_seconds=round(time.perf_counter() - started, 3),
                       error=err, error_type=err_type)


def _build(cfg: KnowledgeGraphConfig, run_dir: Path, root: Path, started: float) -> GraphResult:
    issues = _Issues()
    out = {"graph": root / METADATA_DIRNAME / GRAPH_FILENAME, "correlation": root / METADATA_DIRNAME / CORRELATION_FILENAME,
           "graphml": root / GRAPH_DIRNAME / GRAPHML_FILENAME, "html": root / GRAPH_DIRNAME / HTML_FILENAME}
    existing = [p for p in out.values() if p.exists()]
    if existing and cfg.existing_outputs == "fail":
        raise OutputExistsError(f"knowledge graph output already exists under {root}; use a different output_dir or "
                                "set existing_outputs to 'overwrite'")

    idx_path = Path(cfg.evidence_index_path).resolve() if cfg.evidence_index_path else run_dir / METADATA_DIRNAME / INDEX_FILENAME
    index, idx_sha = _load_evidence_index(idx_path)
    index_root = idx_path.parent.parent if idx_path.parent.name == METADATA_DIRNAME else run_dir
    cam_meta = events = None
    cam_sha = ev_sha = None
    if cfg.camera_metadata_path:
        cam_meta, cam_sha = _load_camera_metadata(Path(cfg.camera_metadata_path).resolve())
    if cfg.event_annotations_path:
        events, ev_sha = _load_event_annotations(Path(cfg.event_annotations_path).resolve())

    def P(rel: Optional[str]) -> Optional[str]:
        """A path stored in the evidence index (relative to its root), re-expressed relative to the graph root."""
        if rel is None:
            return None
        p = Path(rel) if os.path.isabs(rel) else Path(os.path.normpath(str(index_root / rel)))
        return _rel(p, root)

    run_id = index["run_id"]
    if index["indexing_status"] != "complete":
        issues.add("warning", "INDEX_NOT_COMPLETE", f"the evidence index status is '{index['indexing_status']}'; "
                   "records with problems are included and flagged")
    g = _Graph()
    idx_ref = {"source": "evidence_index", "file": _rel(idx_path, root)}

    # ---- video ----------------------------------------------------------------------------
    sv = index.get("source_video") or {}
    video_id = sv.get("source_video_id")
    if not video_id:
        issues.add("warning", "VIDEO_ID_MISSING", "the evidence index has no source_video_id; a run-scoped Video node is used")
    vnode = f"Video:{video_id}" if video_id else f"Video:unknown:{run_id}"
    g.node("Video", vnode, f"Video {video_id or '(unidentified)'}",
           {"source_video_id": video_id, "source_video_path": sv.get("source_video_path"), "video_fps": sv.get("video_fps"),
            "video_width": sv.get("video_width"), "video_height": sv.get("video_height"),
            "video_frame_count": sv.get("video_frame_count"), "reported_duration_ms": sv.get("reported_duration_ms"),
            "timestamp_basis": sv.get("timestamp_basis")}, idx_ref)

    # ---- frames ---------------------------------------------------------------------------
    frames: Dict[str, dict] = {}
    for f in index["frames"]:
        if f["frame_id"] in frames:
            issues.add("error", "DUPLICATE_FRAME", f"frame {f['frame_id']} appears more than once in the evidence index",
                       frame_id=f["frame_id"])
            continue
        frames[f["frame_id"]] = f
    ordered_frames = sorted(frames.values(), key=lambda f: (f["source_frame_index"], f["frame_id"]))
    for f in ordered_frames:
        fn = f"Frame:{run_id}:{f['frame_id']}"
        g.node("Frame", fn, f"{f['frame_id']} @ {f['timestamp_ms']} ms",
               {"frame_id": f["frame_id"], "source_frame_index": f["source_frame_index"], "timestamp_ms": f["timestamp_ms"],
                "original_frame_path": P(f.get("original_frame_path")), "processed_image_path": P(f.get("processed_image_path")),
                "extraction_status": f.get("extraction_status"), "preprocessing_status": f.get("preprocessing_status"),
                "detection_status": f.get("detection_status"), "detection_count": f.get("detection_count")}, idx_ref)
        g.edge("CONTAINS_FRAME", vnode, fn, [{"kind": "evidence_frame", "frame_id": f["frame_id"]}],
               {**idx_ref, "rule": "frame listed in the evidence index",
                "explanation": f"The evidence index lists {f['frame_id']} as an extracted frame of this video."}, "observed")
    for a, b in zip(ordered_frames, ordered_frames[1:]):
        g.edge("PRECEDES", f"Frame:{run_id}:{a['frame_id']}", f"Frame:{run_id}:{b['frame_id']}",
               [{"kind": "evidence_frame", "frame_id": a["frame_id"]}, {"kind": "evidence_frame", "frame_id": b["frame_id"]}],
               {**idx_ref, "rule": "adjacent_in_extracted_frame_order",
                "explanation": f"{a['frame_id']} comes right before {b['frame_id']} in the extracted-frame order of this "
                               "video. This is timeline adjacency only; it says nothing about movement or events."},
               "inferred", {"gap_ms": b["timestamp_ms"] - a["timestamp_ms"],
                            "gap_source_frames": b["source_frame_index"] - a["source_frame_index"]})

    # ---- observations ----------------------------------------------------------------------
    obs_node_of: Dict[int, str] = {}
    seen_ids: Counter = Counter()
    records = index["evidence_records"]
    for n, r in enumerate(records):
        did = r["detection_id"]
        seen_ids[did] += 1
        nid = f"Observation:{run_id}:{did}" + (f"~{seen_ids[did]}" if seen_ids[did] > 1 else "")
        if seen_ids[did] > 1:
            issues.add("error", "DUPLICATE_OBSERVATION_ID", f"detection {did} appears more than once in the evidence index; "
                       f"the repeat is kept as {nid}", detection_id=did)
        obs_node_of[n] = nid
        g.node("Observation", nid, f"{did} @ {r['timestamp_ms']} ms",
               {"detection_id": did, "record_id": r.get("record_id"), "frame_id": r["frame_id"],
                "source_frame_index": r.get("source_frame_index"), "timestamp_ms": r["timestamp_ms"],
                "face_crop_path": P(r.get("face_crop_path")), "bbox_xyxy": r.get("bbox_xyxy"),
                "detection_confidence": r.get("detection_confidence"), "embedding_status": r.get("embedding_status"),
                "cluster_membership_status": r["cluster_membership_status"],
                "evidence_validation_status": r.get("evidence_validation_status"), "issue_codes": r.get("issue_codes", [])},
               {**idx_ref, "record_id": r.get("record_id")})
        if r.get("evidence_validation_status") == "invalid":
            issues.add("warning", "EVIDENCE_RECORD_INVALID",
                       f"{did}: the evidence index marks this record invalid ({', '.join(r.get('issue_codes', []))})",
                       detection_id=did)
        f = frames.get(r["frame_id"])
        if f is None:
            issues.add("error", "OBSERVATION_FRAME_MISSING", f"{did} refers to frame {r['frame_id']}, which is not in the "
                       "evidence index; it has no HAS_OBSERVATION edge", detection_id=did, frame_id=r["frame_id"])
            continue
        if f["timestamp_ms"] != r["timestamp_ms"]:
            issues.add("error", "OBSERVATION_FRAME_MISMATCH", f"{did}: timestamp {r['timestamp_ms']} differs from its frame "
                       f"{r['frame_id']} ({f['timestamp_ms']})", detection_id=did)
        g.edge("HAS_OBSERVATION", f"Frame:{run_id}:{f['frame_id']}", nid,
               [{"kind": "evidence_record", "record_id": r.get("record_id"), "detection_id": did},
                {"kind": "evidence_frame", "frame_id": f["frame_id"]}],
               {**idx_ref, "rule": "detection recorded in this frame",
                "explanation": f"A face detection ({did}) was recorded in {f['frame_id']} at {r['timestamp_ms']} ms."},
               "observed")

    # ---- provisional persons -----------------------------------------------------------------
    declared: Dict[str, dict] = {}
    for c in index["clusters"]:
        if c["cluster_id"] in declared:
            issues.add("error", "DUPLICATE_CLUSTER", f"cluster {c['cluster_id']} is declared more than once",
                       cluster_id=c["cluster_id"])
            continue
        declared[c["cluster_id"]] = c
    members: Dict[str, List[int]] = defaultdict(list)
    for n, r in enumerate(records):
        cid = r["cluster_id"]
        if cid is None:
            continue
        if r["cluster_membership_status"] != "clustered" or cid not in declared:
            issues.add("error", "MEMBERSHIP_MISMATCH", f"{r['detection_id']} carries cluster_id {cid} but its membership "
                       f"status is '{r['cluster_membership_status']}'" + ("" if cid in declared else " and the cluster is not declared")
                       + "; no OBSERVED_AS edge was created", detection_id=r["detection_id"], cluster_id=cid)
            continue
        members[cid].append(n)
    person_node: Dict[str, str] = {}
    for cid, c in declared.items():
        recs = [records[n] for n in members.get(cid, [])]
        listed = list(c["member_detection_ids"])
        got = {r["detection_id"] for r in recs}
        for d in listed:
            if d not in got:
                issues.add("error", "PERSON_MEMBER_MISSING", f"cluster {cid} lists {d}, but no record of that detection "
                           "carries this cluster", cluster_id=cid, detection_id=d)
        for d in sorted(got - set(listed), key=_det_key):
            issues.add("error", "MEMBERSHIP_MISMATCH", f"{d} says cluster {cid}, but the cluster does not list it",
                       cluster_id=cid, detection_id=d)
        ts = [r["timestamp_ms"] for r in recs]
        pn = f"AnonymousPerson:{run_id}:{cid}"
        person_node[cid] = pn
        g.node("AnonymousPerson", pn, f"Provisional cluster {cid}",
               {"cluster_id": cid, "provisional": True, "member_count": len(recs),
                "first_observed_timestamp_ms": min(ts) if ts else None, "last_observed_timestamp_ms": max(ts) if ts else None,
                "distinct_frame_count": len({r["frame_id"] for r in recs}),
                "quality_flags": list(c.get("quality_flags") or []),
                "note": "provisional group of visually similar faces; not a verified identity"}, idx_ref)
        if c.get("same_frame_conflict_count"):
            issues.add("warning", "SAME_FRAME_CONFLICT", f"cluster {cid} has {c['same_frame_conflict_count']} frame(s) with "
                       "more than one member: two faces in one frame cannot be one person, so it may merge different people",
                       cluster_id=cid)
        for n in members.get(cid, []):
            r = records[n]
            g.edge("OBSERVED_AS", obs_node_of[n], pn,
                   [{"kind": "evidence_record", "record_id": r.get("record_id"), "detection_id": r["detection_id"]},
                    {"kind": "evidence_cluster", "cluster_id": cid}],
                   {**idx_ref, "rule": "cluster_membership_from_module_4",
                    "method": "DBSCAN on cosine distance of face embeddings (Module 4)",
                    "explanation": f"Module 4 grouped {r['detection_id']} into provisional cluster {cid} because its face "
                                   "embedding is similar to the others in that group. This is an algorithmic grouping, not a "
                                   "verified identity."},
                   "inferred", {"cluster_similarity": r.get("cluster_similarity"),
                                "evidence_validation_status": r.get("evidence_validation_status")},
                   {"level": "provisional", "reason": "cluster membership is an algorithmic grouping of similar faces"})

    # ---- optional: cameras and locations (only from supplied metadata) -------------------------
    camera_id = None
    if cam_meta is not None:
        used = set()
        for v in cam_meta["videos"]:
            if (v.get("source_video_id") and v["source_video_id"] == video_id) or \
                    (v.get("source_video_path") and v["source_video_path"] == sv.get("source_video_path")):
                camera_id = v["camera_id"]
                used.add(id(v))
        for v in cam_meta["videos"]:
            if id(v) not in used:
                issues.add("warning", "CAMERA_METADATA_UNUSED",
                           f"camera metadata maps {v.get('source_video_id') or v.get('source_video_path')} to "
                           f"{v['camera_id']}, but this run's video is {video_id or sv.get('source_video_path')}")
        cam_ref = {"source": "camera_metadata", "file": _rel(Path(cfg.camera_metadata_path).resolve(), root)}
        if camera_id is None:
            issues.add("warning", "VIDEO_NOT_MAPPED_TO_CAMERA",
                       "camera metadata was supplied but does not map this run's video to a camera; no Camera nodes created")
        else:
            cam = cam_meta["cameras"][camera_id]
            cn = f"Camera:{camera_id}"
            g.node("Camera", cn, cam.get("name") or camera_id, {"camera_id": camera_id, "name": cam.get("name"),
                                                                 "description": cam.get("description")}, cam_ref)
            if cam.get("location_id"):
                loc = cam_meta["locations"][cam["location_id"]]
                ln = f"Location:{cam['location_id']}"
                g.node("Location", ln, loc.get("name") or cam["location_id"],
                       {"location_id": cam["location_id"], "name": loc.get("name"), "description": loc.get("description")}, cam_ref)
                g.edge("LOCATED_AT", cn, ln, [{"kind": "camera_metadata", "camera_id": camera_id, "location_id": cam["location_id"]}],
                       {**cam_ref, "rule": "stated_in_camera_metadata",
                        "explanation": f"The camera metadata you supplied places camera {camera_id} at {cam['location_id']}."},
                       "observed")
            for n, r in enumerate(records):
                g.edge("OBSERVED_BY_CAMERA", obs_node_of[n], cn,
                       [{"kind": "evidence_record", "record_id": r.get("record_id"), "detection_id": r["detection_id"]},
                        {"kind": "camera_metadata", "source_video_id": video_id, "camera_id": camera_id}],
                       {**cam_ref, "rule": "video_mapped_to_camera_in_supplied_metadata",
                        "explanation": f"{r['detection_id']} was recorded in a video that your camera metadata maps to "
                                       f"camera {camera_id}."}, "inferred")

    # ---- optional: manually supplied events ---------------------------------------------------
    event_summaries: List[Dict[str, Any]] = []
    if events is not None:
        ev_ref = {"source": "event_annotations", "file": _rel(Path(cfg.event_annotations_path).resolve(), root)}
        det_to_nodes: Dict[str, List[int]] = defaultdict(list)
        for n, r in enumerate(records):
            det_to_nodes[r["detection_id"]].append(n)
        for e in events:
            en = f"Event:{e['event_id']}"
            g.node("Event", en, e["label"], {"event_id": e["event_id"], "label": e["label"], "description": e.get("description"),
                                              "start_ms": e["start_ms"], "end_ms": e["end_ms"],
                                              "annotated_by": e.get("annotated_by"), "notes": e.get("notes"),
                                              "source_video_id": e.get("source_video_id")}, ev_ref)
            ann = {"kind": "event_annotation", "event_id": e["event_id"], "range_ms": [e["start_ms"], e["end_ms"]]}
            frame_ids: List[str] = []
            if e.get("source_video_id") and e["source_video_id"] != video_id:
                issues.add("warning", "EVENT_VIDEO_MISMATCH", f"event {e['event_id']} is for video {e['source_video_id']}, "
                           f"not this run's {video_id}; no time-overlap links created", event_id=e["event_id"])
            else:
                for f in ordered_frames:
                    if e["start_ms"] <= f["timestamp_ms"] <= e["end_ms"]:
                        frame_ids.append(f["frame_id"])
                        g.edge("ASSOCIATED_WITH_EVENT", f"Frame:{run_id}:{f['frame_id']}", en,
                               [ann, {"kind": "evidence_frame", "frame_id": f["frame_id"]}],
                               {**ev_ref, "rule": "frame_time_inside_annotated_range",
                                "explanation": f"Frame {f['frame_id']} ({f['timestamp_ms']} ms) lies inside the range "
                                               f"{e['start_ms']}-{e['end_ms']} ms that you annotated as '{e['label']}'. "
                                               "Being inside the time range does not mean anyone in the frame is involved."},
                               "inferred", {"basis": "time_overlap"})
                if not frame_ids:
                    issues.add("warning", "EVENT_NO_FRAMES", f"event {e['event_id']} ({e['start_ms']}-{e['end_ms']} ms) "
                               "contains no extracted frame", event_id=e["event_id"])
            linked_det, linked_clu = [], []
            for did in e.get("detection_ids", []):
                ns = det_to_nodes.get(did)
                if not ns:
                    issues.add("warning", "EVENT_REFERENCE_UNKNOWN", f"event {e['event_id']} names detection {did}, which is not "
                               "in the evidence index; no link created", event_id=e["event_id"], detection_id=did)
                    continue
                n = ns[0]
                linked_det.append(did)
                g.edge("ASSOCIATED_WITH_EVENT", obs_node_of[n], en,
                       [ann, {"kind": "evidence_record", "record_id": records[n].get("record_id"), "detection_id": did}],
                       {**ev_ref, "rule": "named_explicitly_in_annotation",
                        "explanation": f"Your annotation for '{e['label']}' names detection {did} explicitly."},
                       "observed", {"basis": "annotation_detection_ids"})
            for cid in e.get("cluster_ids", []):
                if cid not in person_node:
                    issues.add("warning", "EVENT_REFERENCE_UNKNOWN", f"event {e['event_id']} names cluster {cid}, which is not "
                               "in the evidence index; no link created", event_id=e["event_id"], cluster_id=cid)
                    continue
                linked_clu.append(cid)
                g.edge("ASSOCIATED_WITH_EVENT", person_node[cid], en, [ann, {"kind": "evidence_cluster", "cluster_id": cid}],
                       {**ev_ref, "rule": "named_explicitly_in_annotation",
                        "explanation": f"Your annotation for '{e['label']}' names provisional cluster {cid} explicitly. The "
                                       "cluster itself remains a provisional grouping, not an identity."},
                       "observed", {"basis": "annotation_cluster_ids"},
                       {"level": "provisional", "reason": "the cluster is an algorithmic grouping of similar faces"})
            event_summaries.append({"event": e, "frame_ids": frame_ids, "linked_detection_ids": linked_det,
                                    "linked_cluster_ids": linked_clu})

    # ---- optional: candidate same-person matching (uncertain, opt-in) ---------------------------
    candidates: List[Dict[str, Any]] = []
    if cfg.enable_candidate_matching:
        candidates = _candidate_pairs(cfg, index_root, records, members, issues)
        for c in candidates:
            a, b = c["cluster_ids"]
            g.edge("POSSIBLY_SAME_PERSON_AS", person_node[a], person_node[b],
                   [{"kind": "evidence_cluster", "cluster_id": a}, {"kind": "evidence_cluster", "cluster_id": b},
                    {"kind": "embedding_similarity", "rule": CANDIDATE_RULE_ID, "supporting_detection_ids": c["supporting_detection_ids"]}],
                   {"source": "embedding_matching", "rule": CANDIDATE_RULE_ID,
                    "explanation": f"The mean face embeddings of provisional clusters {a} and {b} have cosine similarity "
                                   f"{c['centroid_cosine_similarity']:.3f} (threshold {cfg.candidate_min_similarity}) and the two "
                                   "clusters never appear in the same frame. This is only a candidate; DBSCAN kept them "
                                   "separate and they are NOT merged."},
                   "uncertain", {"centroid_cosine_similarity": c["centroid_cosine_similarity"],
                                 "best_member_pair_similarity": c["best_pair_similarity"], "threshold": cfg.candidate_min_similarity,
                                 "min_members": cfg.candidate_min_members},
                   {"level": "uncertain", "reason": "similarity of two provisional clusters is weak evidence and may reflect "
                                                    "similar-looking people or one person split by clustering"})

    # ---- correlation report -----------------------------------------------------------------
    groups = _correlation_groups(cfg, records, members, declared, person_node, frames, event_summaries, candidates)
    not_supported = _not_supported(cam_meta, events, cfg)
    if not records:
        issues.add("warning", "NO_OBSERVATIONS", "the evidence index contains no face observations")

    # ---- assemble & validate -----------------------------------------------------------------
    nodes = sorted(g.nodes.values(), key=lambda x: (TYPE_ORDER.index(x["type"]), x["id"]))
    edges = sorted(g.edges.values(), key=lambda x: (RELATION_ORDER.index(x["relation"]), x["source"], x["target"]))
    obs_with_frame = {e["target"] for e in edges if e["relation"] == "HAS_OBSERVATION"}
    missing_frame_dets = {i.get("detection_id") for i in issues.items if i["code"] == "OBSERVATION_FRAME_MISSING"}
    for n in nodes:
        if n["type"] == "Observation" and n["id"] not in obs_with_frame and n["attributes"]["detection_id"] not in missing_frame_dets:
            issues.add("error", "OBSERVATION_WITHOUT_FRAME", f"{n['id']} has no source frame edge")
    errors = sum(1 for i in issues.items if i["severity"] == "error")
    warnings = sum(1 for i in issues.items if i["severity"] == "warning")
    status = "partial" if errors else "complete"
    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sources = {"evidence_index": {"path": _rel(idx_path, root), "sha256": idx_sha, "indexing_status": index["indexing_status"],
                                  "built_utc": index.get("built_utc"), "run_id": run_id},
               "camera_metadata": ({"path": _rel(Path(cfg.camera_metadata_path).resolve(), root), "sha256": cam_sha}
                                   if cam_meta is not None else None),
               "event_annotations": ({"path": _rel(Path(cfg.event_annotations_path).resolve(), root), "sha256": ev_sha}
                                     if events is not None else None)}
    counts = {"nodes": len(nodes), "edges": len(edges),
              "nodes_by_type": {t: sum(1 for n in nodes if n["type"] == t) for t in TYPE_ORDER if any(n["type"] == t for n in nodes)},
              "edges_by_relation": {r: sum(1 for e in edges if e["relation"] == r) for r in RELATION_ORDER if any(e["relation"] == r for e in edges)},
              "edges_by_evidence_class": dict(sorted(Counter(e["evidence_class"] for e in edges).items()))}
    graph_doc = {
        "schema_version": SCHEMA_VERSION, "module": MODULE_NAME, "run_id": run_id, "built_utc": built, "graph_status": status,
        "path_base": "paths in node attributes are relative to the graph root (the directory that contains metadata/)",
        "source": sources,
        "graph_model": {"node_types": list(TYPE_ORDER), "relations": RELATION_MODEL,
                        "evidence_classes": {"observed": "stated verbatim by an input file",
                                             "inferred": "produced by a deterministic rule from those inputs",
                                             "uncertain": "a candidate that is not established"}},
        "counts": counts, "validation": {"error_count": errors, "warning_count": warnings, "issues": issues.items},
        "not_supported": not_supported, "provisional_notice": PROVISIONAL_NOTICE, "nodes": nodes, "edges": edges}
    corr_doc = {
        "schema_version": SCHEMA_VERSION, "module": MODULE_NAME, "run_id": run_id, "built_utc": built,
        "parameters": {"burst_gap_ms": cfg.burst_gap_ms, "candidate_matching_enabled": cfg.enable_candidate_matching,
                       "candidate_min_similarity": cfg.candidate_min_similarity, "candidate_min_members": cfg.candidate_min_members},
        "rules": _rules_doc(), "candidate_groups": groups, "not_supported": not_supported,
        "provisional_notice": PROVISIONAL_NOTICE}

    written: List[Path] = []
    try:
        for p in existing:
            p.unlink()
        _write_json_atomic(out["graph"], graph_doc)
        written.append(out["graph"])
        _write_json_atomic(out["correlation"], corr_doc)
        written.append(out["correlation"])
        graphml_path = html_path = None
        if cfg.write_graphml:
            _write_text_atomic(out["graphml"], _to_graphml(graph_doc))
            written.append(out["graphml"])
            graphml_path = out["graphml"]
        if cfg.write_html:
            _write_text_atomic(out["html"], _to_html(graph_doc, corr_doc, cfg.burst_gap_ms))
            written.append(out["html"])
            html_path = out["html"]
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    duration = round(time.perf_counter() - started, 3)
    logger.info("nodes=%d edges=%d groups=%d errors=%d warnings=%d status=%s duration=%.3fs run=%s",
                len(nodes), len(edges), len(groups), errors, warnings, status, duration, run_id)
    msgs = [f"{i['severity']}: {i['code']}: {i['message']}" for i in sorted(issues.items, key=lambda i: i["severity"] != "error")[:8]]
    return GraphResult(status=status, run_id=run_id, output_root=root, graph_path=out["graph"], correlation_path=out["correlation"],
                       graphml_path=graphml_path, html_path=html_path, node_count=len(nodes), edge_count=len(edges),
                       error_count=errors, warning_count=warnings, duration_seconds=duration, messages=msgs)


def _rules_doc() -> Dict[str, str]:
    return {
        "provisional_person": "observations grouped by the provisional cluster id assigned by Module 4, ordered by timestamp; "
                              "bursts split the ordered sightings wherever the gap exceeds burst_gap_ms (a grouping of "
                              "sightings, not proof of continuous presence)",
        "co_observation": "members of two provisional clusters appear in the same frame (an observed co-appearance; it does not "
                          "establish any relationship between the people)",
        "event_explicit_link": "an event annotation names these detections/clusters explicitly",
        "event_temporal_overlap": "observation timestamps inside an annotated time range (does not imply involvement)",
        "possible_same_person": CANDIDATE_RULE_ID + ": centroid cosine similarity >= threshold between two clusters with at least "
                                "candidate_min_members members each that never share a frame (uncertain; never merges clusters)"}


def _not_supported(cam_meta: Any, events: Any, cfg: KnowledgeGraphConfig) -> List[str]:
    out = ["Movement, paths or trajectories: not inferred. Timestamps alone, without camera and location topology, cannot support them.",
           "Cross-video or cross-camera relationships: not created. One evidence index describes one run and one video.",
           "Identity: AnonymousPerson nodes are provisional clusters; no relationship asserts that a cluster is a particular person.",
           "Wall-clock time: timestamps are nominal offsets from the start of the video, not capture times."]
    if cam_meta is None:
        out.append("Cameras and locations: no camera metadata was supplied, so no Camera or Location nodes and no "
                   "OBSERVED_BY_CAMERA / LOCATED_AT edges exist.")
    if events is None:
        out.append("Events: no event annotations were supplied, so no Event nodes exist. A face observation is not an event.")
    if not cfg.enable_candidate_matching:
        out.append("POSSIBLY_SAME_PERSON_AS: candidate matching is disabled. Clusters are never merged.")
    return out


def _correlation_groups(cfg: KnowledgeGraphConfig, records: List[dict], members: Dict[str, List[int]],
                        declared: Dict[str, dict], person_node: Dict[str, str], frames: Dict[str, dict],
                        event_summaries: List[dict], candidates: List[dict]) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []

    def obs_view(n: int) -> Dict[str, Any]:
        r = records[n]
        return {"detection_id": r["detection_id"], "frame_id": r["frame_id"], "timestamp_ms": r["timestamp_ms"],
                "source_frame_index": r.get("source_frame_index"), "detection_confidence": r.get("detection_confidence")}

    for cid in declared:
        ns = sorted(members.get(cid, []), key=lambda n: (records[n]["timestamp_ms"], _det_key(records[n]["detection_id"])))
        obs = [obs_view(n) for n in ns]
        bursts: List[Dict[str, Any]] = []
        for o in obs:
            if bursts and o["timestamp_ms"] - bursts[-1]["end_ms"] <= cfg.burst_gap_ms:
                b = bursts[-1]
                b["end_ms"] = o["timestamp_ms"]
                b["observation_count"] += 1
                b["detection_ids"].append(o["detection_id"])
            else:
                bursts.append({"start_ms": o["timestamp_ms"], "end_ms": o["timestamp_ms"], "observation_count": 1,
                               "detection_ids": [o["detection_id"]]})
        ts = [o["timestamp_ms"] for o in obs]
        groups.append({
            "group_id": f"GRP:person:{cid}", "group_type": "provisional_person", "evidence_class": "inferred",
            "cluster_id": cid, "node_id": person_node[cid], "rule": "provisional_person",
            "supporting_observation_ids": [o["detection_id"] for o in obs], "observation_count": len(obs),
            "distinct_frame_count": len({o["frame_id"] for o in obs}),
            "first_observed_timestamp_ms": min(ts) if ts else None, "last_observed_timestamp_ms": max(ts) if ts else None,
            "timestamps_ms": ts, "observations": obs, "observation_bursts": bursts,
            "note": "first/last are the earliest and latest observation times; bursts group sightings by gap and do not prove "
                    "continuous presence"})
    by_frame: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for cid, ns in members.items():
        for n in ns:
            by_frame[records[n]["frame_id"]][cid].append(records[n]["detection_id"])
    pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for fid in sorted(by_frame):
        cids = sorted(by_frame[fid])
        for i, a in enumerate(cids):
            for b in cids[i + 1:]:
                p = pairs.setdefault((a, b), {"frame_ids": [], "obs": []})
                p["frame_ids"].append(fid)
                p["obs"] += by_frame[fid][a] + by_frame[fid][b]
    for (a, b), p in sorted(pairs.items()):
        ts = sorted(frames[f]["timestamp_ms"] for f in p["frame_ids"] if f in frames)
        groups.append({"group_id": f"GRP:co:{a}+{b}", "group_type": "co_observation", "evidence_class": "inferred",
                       "cluster_ids": [a, b], "rule": "co_observation", "frame_ids": p["frame_ids"],
                       "supporting_observation_ids": sorted(p["obs"], key=_det_key), "timestamps_ms": ts,
                       "note": "appearing in the same frame does not establish any relationship between the people"})
    for s in event_summaries:
        e = s["event"]
        in_range = [n for n, r in enumerate(records) if e["start_ms"] <= r["timestamp_ms"] <= e["end_ms"]
                    and r["frame_id"] in s["frame_ids"]]
        clusters = sorted({records[n]["cluster_id"] for n in in_range if records[n]["cluster_id"] in declared})
        groups.append({
            "group_id": f"GRP:event:{e['event_id']}", "group_type": "event_association", "evidence_class": "observed"
            if (s["linked_detection_ids"] or s["linked_cluster_ids"]) else "inferred",
            "event_id": e["event_id"], "label": e["label"], "range_ms": [e["start_ms"], e["end_ms"]], "rule": "event_explicit_link",
            "explicit_links": {"detection_ids": s["linked_detection_ids"], "cluster_ids": s["linked_cluster_ids"],
                               "evidence_class": "observed"},
            "temporal_overlap": {"rule": "event_temporal_overlap", "evidence_class": "inferred", "frame_ids": s["frame_ids"],
                                 "observation_ids": [records[n]["detection_id"] for n in in_range], "cluster_ids": clusters,
                                 "note": "present in the annotated time range; does not imply involvement in the event"},
            "supporting_observation_ids": sorted(set(s["linked_detection_ids"]) | {records[n]["detection_id"] for n in in_range},
                                                 key=_det_key),
            "timestamps_ms": sorted({records[n]["timestamp_ms"] for n in in_range})})
    for c in candidates:
        a, b = c["cluster_ids"]
        groups.append({"group_id": f"GRP:same:{a}~{b}", "group_type": "possible_same_person", "evidence_class": "uncertain",
                       "cluster_ids": [a, b], "rule": "possible_same_person", "rule_id": CANDIDATE_RULE_ID,
                       "centroid_cosine_similarity": c["centroid_cosine_similarity"], "threshold": cfg.candidate_min_similarity,
                       "supporting_observation_ids": c["supporting_detection_ids"],
                       "timestamps_ms": sorted({records[n]["timestamp_ms"] for cid in (a, b) for n in members.get(cid, [])}),
                       "uncertain": True, "note": "candidate only; the clusters are not merged and this is not evidence of identity"})
    order = {"provisional_person": 0, "co_observation": 1, "event_association": 2, "possible_same_person": 3}
    groups.sort(key=lambda x: (order[x["group_type"]], x["group_id"]))
    return groups


def _candidate_pairs(cfg: KnowledgeGraphConfig, index_root: Path, records: List[dict],
                     members: Dict[str, List[int]], issues: _Issues) -> List[Dict[str, Any]]:
    """Opt-in: pairs of clusters whose mean embeddings are similar yet never share a frame. Read-only on embeddings."""
    try:
        import numpy as np
    except ImportError:
        issues.add("warning", "CANDIDATE_MATCHING_SKIPPED", "numpy is not available; candidate matching skipped")
        return []
    cache: Dict[str, Any] = {}
    vecs: Dict[str, Tuple[List[str], Any]] = {}
    for cid, ns in sorted(members.items()):
        rows, ids = [], []
        for n in ns:
            r = records[n]
            ref, i = r.get("embedding_path"), r.get("embedding_index")
            if not ref or not _is_int(i):
                continue
            if ref not in cache:
                p = Path(ref) if os.path.isabs(ref) else Path(os.path.normpath(str(index_root / ref)))
                try:
                    cache[ref] = np.load(p, mmap_mode="r", allow_pickle=False)
                except Exception as exc:
                    cache[ref] = None
                    issues.add("warning", "CANDIDATE_MATCHING_SKIPPED", f"embedding array {ref} could not be read ({exc})")
            arr = cache[ref]
            if arr is None or arr.ndim != 2 or not 0 <= i < arr.shape[0]:
                continue
            rows.append(np.asarray(arr[i], dtype=np.float64))
            ids.append(r["detection_id"])
        if len(ids) >= cfg.candidate_min_members:
            m = np.stack(rows)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs[cid] = (ids, m / norms)
    frames_of = {cid: {records[n]["frame_id"] for n in ns} for cid, ns in members.items()}
    out: List[Dict[str, Any]] = []
    cids = sorted(vecs)
    for i, a in enumerate(cids):
        for b in cids[i + 1:]:
            if frames_of[a] & frames_of[b]:
                continue                                        # vetoed: they appear together, so they are different people
            ca, cb = vecs[a][1].mean(axis=0), vecs[b][1].mean(axis=0)
            na, nb = np.linalg.norm(ca), np.linalg.norm(cb)
            if na == 0 or nb == 0:
                continue
            sim = float(np.clip(ca @ cb / (na * nb), -1.0, 1.0))
            if sim < cfg.candidate_min_similarity:
                continue
            cross = vecs[a][1] @ vecs[b][1].T
            ia, ib = np.unravel_index(int(np.argmax(cross)), cross.shape)
            out.append({"cluster_ids": [a, b], "centroid_cosine_similarity": round(sim, 6),
                        "best_pair_similarity": round(float(cross[ia, ib]), 6),
                        "supporting_detection_ids": sorted([vecs[a][0][int(ia)], vecs[b][0][int(ib)]], key=_det_key)})
    out.sort(key=lambda c: (-c["centroid_cosine_similarity"], c["cluster_ids"]))
    return out


# --------------------------------------------------------------------------- exports
def _to_graphml(doc: Mapping[str, Any]) -> str:
    ns = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}graphml")
    for kid, target, name in (("n_type", "node", "type"), ("n_label", "node", "label"), ("n_attrs", "node", "attributes_json"),
                              ("e_relation", "edge", "relation"), ("e_class", "edge", "evidence_class"),
                              ("e_id", "edge", "edge_id"), ("e_rule", "edge", "rule"), ("e_directed", "edge", "directed_semantics"),
                              ("e_attrs", "edge", "attributes_json")):
        ET.SubElement(root, f"{{{ns}}}key", {"id": kid, "for": target, "attr.name": name, "attr.type": "string"})
    graph = ET.SubElement(root, f"{{{ns}}}graph", {"id": doc["run_id"], "edgedefault": "directed"})
    for n in doc["nodes"]:
        el = ET.SubElement(graph, f"{{{ns}}}node", {"id": n["id"]})
        for k, v in (("n_type", n["type"]), ("n_label", n["label"]), ("n_attrs", json.dumps(n["attributes"], sort_keys=True))):
            ET.SubElement(el, f"{{{ns}}}data", {"key": k}).text = str(v)
    for e in doc["edges"]:
        # every edge is written as directed (readers such as NetworkX reject a directed/undirected mix); the real
        # meaning of an undirected relation (POSSIBLY_SAME_PERSON_AS) is carried in the e_directed data attribute
        el = ET.SubElement(graph, f"{{{ns}}}edge", {"id": e["edge_id"], "source": e["source"], "target": e["target"]})
        for k, v in (("e_relation", e["relation"]), ("e_class", e["evidence_class"]), ("e_id", e["edge_id"]),
                     ("e_rule", e["provenance"].get("rule", "")), ("e_directed", "true" if e["directed"] else "false"),
                     ("e_attrs", json.dumps(e["attributes"], sort_keys=True))):
            ET.SubElement(el, f"{{{ns}}}data", {"key": k}).text = str(v)
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>TRACE-AI knowledge graph: __RUN__</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#1d2330;color:#fff;padding:10px 16px}
header h1{font-size:17px;margin:0 0 4px}header .sub{font-size:12px;opacity:.85}
.notice{background:#fff4d6;border-bottom:1px solid #e2c675;padding:6px 16px;font-size:12px}
#wrap{display:flex;gap:12px;padding:12px;align-items:flex-start}
#main{flex:1;min-width:0;background:#fff;border:1px solid #d7dbe3;border-radius:6px;padding:8px;overflow-x:auto}
#side{width:330px;background:#fff;border:1px solid #d7dbe3;border-radius:6px;padding:10px;font-size:13px}
#side h2{font-size:14px;margin:0 0 6px}#side dl{margin:0}#side dt{font-weight:600;margin-top:6px}#side dd{margin:0;word-break:break-all}
#legend{font-size:12px;margin:2px 0 8px}#legend span{display:inline-block;margin-right:12px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:middle}
#thumb{max-width:100%;margin-top:8px;border:1px solid #ccc;display:none}
svg text{font-size:11px;fill:#1d2330}
</style></head><body>
<header><h1>TRACE-AI knowledge graph: run __RUN__</h1><div class="sub" id="summary"></div></header>
<div class="notice" id="notice"></div>
<div id="wrap"><div id="main"><div id="legend"></div><svg id="tl"></svg></div>
<div id="side"><h2>Details</h2><div id="details">Click an observation (dot) to see its evidence.</div><img id="thumb" alt="face crop"></div></div>
<script id="graph-data" type="application/json">__DATA__</script>
<script>
(function(){
"use strict";
var D=JSON.parse(document.getElementById("graph-data").textContent);
var G=D.graph,V=D.view,SVGNS="http://www.w3.org/2000/svg";
var nodes={},out={},inn={};
G.nodes.forEach(function(n){nodes[n.id]=n;});
G.edges.forEach(function(e){(out[e.source]=out[e.source]||[]).push(e);(inn[e.target]=inn[e.target]||[]).push(e);});
function el(parent,tag,attrs,text){var e=document.createElementNS(SVGNS,tag);for(var k in attrs){e.setAttribute(k,attrs[k]);}
 if(text!==undefined){e.textContent=text;}parent.appendChild(e);return e;}
document.getElementById("summary").textContent=G.counts.nodes+" nodes, "+G.counts.edges+" edges | status: "+G.graph_status+
 " | errors "+G.validation.error_count+", warnings "+G.validation.warning_count;
document.getElementById("notice").textContent=G.provisional_notice;
var palette=["#2a6fdb","#d9534f","#2e9e5b","#9b59b6","#e08a1e","#17a2b8","#8c564b","#c2185b","#5f6b7a","#7cb342"];
var persons=G.nodes.filter(function(n){return n.type==="AnonymousPerson";});
persons.sort(function(a,b){return (a.attributes.first_observed_timestamp_ms||0)-(b.attributes.first_observed_timestamp_ms||0)||(a.id<b.id?-1:1);});
var obs=G.nodes.filter(function(n){return n.type==="Observation";});
var events=G.nodes.filter(function(n){return n.type==="Event";});
var rowOf={},rows=[];
persons.forEach(function(p,i){rowOf[p.id]=rows.length;rows.push({label:p.attributes.cluster_id+" ("+p.attributes.member_count+")",color:palette[i%palette.length],id:p.id});});
var rUn=rows.length;rows.push({label:"Unassigned (noise)",color:"#7a8494",id:null});
var rNe=rows.length;rows.push({label:"Not embedded",color:"#b0b6c0",id:null});
function personOf(o){var es=out[o.id]||[];for(var i=0;i<es.length;i++){if(es[i].relation==="OBSERVED_AS"){return es[i].target;}}return null;}
var ts=[];G.nodes.forEach(function(n){if(n.type==="Frame"||n.type==="Observation"){ts.push(n.attributes.timestamp_ms);}});
events.forEach(function(e){ts.push(e.attributes.start_ms,e.attributes.end_ms);});
var t0=ts.length?Math.min.apply(null,ts):0,t1=ts.length?Math.max.apply(null,ts):1;if(t1<=t0){t1=t0+1000;}
var L=150,R=20,T=44,RH=34,W=1100,H=T+rows.length*RH+40;
var svg=document.getElementById("tl");svg.setAttribute("width",W);svg.setAttribute("height",H);
function X(t){return L+(t-t0)/(t1-t0)*(W-L-R);}
events.forEach(function(e,i){var x=X(e.attributes.start_ms),w=Math.max(3,X(e.attributes.end_ms)-x);
 var r=el(svg,"rect",{x:x,y:T-14,width:w,height:rows.length*RH+14,fill:"#ffe9a8","fill-opacity":"0.55",stroke:"#d3a72a"});
 el(r,"title",{},"Event (annotator's label): "+e.label+" ["+e.attributes.start_ms+"-"+e.attributes.end_ms+" ms]");
 el(svg,"text",{x:x+2,y:T-18+(i%2)*0},e.label);});
var step=Math.max(1,Math.ceil((t1-t0)/8/1000));
for(var tick=Math.ceil(t0/1000/step)*step*1000;tick<=t1;tick+=step*1000){el(svg,"line",{x1:X(tick),x2:X(tick),y1:T-4,y2:T+rows.length*RH,stroke:"#e3e6ec"});
 el(svg,"text",{x:X(tick)-12,y:T+rows.length*RH+16},(tick/1000)+" s");}
rows.forEach(function(r,i){var y=T+i*RH;el(svg,"line",{x1:L,x2:W-R,y1:y+RH/2,y2:y+RH/2,stroke:"#eef0f4"});
 el(svg,"text",{x:6,y:y+RH/2+4},r.label);});
Object.keys(V.bursts).forEach(function(cid){var pid="AnonymousPerson:"+G.run_id+":"+cid,ri=rowOf[pid];if(ri===undefined){return;}
 V.bursts[cid].forEach(function(b){var y=T+ri*RH+RH/2;var line=el(svg,"line",{x1:X(b.start_ms),x2:X(b.end_ms),y1:y,y2:y,stroke:rows[ri].color,"stroke-width":"7","stroke-opacity":"0.25","stroke-linecap":"round"});
 el(line,"title",{},"observation burst "+b.start_ms+"-"+b.end_ms+" ms (sightings no more than "+V.burst_gap_ms+" ms apart; not continuous presence)");});});
var selected=null;
obs.forEach(function(o){var p=personOf(o),a=o.attributes,ri=p!==null&&rowOf[p]!==undefined?rowOf[p]:(a.embedding_status==="success"?rUn:rNe);
 var c=el(svg,"circle",{cx:X(a.timestamp_ms),cy:T+ri*RH+RH/2,r:5,fill:ri===rNe?"#fff":rows[ri].color,stroke:a.evidence_validation_status==="invalid"?"#c00":rows[ri].color,"stroke-width":"2",style:"cursor:pointer"});
 el(c,"title",{},a.detection_id+" | "+a.timestamp_ms+" ms | "+a.frame_id);
 c.addEventListener("click",function(){if(selected){selected.setAttribute("r","5");}selected=c;c.setAttribute("r","8");show(o,p);});});
var lg=document.getElementById("legend");
function legend(color,text,hollow){var s=document.createElement("span");var d=document.createElement("i");d.className="dot";d.style.background=hollow?"#fff":color;d.style.border="2px solid "+color;
 s.appendChild(d);s.appendChild(document.createTextNode(text));lg.appendChild(s);}
legend("#2a6fdb","dot = one face observation (row = provisional cluster)");legend("#7a8494","unassigned");legend("#b0b6c0","not embedded",true);legend("#c00","red ring = evidence problem");
legend("#d3a72a","shaded band = event range you annotated");
function show(o,p){var d=document.getElementById("details");d.textContent="";var a=o.attributes,dl=document.createElement("dl");
 function row(k,v){var dt=document.createElement("dt");dt.textContent=k;var dd=document.createElement("dd");dd.textContent=v===null||v===undefined?"(none)":String(v);dl.appendChild(dt);dl.appendChild(dd);}
 row("Observation",a.detection_id);row("Frame",a.frame_id+" (source frame "+a.source_frame_index+")");row("Timestamp",a.timestamp_ms+" ms (nominal video time)");
 row("Provisional cluster",p?nodes[p].attributes.cluster_id+" (not a verified identity)":"none: "+a.cluster_membership_status);
 row("Detection confidence",a.detection_confidence);row("Bounding box",JSON.stringify(a.bbox_xyxy));row("Face crop",a.face_crop_path);
 var fe=(inn[o.id]||[]).filter(function(e){return e.relation==="HAS_OBSERVATION";})[0];
 if(fe){var fr=nodes[fe.source];row("Original frame",fr.attributes.original_frame_path);}
 var rel=(out[o.id]||[]).map(function(e){return e.relation+" ["+e.evidence_class+"] -> "+nodes[e.target].label;}).join("; ");row("Relationships",rel||"(none)");
 row("Evidence status",a.evidence_validation_status+(a.issue_codes&&a.issue_codes.length?" ("+a.issue_codes.join(", ")+")":""));
 d.appendChild(dl);var img=document.getElementById("thumb");
 if(a.face_crop_path){img.onerror=function(){img.style.display="none";};img.onload=function(){img.style.display="block";};img.src=V.img_prefix+a.face_crop_path;}else{img.style.display="none";}}
})();
</script></body></html>
"""


def _to_html(graph_doc: Mapping[str, Any], corr_doc: Mapping[str, Any], burst_gap_ms: int) -> str:
    bursts = {g["cluster_id"]: [{"start_ms": b["start_ms"], "end_ms": b["end_ms"]} for b in g["observation_bursts"]]
              for g in corr_doc["candidate_groups"] if g["group_type"] == "provisional_person"}
    payload = {"graph": {k: graph_doc[k] for k in ("run_id", "graph_status", "counts", "validation", "provisional_notice", "nodes", "edges")},
               "view": {"img_prefix": "../", "burst_gap_ms": burst_gap_ms, "bursts": bursts}}
    data = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    title = graph_doc["run_id"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _HTML.replace("__RUN__", title).replace("__DATA__", data)


# ------------------------------------------------------------------ query interface
class KnowledgeGraph:
    """Read-only query interface over ``knowledge_graph.json`` (standard library only).

    Every answer carries evidence references and the evidence class (observed / inferred / uncertain) so a later module
    can explain why a relationship exists. AnonymousPerson nodes are provisional clusters, never identities.
    """

    def __init__(self, data: Dict[str, Any], path: Path):
        self.data, self.path = data, Path(path)
        self.root = self.path.parent.parent
        self.run_id = data["run_id"]
        self._nodes = {n["id"]: n for n in data["nodes"]}
        self._edges = {e["edge_id"]: e for e in data["edges"]}
        self._out: Dict[str, List[dict]] = defaultdict(list)
        self._in: Dict[str, List[dict]] = defaultdict(list)
        for e in data["edges"]:
            self._out[e["source"]].append(e)
            self._in[e["target"]].append(e)
        obs = sorted((n["attributes"]["timestamp_ms"], _det_key(n["attributes"]["detection_id"]), n["id"])
                     for n in data["nodes"] if n["type"] == "Observation")
        self._timeline, self._times = obs, [o[0] for o in obs]

    @classmethod
    def load(cls, path_or_run_dir: Any) -> "KnowledgeGraph":
        p = Path(path_or_run_dir)
        if p.is_dir():
            p = p / METADATA_DIRNAME / GRAPH_FILENAME
        if not p.is_file():
            raise GraphFormatError(f"knowledge graph not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GraphFormatError(f"knowledge graph unreadable: {exc}") from exc
        if not isinstance(data, dict) or any(k not in data for k in ("schema_version", "run_id", "nodes", "edges", "counts", "validation")):
            raise GraphFormatError("knowledge graph is missing required keys")
        if data["schema_version"] != SCHEMA_VERSION:
            raise GraphFormatError(f"unsupported knowledge graph schema_version {data['schema_version']!r}")
        return cls(data, p)

    # -- helpers ------------------------------------------------------------------------------
    def resolve(self, relative_path: Optional[str]) -> Optional[Path]:
        if relative_path is None:
            return None
        p = Path(relative_path)
        return p if p.is_absolute() else Path(os.path.normpath(self.root / p))

    @staticmethod
    def _summary(n: Mapping[str, Any]) -> Dict[str, Any]:
        return {"id": n["id"], "type": n["type"], "label": n["label"]}

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        n = self._nodes.get(node_id)
        return copy.deepcopy(n) if n else None

    def _person_id(self, cluster_id: str) -> str:
        return f"AnonymousPerson:{self.run_id}:{cluster_id}"

    def _observation_row(self, node_id: str) -> Dict[str, Any]:
        n = self._nodes[node_id]
        a = n["attributes"]
        frame_edge = next((e for e in self._in[node_id] if e["relation"] == "HAS_OBSERVATION"), None)
        frame = self._nodes[frame_edge["source"]]["attributes"] if frame_edge else {}
        person_edge = next((e for e in self._out[node_id] if e["relation"] == "OBSERVED_AS"), None)
        return {"observation_node_id": node_id, "detection_id": a["detection_id"], "frame_id": a["frame_id"],
                "source_frame_index": a.get("source_frame_index"), "timestamp_ms": a["timestamp_ms"],
                "cluster_id": self._nodes[person_edge["target"]]["attributes"]["cluster_id"] if person_edge else None,
                "cluster_membership_status": a["cluster_membership_status"], "face_crop_path": a.get("face_crop_path"),
                "processed_image_path": frame.get("processed_image_path"), "original_frame_path": frame.get("original_frame_path"),
                "bbox_xyxy": a.get("bbox_xyxy"), "detection_confidence": a.get("detection_confidence"),
                "evidence_validation_status": a.get("evidence_validation_status"),
                "edges": {"frame": frame_edge["edge_id"] if frame_edge else None,
                          "person": person_edge["edge_id"] if person_edge else None}}

    # -- queries ------------------------------------------------------------------------------
    def get_person_observations(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Observations of a provisional cluster in time order, with crop/frame references and the supporting edges."""
        pid = self._person_id(cluster_id)
        node = self._nodes.get(pid)
        if node is None:
            return None
        rows = [self._observation_row(e["source"]) for e in self._in[pid] if e["relation"] == "OBSERVED_AS"]
        rows.sort(key=lambda r: (r["timestamp_ms"], _det_key(r["detection_id"])))
        edges = [e for e in self._in[pid] if e["relation"] == "OBSERVED_AS"]
        return {"cluster_id": cluster_id, "node_id": pid, "provisional": True,
                "observation_count": len(rows), "distinct_frame_count": len({r["frame_id"] for r in rows}),
                "first_observed_timestamp_ms": rows[0]["timestamp_ms"] if rows else None,
                "last_observed_timestamp_ms": rows[-1]["timestamp_ms"] if rows else None, "observations": rows,
                "evidence_class": "inferred", "evidence": [{"edge_id": e["edge_id"], "evidence": e["evidence"]} for e in
                                                           sorted(edges, key=lambda e: e["edge_id"])],
                "note": "a provisional group of visually similar faces; not a verified identity. First/last are observation "
                        "times, not proof of continuous presence."}

    def get_related_events(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Annotated events linked to a cluster: explicit links (observed) and time overlaps (inferred, no involvement implied)."""
        pid = self._person_id(cluster_id)
        if pid not in self._nodes:
            return None
        found: Dict[str, Dict[str, Any]] = {}

        def entry(event_id: str) -> Dict[str, Any]:
            n = self._nodes[event_id]
            if event_id not in found:
                a = n["attributes"]
                found[event_id] = {"event_id": a["event_id"], "label": a["label"], "range_ms": [a["start_ms"], a["end_ms"]],
                                   "link_bases": [], "supporting_observation_ids": [], "supporting_frame_ids": [], "edge_ids": [],
                                   "evidence": []}
            return found[event_id]

        for e in self._out[pid]:                                                         # cluster named in the annotation
            if e["relation"] == "ASSOCIATED_WITH_EVENT":
                x = entry(e["target"])
                x["link_bases"].append("annotation_cluster_ids")
                x["edge_ids"].append(e["edge_id"])
                x["evidence"].extend(e["evidence"])
        members = [e["source"] for e in self._in[pid] if e["relation"] == "OBSERVED_AS"]
        for oid in members:
            det = self._nodes[oid]["attributes"]["detection_id"]
            for e in self._out[oid]:                                                     # observation named in the annotation
                if e["relation"] == "ASSOCIATED_WITH_EVENT":
                    x = entry(e["target"])
                    x["link_bases"].append("annotation_detection_ids")
                    x["supporting_observation_ids"].append(det)
                    x["edge_ids"].append(e["edge_id"])
                    x["evidence"].extend(e["evidence"])
            for fe in self._in[oid]:
                if fe["relation"] != "HAS_OBSERVATION":
                    continue
                for e in self._out[fe["source"]]:                                        # observation's frame inside a range
                    if e["relation"] == "ASSOCIATED_WITH_EVENT":
                        x = entry(e["target"])
                        x["link_bases"].append("time_overlap")
                        x["supporting_observation_ids"].append(det)
                        x["supporting_frame_ids"].append(self._nodes[fe["source"]]["attributes"]["frame_id"])
                        x["edge_ids"].append(e["edge_id"])
                        x["evidence"].extend(e["evidence"])
        events = []
        for eid in sorted(found):
            x = found[eid]
            bases = sorted(set(x["link_bases"]))
            explicit = any(b.startswith("annotation_") for b in bases)
            x.update(link_bases=bases, supporting_observation_ids=sorted(set(x["supporting_observation_ids"]), key=_det_key),
                     supporting_frame_ids=sorted(set(x["supporting_frame_ids"])), edge_ids=sorted(set(x["edge_ids"])),
                     evidence_class="observed" if explicit else "inferred",
                     note=None if explicit else "the cluster was observed during the annotated time range; this does not imply involvement")
            seen, uniq = set(), []
            for ev in x["evidence"]:
                key = json.dumps(ev, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    uniq.append(ev)
            x["evidence"] = uniq
            events.append(x)
        return {"cluster_id": cluster_id, "provisional": True, "events": events,
                "note": "events are your own annotations; none are generated by this system"}

    def get_observations_in_time_range(self, start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
        """Observations with ``start_ms <= timestamp_ms <= end_ms`` (inclusive), by time then detection ID."""
        if not (_is_int(start_ms) and _is_int(end_ms)):
            raise ValueError("start_ms and end_ms must be integers (milliseconds)")
        if start_ms > end_ms:
            raise ValueError(f"start_ms ({start_ms}) must not be greater than end_ms ({end_ms})")
        lo, hi = bisect.bisect_left(self._times, start_ms), bisect.bisect_right(self._times, end_ms)
        return [self._observation_row(t[2]) for t in self._timeline[lo:hi]]

    def get_graph_neighbors(self, node_id: str, relation: Optional[str] = None, direction: str = "both") -> Optional[List[Dict[str, Any]]]:
        """Neighbouring nodes with the connecting edge, its evidence class and evidence references. None if the node is unknown."""
        if node_id not in self._nodes:
            return None
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in' or 'both'")
        res = []
        for d, edges in (("out", self._out[node_id]), ("in", self._in[node_id])):
            if direction not in (d, "both"):
                continue
            for e in edges:
                if relation and e["relation"] != relation:
                    continue
                other = e["target"] if d == "out" else e["source"]
                res.append({"direction": d, "edge_id": e["edge_id"], "relation": e["relation"], "evidence_class": e["evidence_class"],
                            "neighbor": self._summary(self._nodes[other]), "evidence": copy.deepcopy(e["evidence"]),
                            "uncertainty": copy.deepcopy(e["uncertainty"])})
        res.sort(key=lambda r: (RELATION_ORDER.index(r["relation"]), r["direction"], r["neighbor"]["id"]))
        return res

    def get_evidence_for_relationship(self, edge_id: str) -> Optional[Dict[str, Any]]:
        """Why a relationship exists: class, rule, explanation, evidence references, both endpoints, uncertainty."""
        e = self._edges.get(edge_id)
        if e is None:
            return None
        return {"edge_id": edge_id, "relation": e["relation"], "evidence_class": e["evidence_class"],
                "source": self._summary(self._nodes[e["source"]]), "target": self._summary(self._nodes[e["target"]]),
                "directed": e["directed"], "evidence": copy.deepcopy(e["evidence"]), "provenance": copy.deepcopy(e["provenance"]),
                "attributes": copy.deepcopy(e["attributes"]), "uncertainty": copy.deepcopy(e["uncertainty"]),
                "model": {k: RELATION_MODEL[e["relation"]][k] for k in ("description", "created")}}

    def list_persons(self) -> List[Dict[str, Any]]:
        return sorted(({"cluster_id": n["attributes"]["cluster_id"], "node_id": n["id"], "provisional": True,
                        "member_count": n["attributes"]["member_count"],
                        "first_observed_timestamp_ms": n["attributes"]["first_observed_timestamp_ms"],
                        "last_observed_timestamp_ms": n["attributes"]["last_observed_timestamp_ms"],
                        "quality_flags": list(n["attributes"]["quality_flags"])}
                       for n in self.data["nodes"] if n["type"] == "AnonymousPerson"), key=lambda p: p["cluster_id"])

    def list_events(self) -> List[Dict[str, Any]]:
        return sorted(({"event_id": n["attributes"]["event_id"], "label": n["attributes"]["label"],
                        "range_ms": [n["attributes"]["start_ms"], n["attributes"]["end_ms"]]}
                       for n in self.data["nodes"] if n["type"] == "Event"), key=lambda e: e["event_id"])


# ------------------------------------------------------------------ verification
def verify_graph(output_root: Any) -> List[str]:
    """Check a built graph: structure, edge rules, evidence-class labelling, no forbidden edges, agreement with the
    evidence index (membership), the correlation report, and staleness of the source evidence index (empty = OK)."""
    root = Path(output_root)
    try:
        kg = KnowledgeGraph.load(root)
    except KnowledgeGraphError as exc:
        return [str(exc)]
    d = kg.data
    problems: List[str] = []
    ids = [n["id"] for n in d["nodes"]]
    if len(set(ids)) != len(ids):
        problems.append("node ids are not unique")
    if any(n["type"] not in TYPE_ORDER for n in d["nodes"]):
        problems.append("a node has an unknown type")
    eids = [e["edge_id"] for e in d["edges"]]
    if len(set(eids)) != len(eids):
        problems.append("edge ids are not unique")
    nodes = {n["id"]: n for n in d["nodes"]}
    for e in d["edges"]:
        label = f"edge {e['edge_id']} ({e['relation']})"
        if e["relation"] not in RELATION_MODEL:
            problems.append(f"{label}: unknown relation")
            continue
        if e["edge_id"] != _edge_id(e["relation"], e["source"], e["target"]):
            problems.append(f"{label}: edge_id is not the deterministic id of its relation/source/target")
        s, t = nodes.get(e["source"]), nodes.get(e["target"])
        if s is None or t is None:
            problems.append(f"{label}: endpoint missing from the node list")
            continue
        model = RELATION_MODEL[e["relation"]]
        if [s["type"], t["type"]] not in model["endpoints"]:
            problems.append(f"{label}: {s['type']} -> {t['type']} is not allowed for {e['relation']}")
        expected = model["evidence_class"]
        if isinstance(expected, dict):
            expected = expected.get(e["attributes"].get("basis"))
        if e["evidence_class"] != expected:
            problems.append(f"{label}: evidence_class {e['evidence_class']!r} should be {expected!r}")
        if not e["evidence"] or not e["provenance"].get("rule") or not e["provenance"].get("explanation"):
            problems.append(f"{label}: missing evidence references, rule or explanation")
        if e["evidence_class"] == "uncertain" and not e.get("uncertainty"):
            problems.append(f"{label}: an uncertain edge has no uncertainty label")
        if e["relation"] == "OBSERVED_AS" and not e.get("uncertainty"):
            problems.append(f"{label}: cluster membership must carry its provisional label")
        if e["directed"] != model["directed"]:
            problems.append(f"{label}: directed flag disagrees with the model")
    types = Counter(n["type"] for n in d["nodes"])
    if (types.get("Camera") or types.get("Location")) and not d["source"].get("camera_metadata"):
        problems.append("Camera/Location nodes exist without supplied camera metadata")
    if types.get("Event") and not d["source"].get("event_annotations"):
        problems.append("Event nodes exist without supplied event annotations")
    if any(e["relation"] in ("OBSERVED_BY_CAMERA", "LOCATED_AT") for e in d["edges"]) and not types.get("Camera"):
        problems.append("camera edges exist without Camera nodes")
    c = d["counts"]
    if c["nodes"] != len(d["nodes"]) or c["edges"] != len(d["edges"]):
        problems.append("counts do not match the node/edge lists")
    issue_obs = {i.get("detection_id") for i in d["validation"]["issues"] if i["code"] == "OBSERVATION_FRAME_MISSING"}
    for n in d["nodes"]:
        if n["type"] == "Observation" and n["attributes"]["detection_id"] not in issue_obs:
            if sum(1 for e in kg._in[n["id"]] if e["relation"] == "HAS_OBSERVATION") != 1:
                problems.append(f"{n['id']}: does not have exactly one source-frame edge")
    frames = sorted((n for n in d["nodes"] if n["type"] == "Frame"),
                    key=lambda n: (n["attributes"]["source_frame_index"], n["attributes"]["frame_id"]))
    prec = {(e["source"], e["target"]) for e in d["edges"] if e["relation"] == "PRECEDES"}
    if prec != {(a["id"], b["id"]) for a, b in zip(frames, frames[1:])}:
        problems.append("PRECEDES edges are not exactly the adjacent-frame chain")
    # agreement with the evidence index
    src = d["source"]["evidence_index"]
    idx_path = kg.resolve(src["path"])
    try:
        raw = idx_path.read_bytes()
        if _sha256_bytes(raw) != src["sha256"]:
            problems.append("the evidence index has CHANGED since the graph was built (stale graph): rebuild it")
        else:
            index = json.loads(raw.decode("utf-8"))
            want = {(f"Observation:{d['run_id']}:{r['detection_id']}", f"AnonymousPerson:{d['run_id']}:{r['cluster_id']}")
                    for r in index["evidence_records"] if r["cluster_membership_status"] == "clustered"}
            have = {(e["source"], e["target"]) for e in d["edges"] if e["relation"] == "OBSERVED_AS"}
            if want != have and not any(i["code"] in ("MEMBERSHIP_MISMATCH", "PERSON_MEMBER_MISSING", "DUPLICATE_OBSERVATION_ID")
                                        for i in d["validation"]["issues"]):
                problems.append("OBSERVED_AS edges do not match the cluster membership in the evidence index")
            n_obs = sum(1 for n in d["nodes"] if n["type"] == "Observation")
            if n_obs != len(index["evidence_records"]):
                problems.append(f"{n_obs} Observation nodes but the evidence index has {len(index['evidence_records'])} records")
    except (OSError, ValueError, KeyError):
        problems.append(f"the evidence index could not be read at {src['path']}")
    # correlation report
    try:
        corr = json.loads((root / METADATA_DIRNAME / CORRELATION_FILENAME).read_text(encoding="utf-8"))
        persons = {g["cluster_id"]: g for g in corr["candidate_groups"] if g["group_type"] == "provisional_person"}
        graph_persons = {n["attributes"]["cluster_id"]: n for n in d["nodes"] if n["type"] == "AnonymousPerson"}
        if set(persons) != set(graph_persons):
            problems.append("event_correlation.json persons do not match the AnonymousPerson nodes")
        for cid, g in persons.items():
            if cid in graph_persons and g["observation_count"] != graph_persons[cid]["attributes"]["member_count"]:
                problems.append(f"event_correlation.json: {cid} observation count differs from the graph")
            ts = g["timestamps_ms"]
            if ts != sorted(ts):
                problems.append(f"event_correlation.json: {cid} observations are not in time order")
    except (OSError, ValueError, KeyError):
        problems.append("event_correlation.json is missing or unreadable")
    return problems


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="knowledge_graph.py",
        description="TRACE-AI Module 6: build and query the evidence knowledge graph and event-correlation report.",
        epilog="Exit codes: build 0 complete / 3 partial / 1 failed / 2 invalid arguments; queries 0 found / 1 not found.")
    p.add_argument("--run-dir", help="run directory holding metadata/evidence_index.json (Module 5 output)")
    p.add_argument("--evidence-index", help="path to evidence_index.json (default: <run-dir>/metadata/evidence_index.json)")
    p.add_argument("--camera-metadata", help="OPTIONAL camera/location metadata JSON (a separate input; see README)")
    p.add_argument("--events", help="OPTIONAL manual event annotations JSON (a separate input; see README)")
    p.add_argument("--output-dir", help="output root (default: the run dir)")
    p.add_argument("--existing", default="fail", choices=list(EXISTING_POLICIES))
    p.add_argument("--no-graphml", action="store_true")
    p.add_argument("--no-html", action="store_true")
    p.add_argument("--burst-gap-ms", type=int, default=3000, help="max gap inside one observation burst (default 3000)")
    p.add_argument("--candidate-matching", action="store_true", help="enable uncertain POSSIBLY_SAME_PERSON_AS candidates (off by default)")
    p.add_argument("--candidate-min-similarity", type=float, default=0.5)
    p.add_argument("--candidate-min-members", type=int, default=2)
    q = p.add_argument_group("queries (read the existing graph; nothing is rebuilt)")
    q.add_argument("--person", metavar="U01", help="observations of a provisional cluster, in time order")
    q.add_argument("--events-for", metavar="U01", help="annotated events linked to a provisional cluster")
    q.add_argument("--time-range", nargs=2, type=int, metavar=("START_MS", "END_MS"))
    q.add_argument("--neighbors", metavar="NODE_ID")
    q.add_argument("--relation", help="with --neighbors: only this relation")
    q.add_argument("--edge", metavar="EDGE_ID", help="why a relationship exists (evidence, rule, class)")
    q.add_argument("--list-persons", action="store_true")
    q.add_argument("--list-events", action="store_true")
    q.add_argument("--summary", action="store_true", help="counts, validation and what is not supported")
    q.add_argument("--verify", action="store_true")
    q.add_argument("--graph", help="path to knowledge_graph.json (default: <run-dir or output-dir>/metadata/knowledge_graph.json)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    query = any([args.person, args.events_for, args.time_range, args.neighbors, args.edge, args.list_persons,
                 args.list_events, args.summary, args.verify])

    def emit(obj: Any) -> None:
        print(json.dumps(obj, indent=2))

    if query:
        location = args.graph or args.output_dir or args.run_dir
        if not location:
            parser.error("give --run-dir (or --output-dir / --graph) to locate the knowledge graph")
        if args.graph:
            location = str(Path(args.graph).parent.parent)
        try:
            if args.verify:
                problems = verify_graph(location)
                emit({"verified": not problems, "problems": problems})
                return 1 if problems else 0
            kg = KnowledgeGraph.load(location)
            if args.summary:
                d = kg.data
                emit({"run_id": d["run_id"], "graph_status": d["graph_status"], "counts": d["counts"], "validation":
                      {"error_count": d["validation"]["error_count"], "warning_count": d["validation"]["warning_count"],
                       "issues": d["validation"]["issues"]}, "not_supported": d["not_supported"],
                      "provisional_notice": d["provisional_notice"]})
                return 0
            if args.list_persons:
                emit({"persons": kg.list_persons(), "provisional_notice": PROVISIONAL_NOTICE})
                return 0
            if args.list_events:
                emit({"events": kg.list_events()})
                return 0
            if args.person:
                result: Any = kg.get_person_observations(args.person)
            elif args.events_for:
                result = kg.get_related_events(args.events_for)
            elif args.time_range:
                result = {"start_ms": args.time_range[0], "end_ms": args.time_range[1],
                          "observations": kg.get_observations_in_time_range(*args.time_range)}
            elif args.neighbors:
                result = kg.get_graph_neighbors(args.neighbors, args.relation)
                result = None if result is None else {"node_id": args.neighbors, "neighbors": result}
            else:
                result = kg.get_evidence_for_relationship(args.edge)
            if result is None:
                emit({"found": False, "error": "not found in the knowledge graph"})
                return 1
            emit(result)
            return 0
        except ValueError as exc:
            emit({"error": str(exc)})
            return 2
        except (KnowledgeGraphError, OSError) as exc:
            emit({"error": str(exc), "error_type": type(exc).__name__})
            return 1

    if not args.run_dir:
        parser.error("--run-dir is required to build the graph")
    res = build_knowledge_graph(KnowledgeGraphConfig(
        run_dir=args.run_dir, evidence_index_path=args.evidence_index, camera_metadata_path=args.camera_metadata,
        event_annotations_path=args.events, output_dir=args.output_dir, existing_outputs=args.existing,
        write_graphml=not args.no_graphml, write_html=not args.no_html, burst_gap_ms=args.burst_gap_ms,
        enable_candidate_matching=args.candidate_matching, candidate_min_similarity=args.candidate_min_similarity,
        candidate_min_members=args.candidate_min_members))
    emit(res.to_dict())
    if res.status == "complete":
        return 0
    if res.status == "partial":
        return 3
    return 2 if res.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
