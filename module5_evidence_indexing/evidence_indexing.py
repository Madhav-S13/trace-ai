"""TRACE-AI Module 5: observation metadata and evidence indexing.

Joins the outputs of Modules 1-4 into one queryable, validated evidence index: one record per face
detection with its cluster membership, crop, frames, timestamp, source video and embedding reference.

It ORGANISES existing outputs. It never re-detects faces, never computes embeddings, never changes a
cluster assignment, and never modifies a source manifest or file. Cluster IDs (U01, U02, ...) stay what
Module 4 made them: provisional anonymous groups of visually similar faces, not identities. Nothing here
infers who someone is, where they went, or that they were present anywhere beyond the recorded observations.

Reads the manifests only (no imports from Modules 1-4). The query side (``EvidenceIndex``) needs only the
standard library; building the index additionally uses numpy (embedding array headers) and OpenCV (crop sizes).
"""
from __future__ import annotations

import argparse
import bisect
import copy
import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "EvidenceIndexConfig", "IndexResult", "build_evidence_index", "EvidenceIndex", "verify_index",
    "main", "EvidenceIndexError", "ConfigError", "ManifestError", "IndexFormatError", "OutputExistsError",
]

SCHEMA_VERSION = "1.0"
SUPPORTED_SOURCE_SCHEMA_VERSIONS = ("1.0",)
MODULE_NAME = "evidence_indexing"
METADATA_DIRNAME = "metadata"
INDEX_FILENAME = "evidence_index.json"
SUMMARY_FILENAME = "evidence_summary.json"
CSV_FILENAME = "evidence_index.csv"
DEFAULT_MANIFESTS = {
    "frame": "frame_manifest.json", "preprocessing": "preprocessing_manifest.json",
    "detection": "detection_manifest.json", "clustering": "clustering_manifest.json"}
REQUIRED_KINDS = ("detection", "clustering")
EXISTING_POLICIES = ("fail", "overwrite")
PROVISIONAL_NOTICE = ("Cluster IDs are provisional anonymous groups of visually similar face observations from one "
                      "run. They are not verified identities, and observation times do not prove continuous presence "
                      "or movement.")
PATH_BASE_NOTE = ("every path in this index is relative to the index root (the directory that contains 'metadata/'); "
                  "absolute only if no relative path exists")
REFERENCE_ERROR_CODES = frozenset({
    "MISSING_CROP_FILE", "UNREADABLE_CROP", "MISSING_PROCESSED_IMAGE", "MISSING_ORIGINAL_FRAME",
    "MISSING_EMBEDDING_FILE", "UNREADABLE_EMBEDDING_FILE", "MISSING_EMBEDDING_REFERENCE",
    "EMBEDDING_INDEX_OUT_OF_RANGE", "EMBEDDING_INDEX_DUPLICATE", "MISSING_CLUSTERING_OBSERVATION"})

logger = logging.getLogger("trace_ai.evidence_indexing")


# --------------------------------------------------------------------------- errors
class EvidenceIndexError(Exception):
    """Base class for expected, reportable failures."""


class ConfigError(EvidenceIndexError):
    """Invalid configuration or arguments."""


class ManifestError(EvidenceIndexError):
    """A source manifest is missing, unreadable or violates its contract; the index cannot be trusted."""


class IndexFormatError(EvidenceIndexError):
    """An evidence index file is missing or malformed."""


class OutputExistsError(EvidenceIndexError):
    """Output already exists and the policy is 'fail'."""


# ------------------------------------------------------------------- configuration
@dataclass
class EvidenceIndexConfig:
    """Inputs for :func:`build_evidence_index`.

    ``run_dir`` is the shared run directory. Each manifest defaults to ``<run_dir>/metadata/<name>.json`` and
    may be overridden. Detection and clustering manifests are required; the frame and preprocessing manifests
    are optional (missing ones are reported and the fields only they provide stay null).
    """
    run_dir: Any
    frame_manifest_path: Optional[Any] = None
    preprocessing_manifest_path: Optional[Any] = None
    detection_manifest_path: Optional[Any] = None
    clustering_manifest_path: Optional[Any] = None
    output_dir: Optional[Any] = None          # index root; default = run_dir
    existing_outputs: str = "fail"            # "fail" | "overwrite"
    write_csv: bool = True
    verify_crop_dimensions: bool = True       # decode each face crop and compare with the recorded size

    def validated(self) -> "EvidenceIndexConfig":
        if self.run_dir is None or str(self.run_dir).strip() == "":
            raise ConfigError("run_dir is required")
        if self.existing_outputs not in EXISTING_POLICIES:
            raise ConfigError(f"existing_outputs must be one of {EXISTING_POLICIES}, got {self.existing_outputs!r}")
        for name in ("write_csv", "verify_crop_dimensions"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be a bool, got {getattr(self, name)!r}")
        return self


@dataclass
class IndexResult:
    status: str                              # "complete" | "partial" | "failed"
    run_id: Optional[str] = None
    output_root: Optional[Path] = None
    index_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    csv_path: Optional[Path] = None
    record_count: int = 0
    frame_count: int = 0
    cluster_count: int = 0
    error_count: int = 0
    warning_count: int = 0
    duration_seconds: float = 0.0
    error: Optional[str] = None
    error_type: Optional[str] = None
    messages: List[str] = field(default_factory=list)      # first few error/warning messages

    @property
    def ok(self) -> bool:
        return self.status in ("complete", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("output_root", "index_path", "summary_path", "csv_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


# ------------------------------------------------------------------ small helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _np():
    import numpy
    return numpy


def _cv2():
    import cv2
    return cv2


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _det_key(detection_id: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", detection_id or "")
    return (int(m.group(1)), detection_id) if m else (10 ** 18, detection_id or "")


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _abs_path(base: Path, recorded: Any) -> Optional[Path]:
    """Resolve a path recorded in a manifest against its base. Absolute paths are used as recorded."""
    if recorded is None or str(recorded).strip() == "":
        return None
    text = str(recorded)
    if os.path.isabs(text):
        return Path(os.path.normpath(text))
    return Path(os.path.normpath(str(base / text.replace("\\", "/"))))


def _rel(path: Optional[Path], root: Path) -> Optional[str]:
    """Path relative to the index root (posix); absolute posix if no relative path exists (e.g. other drive)."""
    if path is None:
        return None
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return Path(path).as_posix()


class _Issues:
    """Collects validation issues; record-level issues carry a record_id."""

    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []

    def add(self, severity: str, code: str, message: str, **refs: Any) -> Dict[str, Any]:
        item: Dict[str, Any] = {"severity": severity, "code": code, "message": message}
        item.update({k: v for k, v in refs.items() if v is not None})
        self.items.append(item)
        return item


# ------------------------------------------------------------- source manifest adapters
@dataclass
class _Source:
    kind: str
    path: Path
    root: Path                  # directory that contains metadata/ (base of this manifest's own paths)
    data: dict
    sha256: str


def _need(rec: Any, keys: Sequence[str], where: str, kind: str) -> None:
    if not isinstance(rec, dict):
        raise ManifestError(f"{kind} manifest: {where} is not an object")
    for k in keys:
        if k not in rec:
            raise ManifestError(f"{kind} manifest: {where} is missing required key '{k}'")


def _need_int(rec: dict, key: str, where: str, kind: str) -> None:
    if not _is_int(rec[key]) or rec[key] < 0:
        raise ManifestError(f"{kind} manifest: {where}.{key} must be an integer >= 0, got {rec[key]!r}")


def _load_source(kind: str, path: Path, run_dir: Path) -> _Source:
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"{kind} manifest unreadable or not valid JSON ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{kind} manifest root must be a JSON object ({path})")
    for key in ("schema_version", "run_id"):
        if key not in data:
            raise ManifestError(f"{kind} manifest is missing required key '{key}' ({path})")
    if data["schema_version"] not in SUPPORTED_SOURCE_SCHEMA_VERSIONS:
        raise ManifestError(f"{kind} manifest has unsupported schema_version {data['schema_version']!r} "
                            f"(supported: {SUPPORTED_SOURCE_SCHEMA_VERSIONS})")
    if not isinstance(data["run_id"], str) or not data["run_id"]:
        raise ManifestError(f"{kind} manifest run_id must be a non-empty string")
    root = path.parent.parent if path.parent.name == METADATA_DIRNAME else run_dir
    if kind == "clustering":
        for key in ("observations", "clusters"):
            if not isinstance(data.get(key), list):
                raise ManifestError(f"clustering manifest: '{key}' must be a list")
        for i, o in enumerate(data["observations"]):
            _need(o, ("detection_id", "frame_id", "source_frame_index", "timestamp_ms", "embedding_status", "cluster_id"),
                  f"observations[{i}]", kind)
            _need_int(o, "source_frame_index", f"observations[{i}]", kind)
            _need_int(o, "timestamp_ms", f"observations[{i}]", kind)
        for i, c in enumerate(data["clusters"]):
            _need(c, ("cluster_id", "member_detection_ids"), f"clusters[{i}]", kind)
            if not isinstance(c["member_detection_ids"], list):
                raise ManifestError(f"clustering manifest: clusters[{i}].member_detection_ids must be a list")
    else:
        if not isinstance(data.get("frames"), list):
            raise ManifestError(f"{kind} manifest: 'frames' must be a list")
        need = {"frame": ("frame_id", "source_frame_index", "timestamp_ms", "image_path"),
                "preprocessing": ("frame_id", "source_frame_index", "timestamp_ms", "status"),
                "detection": ("frame_id", "source_frame_index", "timestamp_ms", "status", "detections")}[kind]
        for i, fr in enumerate(data["frames"]):
            _need(fr, need, f"frames[{i}]", kind)
            _need_int(fr, "source_frame_index", f"frames[{i}]", kind)
            _need_int(fr, "timestamp_ms", f"frames[{i}]", kind)
            if kind == "detection":
                if not isinstance(fr["detections"], list):
                    raise ManifestError(f"detection manifest: frames[{i}].detections must be a list")
                for j, d in enumerate(fr["detections"]):
                    _need(d, ("detection_id", "face_crop_path", "bbox_xyxy", "confidence"),
                          f"frames[{i}].detections[{j}]", kind)
    return _Source(kind, path, root, data, _sha256_bytes(raw))


def _chain(src: Optional[_Source]) -> Optional[Path]:
    """Directory that ``src``'s upstream paths are relative to (its root joined with source_run_dir)."""
    return Path(os.path.normpath(str(src.root / (src.data.get("source_run_dir") or ".")))) if src else None


# ---------------------------------------------------------------------- build
def build_evidence_index(config: Any) -> IndexResult:
    """Build ``evidence_index.json``, ``evidence_summary.json`` (and optionally a CSV) from the four manifests.

    ``config`` is an :class:`EvidenceIndexConfig` or a mapping of its fields. Never raises for expected
    failures: inspect ``result.status`` ("complete", "partial", "failed").
    """
    started = time.perf_counter()
    root: Optional[Path] = None
    try:
        if isinstance(config, Mapping):
            try:
                config = EvidenceIndexConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, EvidenceIndexConfig):
            raise ConfigError("config must be an EvidenceIndexConfig or a mapping")
        cfg = config.validated()
        run_dir = Path(cfg.run_dir).resolve()
        if not run_dir.is_dir():
            raise ConfigError(f"run_dir does not exist or is not a directory: {run_dir}")
        root = Path(cfg.output_dir).resolve() if cfg.output_dir else run_dir
        return _build(cfg, run_dir, root, started)
    except EvidenceIndexError as exc:
        logger.error("evidence indexing failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:
        logger.exception("unexpected error while building the evidence index")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return IndexResult(status="failed", output_root=root, duration_seconds=round(time.perf_counter() - started, 3),
                       error=err, error_type=err_type)


def _build(cfg: EvidenceIndexConfig, run_dir: Path, root: Path, started: float) -> IndexResult:
    issues = _Issues()
    meta_dir = root / METADATA_DIRNAME
    out_index, out_summary, out_csv = meta_dir / INDEX_FILENAME, meta_dir / SUMMARY_FILENAME, meta_dir / CSV_FILENAME

    existing = [p for p in (out_index, out_summary, out_csv) if p.exists()]
    if existing and cfg.existing_outputs == "fail":
        raise OutputExistsError(f"evidence index output already exists in {meta_dir}; use a different output_dir "
                                "or set existing_outputs to 'overwrite'")

    # ---- load manifests ----------------------------------------------------------
    sources: Dict[str, _Source] = {}
    for kind, default in DEFAULT_MANIFESTS.items():
        given = getattr(cfg, f"{kind}_manifest_path")
        path = Path(given).resolve() if given else run_dir / METADATA_DIRNAME / default
        if not path.is_file():
            if kind in REQUIRED_KINDS or given:
                raise ManifestError(f"{kind} manifest not found: {path}")
            issues.add("warning", "MISSING_OPTIONAL_MANIFEST",
                       f"{kind} manifest not found ({path}); fields only it provides stay null")
            continue
        sources[kind] = _load_source(kind, path, run_dir)
    m1, m2, m3, m4 = (sources.get(k) for k in ("frame", "preprocessing", "detection", "clustering"))

    run_ids = {s.data["run_id"] for s in sources.values()}
    if len(run_ids) > 1:
        raise ManifestError("run_id differs between manifests: " + ", ".join(
            f"{k}={s.data['run_id']}" for k, s in sources.items()) + " (refusing to mix runs)")
    run_id = run_ids.pop()
    vids = {s.data.get("source_video_id") for s in sources.values() if s.data.get("source_video_id")}
    if len(vids) > 1:
        raise ManifestError("source_video_id differs between manifests: " + ", ".join(
            f"{k}={s.data.get('source_video_id')}" for k, s in sources.items()))
    video_id = next(iter(vids), None)
    video_path = next((s.data.get("source_video") for s in (m1, m2, m3, m4) if s and s.data.get("source_video")), None)

    # ---- each manifest's paths are relative to its own root; follow the source_run_dir chain ------
    root3 = m3.root                                                         # where face crops live
    root3_from_m4 = _chain(m4)

    # ---- frames table ---------------------------------------------------------------
    fps = m1.data.get("video_fps") if m1 else None
    frames: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def touch(fid: str) -> Dict[str, Any]:
        if fid not in frames:
            frames[fid] = {"source_frame_index": None, "timestamp_ms": None,
                           "extraction_status": "missing" if m1 else "not_provided",
                           "preprocessing_status": "missing" if m2 else "not_provided",
                           "detection_status": "missing", "detection_count": 0, "detection_ids": [],
                           "original_width": None, "original_height": None, "processed_width": None,
                           "processed_height": None, "image_width": None, "image_height": None,
                           "seen": {}, "abs": {}}
            order.append(fid)
        return frames[fid]

    seen_frame_ids: Dict[str, set] = defaultdict(set)
    for kind, src in (("frame", m1), ("preprocessing", m2), ("detection", m3)):
        if src is None:
            continue
        for fr in src.data["frames"]:
            fid = fr["frame_id"]
            if fid in seen_frame_ids[kind]:
                issues.add("error", "DUPLICATE_FRAME_ID", f"frame_id {fid} appears more than once in the {kind} manifest",
                           frame_id=fid)
                continue
            seen_frame_ids[kind].add(fid)
            f = touch(fid)
            f["seen"][kind] = (fr["source_frame_index"], fr["timestamp_ms"])
            if kind == "frame":
                f["extraction_status"] = "extracted"
                f["abs"]["original"] = _abs_path(src.root, fr.get("image_path"))
                f["original_width"], f["original_height"] = fr.get("width"), fr.get("height")
            elif kind == "preprocessing":
                f["preprocessing_status"] = fr["status"]
                f["abs"]["processed_m2"] = _abs_path(src.root, fr.get("processed_image_path"))
                f["abs"]["original_m2"] = _abs_path(_chain(src), fr.get("original_image_path"))
                f["original_width"] = f["original_width"] or fr.get("original_width")
                f["original_height"] = f["original_height"] or fr.get("original_height")
                f["processed_width"], f["processed_height"] = fr.get("processed_width"), fr.get("processed_height")
            else:
                f["detection_status"] = fr["status"]
                f["abs"]["processed_m3"] = _abs_path(_chain(src), fr.get("processed_image_path"))
                f["image_width"], f["image_height"] = fr.get("image_width"), fr.get("image_height")
                f["processed_width"] = f["processed_width"] or fr.get("image_width")
                f["processed_height"] = f["processed_height"] or fr.get("image_height")
                f["original_width"] = f["original_width"] or fr.get("original_width")
                f["original_height"] = f["original_height"] or fr.get("original_height")

    unresolved_original: List[str] = []
    for fid in order:
        f = frames[fid]
        if len(set(f["seen"].values())) > 1:
            issues.add("error", "FRAME_IDENTITY_MISMATCH",
                       f"{fid}: source_frame_index/timestamp_ms differ between manifests: "
                       + "; ".join(f"{k}={v}" for k, v in f["seen"].items()), frame_id=fid)
        f["source_frame_index"], f["timestamp_ms"] = next(iter(f["seen"].values()), (None, None))
        idx, ts = f["source_frame_index"], f["timestamp_ms"]
        if m1 and "frame" in f["seen"] and isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0 \
                and _is_int(idx) and _round_half_up(idx * 1000.0 / fps) != ts:
            issues.add("warning", "TIMESTAMP_FPS_MISMATCH",
                       f"{fid}: timestamp_ms {ts} is not frame {idx} at {fps} fps", frame_id=fid)
        if m1 and "frame" not in f["seen"]:
            issues.add("error", "FRAME_NOT_IN_UPSTREAM", f"{fid} is not in the frame manifest", frame_id=fid)
        elif m2 and "preprocessing" not in f["seen"]:
            if "detection" in f["seen"]:
                issues.add("error", "FRAME_NOT_IN_UPSTREAM", f"{fid} is not in the preprocessing manifest", frame_id=fid)
            else:
                issues.add("warning", "FRAME_MISSING_DOWNSTREAM", f"{fid} is missing from the preprocessing manifest",
                           frame_id=fid)
        if "detection" not in f["seen"]:
            issues.add("warning", "FRAME_MISSING_DOWNSTREAM", f"{fid} is missing from the detection manifest", frame_id=fid)
        f["abs"]["original_final"] = f["abs"].get("original") or f["abs"].get("original_m2")
        f["abs"]["processed_final"] = f["abs"].get("processed_m3") or f["abs"].get("processed_m2")
        if f["abs"]["original_final"] is None:
            unresolved_original.append(fid)
    if unresolved_original:
        if len(unresolved_original) == len(order):
            issues.add("warning", "ORIGINAL_FRAME_UNRESOLVED",
                       "original frame paths are unavailable for every frame (provide the frame or preprocessing "
                       "manifest); original_frame_path stays null")
        else:
            for fid in unresolved_original:
                issues.add("warning", "ORIGINAL_FRAME_UNRESOLVED", f"{fid}: original frame path unavailable", frame_id=fid)

    # ---- clustering observations -------------------------------------------------------
    obs_by_id: Dict[str, dict] = {}
    for o in m4.data["observations"]:
        did = o["detection_id"]
        if did in obs_by_id:
            issues.add("error", "DUPLICATE_DETECTION_ID", f"{did} appears more than once in the clustering manifest",
                       detection_id=did)
            continue
        obs_by_id[did] = o
    declared_clusters: Dict[str, dict] = {}
    for c in m4.data["clusters"]:
        if c["cluster_id"] in declared_clusters:
            issues.add("error", "DUPLICATE_CLUSTER_ID", f"cluster {c['cluster_id']} is declared more than once",
                       cluster_id=c["cluster_id"])
            continue
        declared_clusters[c["cluster_id"]] = c

    # ---- one record per detection (manifest order) -------------------------------------
    records: List[Dict[str, Any]] = []
    rec_issue_codes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_det: set = set()
    joined: set = set()
    crop_abs_by_record: Dict[str, Optional[Path]] = {}
    emb_abs_by_record: Dict[str, Optional[Path]] = {}

    def rec_issue(rec: Dict[str, Any], severity: str, code: str, message: str, **refs: Any) -> None:
        item = issues.add(severity, code, message, record_id=rec["record_id"], detection_id=rec["detection_id"],
                          frame_id=rec["frame_id"], **refs)
        rec_issue_codes[rec["record_id"]].append(item)

    def new_record(det_id: str, origin: str) -> Dict[str, Any]:
        rec = {"record_id": f"EV_{len(records):06d}", "run_id": run_id, "source_video_id": video_id,
               "source_video_path": video_path, "frame_id": None, "source_frame_index": None, "timestamp_ms": None,
               "detection_id": det_id, "cluster_id": None, "face_crop_path": None, "processed_image_path": None,
               "original_frame_path": None, "bbox_xyxy": None, "detection_confidence": None, "crop_width": None,
               "crop_height": None, "embedding_path": None, "embedding_index": None, "embedding_dimension": None,
               "embedding_status": "missing", "cluster_membership_status": "unknown",
               "evidence_validation_status": "valid", "issue_codes": [], "error": None,
               "detection_source": origin, "crop_bbox_xyxy": None, "bbox_xyxy_original_frame": None,
               "cluster_similarity": None, "noise_reason": None, "alignment": None}
        records.append(rec)
        return rec

    for fr in m3.data["frames"]:
        fid = fr["frame_id"]
        f = frames[fid]
        if fr["status"] != "success":
            continue
        for det in fr["detections"]:
            did = det["detection_id"]
            rec = new_record(did, "detection_manifest")
            rec.update({"frame_id": fid, "source_frame_index": fr["source_frame_index"],
                        "timestamp_ms": fr["timestamp_ms"], "bbox_xyxy": det.get("bbox_xyxy"),
                        "detection_confidence": det.get("confidence"), "crop_width": det.get("crop_width"),
                        "crop_height": det.get("crop_height"), "crop_bbox_xyxy": det.get("crop_bbox_xyxy"),
                        "bbox_xyxy_original_frame": det.get("bbox_xyxy_original_frame")})
            crop_abs = _abs_path(root3, det.get("face_crop_path"))
            crop_abs_by_record[rec["record_id"]] = crop_abs
            rec["face_crop_path"] = _rel(crop_abs, root)
            rec["processed_image_path"] = _rel(f["abs"].get("processed_final"), root)
            rec["original_frame_path"] = _rel(f["abs"].get("original_final"), root)
            if did in seen_det:
                rec_issue(rec, "error", "DUPLICATE_DETECTION_ID",
                          f"{did} appears more than once in the detection manifest")
            seen_det.add(did)
            f["detection_ids"].append(did)
            f["detection_count"] += 1
            box = det.get("bbox_xyxy")
            if not (isinstance(box, list) and len(box) == 4 and all(_is_int(v) for v in box)
                    and 0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
                rec_issue(rec, "error", "INVALID_BBOX",
                          f"{did}: bbox_xyxy {box!r} is not a valid [x_min, y_min, x_max, y_max]")
            elif f["image_width"] and f["image_height"] and (box[2] > f["image_width"] or box[3] > f["image_height"]):
                rec_issue(rec, "error", "INVALID_BBOX",
                          f"{did}: bbox {box} lies outside the {f['image_width']}x{f['image_height']} frame")
            conf = det.get("confidence")
            if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
                rec_issue(rec, "error", "INVALID_CONFIDENCE", f"{did}: confidence {conf!r} is not a number in [0, 1]")
            obs = obs_by_id.get(did)
            if obs is None:
                rec_issue(rec, "error", "MISSING_CLUSTERING_OBSERVATION",
                          f"{did} has no observation in the clustering manifest (embedding/cluster data unavailable)")
                continue
            joined.add(did)
            _merge_observation(rec, obs, True, m4, root, root3_from_m4, emb_abs_by_record, crop_abs_by_record, rec_issue)

    for did, obs in obs_by_id.items():                      # observations Module 3 never produced
        if did in joined:
            continue
        rec = new_record(did, "clustering_manifest_only")
        fid = obs["frame_id"]
        rec.update({"frame_id": fid, "source_frame_index": obs["source_frame_index"], "timestamp_ms": obs["timestamp_ms"]})
        f = frames.get(fid)
        if f:
            rec["processed_image_path"] = _rel(f["abs"].get("processed_final"), root)
            rec["original_frame_path"] = _rel(f["abs"].get("original_final"), root)
        rec_issue(rec, "error", "ORPHAN_OBSERVATION",
                  f"{did} is in the clustering manifest but not in the detection manifest")
        _merge_observation(rec, obs, False, m4, root, root3_from_m4, emb_abs_by_record, crop_abs_by_record, rec_issue)

    # ---- clusters (computed from the records) ------------------------------------------
    members: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rec_by_det: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        rec_by_det.setdefault(rec["detection_id"], rec)
        cid = rec["cluster_id"]
        if cid is None:
            continue
        if rec["embedding_status"] != "success":
            rec_issue(rec, "error", "CLUSTER_ID_ON_UNEMBEDDED",
                      f"{rec['detection_id']} has cluster_id {cid} but embedding_status {rec['embedding_status']}")
        if cid not in declared_clusters:
            rec["cluster_membership_status"] = "invalid_cluster_reference"
            rec_issue(rec, "error", "INVALID_CLUSTER_REFERENCE",
                      f"{rec['detection_id']} references cluster {cid}, which the clustering manifest does not declare",
                      cluster_id=cid)
            continue
        members[cid].append(rec)
    clusters_out: List[Dict[str, Any]] = []
    for cid, c in declared_clusters.items():
        recs = members.get(cid, [])
        listed = list(c["member_detection_ids"])
        got = {r["detection_id"] for r in recs}
        missing = [d for d in listed if d not in got]
        for d in missing:
            r = rec_by_det.get(d)
            issues.add("error", "CLUSTER_MEMBER_MISSING" if r is None else "CLUSTER_MEMBERSHIP_MISMATCH",
                       f"cluster {cid} lists {d}, " + ("which has no record" if r is None
                                                       else f"but that observation says cluster {r['cluster_id']!r}"),
                       cluster_id=cid, detection_id=d)
        for r in recs:
            if r["detection_id"] not in listed:
                issues.add("error", "CLUSTER_MEMBERSHIP_MISMATCH",
                           f"{r['detection_id']} says cluster {cid}, but the cluster does not list it",
                           cluster_id=cid, detection_id=r["detection_id"])
        ts = [r["timestamp_ms"] for r in recs]
        per_frame = Counter(r["frame_id"] for r in recs)
        conflicts = sum(1 for n in per_frame.values() if n > 1)
        flags = sorted(set(c.get("quality_flags") or []) | ({"same_frame_conflict"} if conflicts else set()))
        rep = c.get("representative_detection_id")
        entry = {"cluster_id": cid, "member_detection_ids": [r["detection_id"] for r in recs], "member_count": len(recs),
                 "first_observed_timestamp_ms": min(ts) if ts else None,
                 "last_observed_timestamp_ms": max(ts) if ts else None,
                 "distinct_frame_count": len(per_frame), "same_frame_conflict_count": conflicts,
                 "frame_ids": sorted(per_frame), "quality_flags": flags,
                 "representative_detection_id": rep if rep in got else None,
                 "missing_member_detection_ids": missing}
        clusters_out.append(entry)
        if conflicts:
            issues.add("warning", "SAME_FRAME_CONFLICT",
                       f"cluster {cid} has {conflicts} frame(s) with more than one member; two faces in one frame cannot "
                       "be one person, so the cluster may merge different people", cluster_id=cid)
        for key, mine in (("first_observed_timestamp_ms", entry["first_observed_timestamp_ms"]),
                          ("last_observed_timestamp_ms", entry["last_observed_timestamp_ms"]),
                          ("member_count", entry["member_count"])):
            if c.get(key) is not None and c[key] != mine:
                issues.add("warning", "CLUSTER_DECLARED_VALUE_MISMATCH",
                           f"cluster {cid}: the clustering manifest says {key}={c[key]} but the records give {mine}; "
                           "the computed value is used", cluster_id=cid)

    # ---- file checks (cached by path) ---------------------------------------------------
    file_ok: Dict[Path, bool] = {}
    crop_dims: Dict[Path, Any] = {}
    emb_shapes: Dict[Path, Any] = {}
    emb_users: Dict[Path, int] = Counter()
    seen_rows: Dict[Tuple[str, int], str] = {}

    def exists(p: Path) -> bool:
        if p not in file_ok:
            file_ok[p] = p.is_file()
        return file_ok[p]

    for rec in records:
        crop_abs = crop_abs_by_record.get(rec["record_id"])
        f = frames.get(rec["frame_id"])
        for label, p, code in (("face crop", crop_abs, "MISSING_CROP_FILE"),
                               ("processed image", f["abs"].get("processed_final") if f else None, "MISSING_PROCESSED_IMAGE"),
                               ("original frame", f["abs"].get("original_final") if f else None, "MISSING_ORIGINAL_FRAME")):
            if p is None:
                if label != "original frame":
                    rec_issue(rec, "error", code, f"{rec['detection_id']}: {label} path is not recorded")
                continue
            if not exists(p):
                rec_issue(rec, "error", code, f"{rec['detection_id']}: {label} file not found: {_rel(p, root)}",
                          path=_rel(p, root))
        if cfg.verify_crop_dimensions and crop_abs is not None and exists(crop_abs):
            if crop_abs not in crop_dims:
                cv2, npm = _cv2(), _np()
                img = cv2.imdecode(npm.fromfile(str(crop_abs), dtype=npm.uint8), cv2.IMREAD_COLOR)
                crop_dims[crop_abs] = (img.shape[1], img.shape[0]) if img is not None else False
            dims = crop_dims[crop_abs]
            if dims is False:
                rec_issue(rec, "error", "UNREADABLE_CROP", f"{rec['detection_id']}: face crop cannot be decoded as an image",
                          path=_rel(crop_abs, root))
            elif _is_int(rec["crop_width"]) and _is_int(rec["crop_height"]) and dims != (rec["crop_width"], rec["crop_height"]):
                rec_issue(rec, "warning", "CROP_SIZE_MISMATCH",
                          f"{rec['detection_id']}: crop file is {dims[0]}x{dims[1]} but the manifest says "
                          f"{rec['crop_width']}x{rec['crop_height']}")
        if rec["embedding_status"] == "success":
            ref, idx = emb_abs_by_record.get(rec["record_id"]), rec["embedding_index"]
            if ref is None or idx is None:
                rec_issue(rec, "error", "MISSING_EMBEDDING_REFERENCE",
                          f"{rec['detection_id']}: embedded observation has no embedding path/index")
                continue
            if ref not in emb_shapes:
                try:
                    emb_shapes[ref] = tuple(_np().load(ref, mmap_mode="r", allow_pickle=False).shape)
                except FileNotFoundError:
                    emb_shapes[ref] = "missing"
                except Exception as exc:
                    emb_shapes[ref] = f"unreadable: {exc}"
            shape = emb_shapes[ref]
            if shape == "missing":
                rec_issue(rec, "error", "MISSING_EMBEDDING_FILE",
                          f"{rec['detection_id']}: embedding array not found: {_rel(ref, root)}", path=_rel(ref, root))
            elif isinstance(shape, str):
                rec_issue(rec, "error", "UNREADABLE_EMBEDDING_FILE", f"{rec['detection_id']}: embedding array {shape}",
                          path=_rel(ref, root))
            elif len(shape) != 2 or not _is_int(idx) or not 0 <= idx < shape[0]:
                rec_issue(rec, "error", "EMBEDDING_INDEX_OUT_OF_RANGE",
                          f"{rec['detection_id']}: embedding_index {idx!r} is outside the array {shape}")
            else:
                emb_users[ref] += 1
                other = seen_rows.get((str(ref), idx))
                if other is not None:
                    rec_issue(rec, "error", "EMBEDDING_INDEX_DUPLICATE",
                              f"{rec['detection_id']} and {other} point at the same embedding row {idx}")
                seen_rows[(str(ref), idx)] = rec["detection_id"]
                if rec["embedding_dimension"] and rec["embedding_dimension"] != shape[1]:
                    rec_issue(rec, "error", "EMBEDDING_DIMENSION_MISMATCH",
                              f"{rec['detection_id']}: the array has {shape[1]} columns, the manifest says "
                              f"{rec['embedding_dimension']}")
    for ref, n in emb_users.items():
        shape = emb_shapes[ref]
        if shape[0] != n:
            issues.add("warning", "EMBEDDING_ARRAY_ROWS_MISMATCH",
                       f"{_rel(ref, root)} has {shape[0]} rows but {n} observation(s) reference it", path=_rel(ref, root))

    # frames without detections: still check that the images an investigator would open exist
    for fid in order:
        f = frames[fid]
        if f["detection_count"]:
            continue
        for label, p, code, applies in (
                ("original frame", f["abs"].get("original_final"), "MISSING_ORIGINAL_FRAME", True),
                ("processed image", f["abs"].get("processed_final"), "MISSING_PROCESSED_IMAGE",
                 f["detection_status"] == "success")):
            if p is not None and applies and not exists(p):
                issues.add("error", code, f"{fid}: {label} file not found: {_rel(p, root)}", frame_id=fid,
                           path=_rel(p, root))

    # ---- per-record verdicts ----------------------------------------------------------
    for rec in records:
        its = rec_issue_codes.get(rec["record_id"], [])
        rec["issue_codes"] = sorted({i["code"] for i in its})
        rec["evidence_validation_status"] = ("invalid" if any(i["severity"] == "error" for i in its)
                                             else "warning" if its else "valid")
    frames_out = [{
        "frame_id": fid, "source_frame_index": frames[fid]["source_frame_index"],
        "timestamp_ms": frames[fid]["timestamp_ms"],
        "original_frame_path": _rel(frames[fid]["abs"].get("original_final"), root),
        "processed_image_path": _rel(frames[fid]["abs"].get("processed_final"), root),
        "extraction_status": frames[fid]["extraction_status"], "preprocessing_status": frames[fid]["preprocessing_status"],
        "detection_status": frames[fid]["detection_status"], "detection_count": frames[fid]["detection_count"],
        "detection_ids": frames[fid]["detection_ids"], "original_width": frames[fid]["original_width"],
        "original_height": frames[fid]["original_height"], "processed_width": frames[fid]["processed_width"],
        "processed_height": frames[fid]["processed_height"]} for fid in order]

    # ---- declared vs computed, global warnings ----------------------------------------------
    computed = _count_records(records)
    declared = {"detection_manifest": {k: m3.data.get(k) for k in ("input_frame_count", "frames_processed", "total_faces_detected")},
                "clustering_manifest": {k: m4.data.get(k) for k in (
                    "input_detection_count", "valid_embedding_count", "failed_embedding_count", "cluster_count",
                    "noise_observation_count")}}
    obs_all = m4.data["observations"]
    comparisons = [
        ("detection_manifest.input_frame_count", m3.data.get("input_frame_count"), len(seen_frame_ids["detection"])),
        ("detection_manifest.frames_processed", m3.data.get("frames_processed"),
         sum(1 for fr in m3.data["frames"] if fr["status"] == "success")),
        ("detection_manifest.total_faces_detected", m3.data.get("total_faces_detected"),
         sum(1 for r in records if r["detection_source"] == "detection_manifest")),
        ("clustering_manifest.input_detection_count", m4.data.get("input_detection_count"), len(obs_all)),
        ("clustering_manifest.valid_embedding_count", m4.data.get("valid_embedding_count"),
         sum(1 for o in obs_all if o["embedding_status"] == "success")),
        ("clustering_manifest.failed_embedding_count", m4.data.get("failed_embedding_count"),
         sum(1 for o in obs_all if o["embedding_status"] == "failed")),
        ("clustering_manifest.cluster_count", m4.data.get("cluster_count"), len(m4.data["clusters"])),
        ("clustering_manifest.noise_observation_count", m4.data.get("noise_observation_count"),
         sum(1 for o in obs_all if o["embedding_status"] == "success" and o["cluster_id"] is None)),
    ]
    mismatches = []
    for name, dec, comp in comparisons:
        if dec is not None and dec != comp:
            mismatches.append({"field": name, "declared": dec, "computed_from_records": comp})
            issues.add("warning", "DECLARED_COUNT_MISMATCH",
                       f"{name} declares {dec} but the records give {comp}; the computed value is used")
    for kind, src in sources.items():
        st = src.data.get("processing_status") or src.data.get("extraction_status")
        if st not in (None, "complete", "success"):
            issues.add("warning", "UPSTREAM_NOT_COMPLETE", f"the {kind} manifest status is '{st}'")
    if not records:
        issues.add("warning", "NO_DETECTIONS", "there are no face detections to index")
    elif not clusters_out:
        issues.add("warning", "NO_CLUSTERS", "no clusters were declared; every detection is unassigned or not embedded")

    # ---- status, summary, files ------------------------------------------------------------
    error_count = sum(1 for i in issues.items if i["severity"] == "error")
    warning_count = sum(1 for i in issues.items if i["severity"] == "warning")
    status = "partial" if error_count else "complete"
    src_refs = {}
    for kind, src in sources.items():
        src_refs[kind + "_manifest"] = {
            "path": _rel(src.path, root), "sha256": src.sha256, "schema_version": src.data["schema_version"],
            "status": src.data.get("processing_status") or src.data.get("extraction_status"),
            "module": src.data.get("module")}
    video = {"source_video_id": video_id, "source_video_path": video_path, "video_fps": fps,
             "video_width": m1.data.get("video_width") if m1 else None,
             "video_height": m1.data.get("video_height") if m1 else None,
             "video_frame_count": m1.data.get("video_frame_count") if m1 else None,
             "reported_duration_ms": m1.data.get("reported_duration_ms") if m1 else None,
             "timestamp_basis": m1.data.get("timestamp_basis") if m1 else None}
    index = {
        "schema_version": SCHEMA_VERSION, "module": MODULE_NAME, "run_id": run_id,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indexing_status": status, "path_base": PATH_BASE_NOTE, "source_manifests": src_refs, "source_video": video,
        "record_counts": {"frames": len(frames_out), "detections": computed["total_detections"],
                          "evidence_records": len(records), "orphan_observations": computed["orphan_observations"],
                          "clusters": len(clusters_out)},
        "validation": {"error_count": error_count, "warning_count": warning_count, "issues": issues.items},
        "provisional_notice": PROVISIONAL_NOTICE,
        "frames": frames_out, "clusters": clusters_out, "evidence_records": records}
    summary = _make_summary(index, declared, mismatches)

    meta_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    try:
        for p in existing:
            p.unlink()
        _write_json_atomic(out_index, index)
        written.append(out_index)
        _write_json_atomic(out_summary, summary)
        written.append(out_summary)
        csv_path: Optional[Path] = None
        if cfg.write_csv:
            _write_csv(out_csv, records)
            written.append(out_csv)
            csv_path = out_csv
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    duration = round(time.perf_counter() - started, 3)
    logger.info("records=%d frames=%d clusters=%d errors=%d warnings=%d status=%s duration=%.3fs run=%s",
                len(records), len(frames_out), len(clusters_out), error_count, warning_count, status, duration, run_id)
    msgs = [f"{i['severity']}: {i['code']}: {i['message']}"
            for i in sorted(issues.items, key=lambda i: i["severity"] != "error")[:8]]
    return IndexResult(status=status, run_id=run_id, output_root=root, index_path=out_index, summary_path=out_summary,
                       csv_path=csv_path, record_count=len(records), frame_count=len(frames_out),
                       cluster_count=len(clusters_out), error_count=error_count, warning_count=warning_count,
                       duration_seconds=duration, messages=msgs)


def _merge_observation(rec: Dict[str, Any], obs: dict, has_detection: bool, m4: _Source, root: Path,
                       root3_from_m4: Optional[Path], emb_abs_by_record: Dict[str, Optional[Path]],
                       crop_abs_by_record: Dict[str, Optional[Path]], rec_issue: Any) -> None:
    """Copy clustering fields into the record and cross-check them against the detection manifest."""
    did = rec["detection_id"]
    rec["embedding_status"] = obs["embedding_status"]
    rec["cluster_id"] = obs["cluster_id"]
    rec["error"] = obs.get("error")
    rec["cluster_similarity"] = obs.get("cluster_similarity")
    rec["noise_reason"] = obs.get("noise_reason")
    rec["alignment"] = obs.get("alignment")
    rec["embedding_dimension"] = m4.data.get("embedding_dimension") if obs["embedding_status"] == "success" else None
    emb_abs = _abs_path(m4.root, obs.get("embedding_path"))
    emb_abs_by_record[rec["record_id"]] = emb_abs
    rec["embedding_path"] = _rel(emb_abs, root)
    rec["embedding_index"] = obs.get("embedding_index")
    if obs["embedding_status"] not in ("success", "failed", "skipped"):
        rec_issue(rec, "error", "INVALID_EMBEDDING_STATUS", f"{did}: unknown embedding_status {obs['embedding_status']!r}")
    if obs["embedding_status"] == "success":
        rec["cluster_membership_status"] = "clustered" if obs["cluster_id"] is not None else "unassigned"
    else:
        rec["cluster_membership_status"] = "not_embedded"
        rec_issue(rec, "warning", "NOT_EMBEDDED",
                  f"{did} has no embedding ({obs['embedding_status']}): {obs.get('error') or 'no detail'}")
    crop4 = _abs_path(root3_from_m4, obs.get("face_crop_path")) if root3_from_m4 else None
    if has_detection:
        for name, mine, theirs in (
                ("frame_id", rec["frame_id"], obs["frame_id"]),
                ("source_frame_index", rec["source_frame_index"], obs["source_frame_index"]),
                ("timestamp_ms", rec["timestamp_ms"], obs["timestamp_ms"]),
                ("bbox_xyxy", rec["bbox_xyxy"], obs.get("bbox_xyxy", rec["bbox_xyxy"])),
                ("confidence", rec["detection_confidence"], obs.get("detection_confidence", rec["detection_confidence"]))):
            if mine != theirs:
                rec_issue(rec, "error", "DETECTION_FIELD_MISMATCH",
                          f"{did}: {name} is {mine!r} in the detection manifest but {theirs!r} in the clustering manifest")
        if crop4 is not None and _rel(crop4, root) != rec["face_crop_path"]:
            rec_issue(rec, "error", "DETECTION_FIELD_MISMATCH",
                      f"{did}: face_crop_path differs between the detection manifest ({rec['face_crop_path']}) and the "
                      f"clustering manifest ({_rel(crop4, root)})")
    else:
        rec["bbox_xyxy"] = obs.get("bbox_xyxy")
        rec["detection_confidence"] = obs.get("detection_confidence")
        rec["crop_width"], rec["crop_height"] = obs.get("crop_width"), obs.get("crop_height")
        crop_abs_by_record[rec["record_id"]] = crop4
        rec["face_crop_path"] = _rel(crop4, root)


def _count_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_status = Counter(r["embedding_status"] for r in records)
    by_member = Counter(r["cluster_membership_status"] for r in records)
    return {
        "total_detections": sum(1 for r in records if r["detection_source"] == "detection_manifest"),
        "orphan_observations": sum(1 for r in records if r["detection_source"] != "detection_manifest"),
        "embedded_detections": by_status.get("success", 0),
        "embedding_failed": by_status.get("failed", 0), "embedding_skipped": by_status.get("skipped", 0),
        "embedding_missing": by_status.get("missing", 0),
        "clustered_detections": by_member.get("clustered", 0),
        "unassigned_detections": by_member.get("unassigned", 0),
        "not_embedded_detections": by_member.get("not_embedded", 0),
        "unknown_membership": by_member.get("unknown", 0) + by_member.get("invalid_cluster_reference", 0),
        "records_with_reference_errors": sum(1 for r in records if REFERENCE_ERROR_CODES & set(r["issue_codes"])),
        "valid_records": sum(1 for r in records if r["evidence_validation_status"] == "valid"),
        "warning_records": sum(1 for r in records if r["evidence_validation_status"] == "warning"),
        "invalid_records": sum(1 for r in records if r["evidence_validation_status"] == "invalid"),
    }


def _make_summary(index: Mapping[str, Any], declared: Mapping[str, Any], mismatches: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    recs = index["evidence_records"]
    c = _count_records(recs)
    issues = index["validation"]["issues"]
    by_code = Counter(i["code"] for i in issues)
    missing_files = sorted({i["path"] for i in issues if i["code"] in REFERENCE_ERROR_CODES and i.get("path")})
    return {
        "schema_version": SCHEMA_VERSION, "run_id": index["run_id"], "built_utc": index["built_utc"],
        "indexing_status": index["indexing_status"],
        "total_frames": len(index["frames"]),
        "frames_with_detections": sum(1 for f in index["frames"] if f["detection_count"] > 0),
        "frames_by_detection_status": dict(sorted(Counter(f["detection_status"] for f in index["frames"]).items())),
        "total_detections": c["total_detections"], "orphan_observations": c["orphan_observations"],
        "total_evidence_records": len(recs),
        "embedded_detections": c["embedded_detections"], "clustered_detections": c["clustered_detections"],
        "unassigned_detections": c["unassigned_detections"], "not_embedded_detections": c["not_embedded_detections"],
        "embedding_status_counts": {"success": c["embedded_detections"], "failed": c["embedding_failed"],
                                    "skipped": c["embedding_skipped"], "missing": c["embedding_missing"]},
        "failed_or_missing_evidence_references": {
            "records_with_reference_errors": c["records_with_reference_errors"],
            "distinct_missing_files": len(missing_files), "missing_files": missing_files},
        "evidence_validation": {"valid": c["valid_records"], "warning": c["warning_records"], "invalid": c["invalid_records"]},
        "cluster_count": len(index["clusters"]),
        "clusters": [{"cluster_id": k["cluster_id"], "member_count": k["member_count"],
                      "first_observed_timestamp_ms": k["first_observed_timestamp_ms"],
                      "last_observed_timestamp_ms": k["last_observed_timestamp_ms"],
                      "distinct_frame_count": k["distinct_frame_count"], "quality_flags": k["quality_flags"]}
                     for k in index["clusters"]],
        "validation": {"error_count": index["validation"]["error_count"], "warning_count": index["validation"]["warning_count"],
                       "issues_by_code": dict(sorted(by_code.items()))},
        "declared_vs_computed": {"declared_in_source_manifests": declared, "mismatches": list(mismatches),
                                 "note": "all counts above are computed from the evidence records; declared values are "
                                         "shown for comparison only"},
        "provisional_notice": PROVISIONAL_NOTICE,
    }


CSV_COLUMNS = ("record_id", "run_id", "source_video_id", "detection_id", "cluster_id", "cluster_membership_status",
               "frame_id", "source_frame_index", "timestamp_ms", "detection_confidence", "bbox_x_min", "bbox_y_min",
               "bbox_x_max", "bbox_y_max", "crop_width", "crop_height", "embedding_status", "embedding_index",
               "face_crop_path", "processed_image_path", "original_frame_path", "evidence_validation_status", "issue_codes")


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(CSV_COLUMNS)
            for r in records:
                box = r["bbox_xyxy"] if isinstance(r["bbox_xyxy"], list) and len(r["bbox_xyxy"]) == 4 else [None] * 4
                w.writerow([r["record_id"], r["run_id"], r["source_video_id"], r["detection_id"], r["cluster_id"],
                            r["cluster_membership_status"], r["frame_id"], r["source_frame_index"], r["timestamp_ms"],
                            r["detection_confidence"], *box, r["crop_width"], r["crop_height"], r["embedding_status"],
                            r["embedding_index"], r["face_crop_path"], r["processed_image_path"], r["original_frame_path"],
                            r["evidence_validation_status"], ";".join(r["issue_codes"])])
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ------------------------------------------------------------------ query interface
REQUIRED_INDEX_KEYS = ("schema_version", "run_id", "built_utc", "indexing_status", "source_manifests", "record_counts",
                       "validation", "frames", "clusters", "evidence_records")
REQUIRED_RECORD_KEYS = (
    "record_id", "run_id", "source_video_id", "source_video_path", "frame_id", "source_frame_index", "timestamp_ms",
    "detection_id", "cluster_id", "face_crop_path", "processed_image_path", "original_frame_path", "bbox_xyxy",
    "detection_confidence", "crop_width", "crop_height", "embedding_path", "embedding_index", "embedding_status",
    "cluster_membership_status", "evidence_validation_status", "error", "issue_codes")
EVIDENCE_VIEW_KEYS = ("record_id", "detection_id", "cluster_id", "frame_id", "source_frame_index", "timestamp_ms",
                      "face_crop_path", "processed_image_path", "original_frame_path", "bbox_xyxy",
                      "bbox_xyxy_original_frame", "detection_confidence", "crop_width", "crop_height", "embedding_path",
                      "embedding_index", "embedding_status", "cluster_membership_status", "source_video_id",
                      "source_video_path", "evidence_validation_status")


class EvidenceIndex:
    """Read-only query interface over ``evidence_index.json`` (standard library only).

    Results contain source REFERENCES (relative paths, IDs, timestamps), never image data. Use
    :meth:`resolve` to turn a returned path into an absolute path. Cluster IDs are provisional.
    """

    def __init__(self, data: Dict[str, Any], index_path: Path):
        self.data = data
        self.index_path = Path(index_path)
        self.root = self.index_path.parent.parent                       # the directory that contains metadata/
        recs = data["evidence_records"]
        self._records: List[Dict[str, Any]] = recs
        self._by_detection: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._by_frame: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._by_cluster: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            self._by_detection[r["detection_id"]].append(r)
            self._by_frame[r["frame_id"]].append(r)
            if r["cluster_id"] is not None:
                self._by_cluster[r["cluster_id"]].append(r)
        self._clusters = {c["cluster_id"]: c for c in data["clusters"]}
        self._frames = {f["frame_id"]: f for f in data["frames"]}
        self._issues_by_record: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for i in data["validation"]["issues"]:
            if i.get("record_id"):
                self._issues_by_record[i["record_id"]].append(i)
        self._timeline = sorted((r["timestamp_ms"], _det_key(r["detection_id"]), n)
                                for n, r in enumerate(recs) if _is_int(r["timestamp_ms"]))
        self._times = [t[0] for t in self._timeline]

    @classmethod
    def load(cls, path_or_run_dir: Any) -> "EvidenceIndex":
        p = Path(path_or_run_dir)
        if p.is_dir():
            p = p / METADATA_DIRNAME / INDEX_FILENAME
        if not p.is_file():
            raise IndexFormatError(f"evidence index not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IndexFormatError(f"evidence index unreadable: {exc}") from exc
        if not isinstance(data, dict):
            raise IndexFormatError("evidence index root must be a JSON object")
        missing = [k for k in REQUIRED_INDEX_KEYS if k not in data]
        if missing:
            raise IndexFormatError(f"evidence index is missing keys {missing}")
        if data["schema_version"] != SCHEMA_VERSION:
            raise IndexFormatError(f"unsupported evidence index schema_version {data['schema_version']!r}")
        return cls(data, p)

    def resolve(self, relative_path: Optional[str]) -> Optional[Path]:
        """Absolute path for a path stored in the index (None stays None). The file may not exist."""
        if relative_path is None:
            return None
        p = Path(relative_path)
        return p if p.is_absolute() else Path(os.path.normpath(self.root / p))

    @staticmethod
    def _view(rec: Mapping[str, Any]) -> Dict[str, Any]:
        return {k: copy.deepcopy(rec.get(k)) for k in EVIDENCE_VIEW_KEYS}

    def get_observation(self, detection_id: str) -> Optional[Dict[str, Any]]:
        """The full record for a detection (with its validation issues), or None if unknown.

        If a detection ID is duplicated in the sources, the first record is returned and
        ``duplicate_record_ids`` lists the others.
        """
        recs = self._by_detection.get(detection_id)
        if not recs:
            return None
        out = copy.deepcopy(dict(recs[0]))
        out["issues"] = copy.deepcopy(self._issues_by_record.get(recs[0]["record_id"], []))
        if len(recs) > 1:
            out["duplicate_record_ids"] = [r["record_id"] for r in recs[1:]]
        return out

    def get_cluster_evidence(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Everything supporting a provisional cluster (members with crops, frames, timestamps, boxes, video), or None."""
        c = self._clusters.get(cluster_id)
        if c is None:
            return None
        recs = self._by_cluster.get(cluster_id, [])
        return {
            "cluster_id": cluster_id, "provisional": True, "member_count": c["member_count"],
            "first_observed_timestamp_ms": c["first_observed_timestamp_ms"],
            "last_observed_timestamp_ms": c["last_observed_timestamp_ms"],
            "distinct_frame_count": c["distinct_frame_count"], "quality_flags": list(c["quality_flags"]),
            "representative_detection_id": c["representative_detection_id"],
            "missing_member_detection_ids": list(c["missing_member_detection_ids"]),
            "source_video_ids": sorted({r["source_video_id"] for r in recs if r["source_video_id"]}),
            "observations": [self._view(r) for r in recs],
            "note": "first/last are the earliest and latest observation times, not proof of continuous presence",
        }

    def get_observations_in_time_range(self, start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
        """Observations with ``start_ms <= timestamp_ms <= end_ms`` (inclusive), ordered by time then detection ID."""
        if not (_is_int(start_ms) and _is_int(end_ms)):
            raise ValueError("start_ms and end_ms must be integers (milliseconds)")
        if start_ms > end_ms:
            raise ValueError(f"start_ms ({start_ms}) must not be greater than end_ms ({end_ms})")
        lo = bisect.bisect_left(self._times, start_ms)
        hi = bisect.bisect_right(self._times, end_ms)
        return [self._view(self._records[t[2]]) for t in self._timeline[lo:hi]]

    def get_observations_by_frame(self, frame_id: str) -> List[Dict[str, Any]]:
        """All observations in one frame (empty list for a frame with none, or an unknown frame)."""
        return [self._view(r) for r in self._by_frame.get(frame_id, [])]

    def get_unassigned_observations(self, embedded_only: bool = False) -> List[Dict[str, Any]]:
        """Observations with no cluster. By default includes ones that could not be embedded;
        ``embedded_only=True`` returns just the noise points (embedded but not clustered)."""
        keep = ("unassigned",) if embedded_only else ("unassigned", "not_embedded", "unknown")
        return [self._view(r) for r in self._records if r["cluster_id"] is None and r["cluster_membership_status"] in keep]

    def list_clusters(self) -> List[Dict[str, Any]]:
        return [{k: copy.deepcopy(c[k]) for k in ("cluster_id", "member_count", "first_observed_timestamp_ms",
                                                   "last_observed_timestamp_ms", "distinct_frame_count", "quality_flags")}
                for c in self.data["clusters"]]

    def get_frame(self, frame_id: str) -> Optional[Dict[str, Any]]:
        f = self._frames.get(frame_id)
        return copy.deepcopy(f) if f else None

    def trace(self, detection_id: str) -> Optional[Dict[str, Any]]:
        """The chain from one observation back to its source: cluster -> crop -> processed frame -> original frame -> video."""
        rec = self.get_observation(detection_id)
        if rec is None:
            return None
        frame = self._frames.get(rec["frame_id"], {})
        return {
            "detection_id": detection_id, "cluster_id": rec["cluster_id"],
            "cluster_membership_status": rec["cluster_membership_status"],
            "face_crop": rec["face_crop_path"], "bbox_xyxy": rec["bbox_xyxy"],
            "bbox_xyxy_original_frame": rec.get("bbox_xyxy_original_frame"),
            "processed_frame": rec["processed_image_path"], "original_frame": rec["original_frame_path"],
            "frame_id": rec["frame_id"], "source_frame_index": rec["source_frame_index"], "timestamp_ms": rec["timestamp_ms"],
            "source_video_id": rec["source_video_id"], "source_video_path": rec["source_video_path"],
            "embedding": {"path": rec["embedding_path"], "index": rec["embedding_index"], "status": rec["embedding_status"]},
            "detection_confidence": rec["detection_confidence"],
            "frame_detection_ids": list(frame.get("detection_ids", [])),
            "evidence_validation_status": rec["evidence_validation_status"], "issues": rec["issues"],
            "provisional_notice": PROVISIONAL_NOTICE,
        }


# ------------------------------------------------------------------ verification
def verify_index(output_root: Any) -> List[str]:
    """Check a built index: self-consistency, counts recomputed from the records, stale sources, missing files."""
    root = Path(output_root)
    try:
        idx = EvidenceIndex.load(root)
    except EvidenceIndexError as exc:
        return [str(exc)]
    problems: List[str] = []
    data = idx.data
    recs = data["evidence_records"]
    for n, r in enumerate(recs):
        missing = [k for k in REQUIRED_RECORD_KEYS if k not in r]
        if missing:
            problems.append(f"record #{n}: missing keys {missing}")
    if problems:
        return problems
    ids = [r["record_id"] for r in recs]
    if len(set(ids)) != len(ids):
        problems.append("record_id values are not unique")
    rc = data["record_counts"]
    if rc.get("evidence_records") != len(recs):
        problems.append(f"record_counts.evidence_records {rc.get('evidence_records')} != {len(recs)}")
    if rc.get("frames") != len(data["frames"]) or rc.get("clusters") != len(data["clusters"]):
        problems.append("record_counts frames/clusters do not match the tables")
    try:
        stored = json.loads((idx.root / METADATA_DIRNAME / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        dvc = stored.get("declared_vs_computed", {})
        fresh = _make_summary(data, dvc.get("declared_in_source_manifests", {}), dvc.get("mismatches", []))
        for key in ("total_frames", "frames_with_detections", "total_detections", "total_evidence_records",
                    "embedded_detections", "clustered_detections", "unassigned_detections", "not_embedded_detections",
                    "cluster_count", "clusters", "embedding_status_counts", "failed_or_missing_evidence_references",
                    "evidence_validation", "indexing_status"):
            if stored.get(key) != fresh.get(key):
                problems.append(f"evidence_summary.json field '{key}' does not match the counts recomputed from the records")
    except (OSError, ValueError) as exc:
        problems.append(f"evidence_summary.json unreadable: {exc}")
    for c in data["clusters"]:
        members = [r for r in recs if r["cluster_id"] == c["cluster_id"]]
        ts = [r["timestamp_ms"] for r in members]
        if c["member_count"] != len(members) or c["member_detection_ids"] != [r["detection_id"] for r in members]:
            problems.append(f"cluster {c['cluster_id']}: members do not match the records")
        elif members and (c["first_observed_timestamp_ms"], c["last_observed_timestamp_ms"]) != (min(ts), max(ts)):
            problems.append(f"cluster {c['cluster_id']}: first/last timestamps do not match the records")
    for name, ref in data["source_manifests"].items():
        p = idx.resolve(ref["path"])
        try:
            if _sha256_bytes(p.read_bytes()) != ref["sha256"]:
                problems.append(f"{name} has CHANGED since the index was built (stale index): rebuild it")
        except OSError:
            problems.append(f"{name} no longer exists at {ref['path']}")
    seen: Dict[str, bool] = {}
    for r in recs:
        for key in ("face_crop_path", "processed_image_path", "original_frame_path", "embedding_path"):
            rel = r.get(key)
            if rel and rel not in seen:
                seen[rel] = idx.resolve(rel).is_file()
            if rel and not seen[rel] and r["evidence_validation_status"] != "invalid":
                problems.append(f"{r['detection_id']}: {key} {rel} no longer exists")
    return problems


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evidence_indexing.py",
        description="TRACE-AI Module 5: build and query the evidence index that joins the outputs of Modules 1-4.",
        epilog="Exit codes: build 0 complete / 3 partial / 1 failed / 2 invalid arguments; queries 0 found / 1 not found.")
    p.add_argument("--run-dir", help="shared run directory (e.g. outputs/demo) holding metadata/*.json from Modules 1-4")
    p.add_argument("--frame-manifest")
    p.add_argument("--preprocessing-manifest")
    p.add_argument("--detection-manifest")
    p.add_argument("--clustering-manifest")
    p.add_argument("--output-dir", help="index root (default: the run dir)")
    p.add_argument("--existing", default="fail", choices=list(EXISTING_POLICIES))
    p.add_argument("--no-csv", action="store_true", help="do not write evidence_index.csv")
    p.add_argument("--no-crop-check", action="store_true", help="do not decode crops to compare their size")
    q = p.add_argument_group("queries (read the existing index; nothing is rebuilt)")
    q.add_argument("--cluster", metavar="U01", help="all evidence for a provisional cluster")
    q.add_argument("--observation", metavar="DET_000000", help="one detection's full record")
    q.add_argument("--trace", metavar="DET_000000", help="chain from a detection back to crop, frames and video")
    q.add_argument("--time-range", nargs=2, type=int, metavar=("START_MS", "END_MS"), help="observations in [start, end] ms")
    q.add_argument("--frame", metavar="FRAME_000000", help="observations in one frame")
    q.add_argument("--unassigned", action="store_true", help="observations with no cluster")
    q.add_argument("--embedded-only", action="store_true", help="with --unassigned: only embedded (noise) observations")
    q.add_argument("--list-clusters", action="store_true")
    q.add_argument("--summary", action="store_true", help="print evidence_summary.json")
    q.add_argument("--verify", action="store_true", help="check the index (recomputed counts, stale sources, files)")
    q.add_argument("--index", help="path to evidence_index.json (default: <run-dir or output-dir>/metadata/evidence_index.json)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    query = any([args.cluster, args.observation, args.trace, args.time_range, args.frame, args.unassigned,
                 args.list_clusters, args.summary, args.verify])

    def emit(obj: Any) -> None:
        print(json.dumps(obj, indent=2))

    if query:
        location = args.index or args.output_dir or args.run_dir
        if not location:
            parser.error("give --run-dir (or --output-dir / --index) to locate the evidence index")
        if args.index:                                    # a file path: its root is two levels up (…/metadata/file)
            location = str(Path(args.index).parent.parent)
        try:
            if args.verify:
                problems = verify_index(location)
                emit({"verified": not problems, "problems": problems})
                return 1 if problems else 0
            idx = EvidenceIndex.load(location)
            if args.summary:
                emit(json.loads((idx.root / METADATA_DIRNAME / SUMMARY_FILENAME).read_text(encoding="utf-8")))
                return 0
            if args.list_clusters:
                emit({"clusters": idx.list_clusters(), "provisional_notice": PROVISIONAL_NOTICE})
                return 0
            if args.cluster:
                result: Any = idx.get_cluster_evidence(args.cluster)
            elif args.observation:
                result = idx.get_observation(args.observation)
            elif args.trace:
                result = idx.trace(args.trace)
            elif args.time_range:
                result = {"start_ms": args.time_range[0], "end_ms": args.time_range[1],
                          "observations": idx.get_observations_in_time_range(*args.time_range)}
            elif args.frame:
                result = {"frame_id": args.frame, "frame": idx.get_frame(args.frame),
                          "observations": idx.get_observations_by_frame(args.frame)}
            else:
                result = {"observations": idx.get_unassigned_observations(embedded_only=args.embedded_only)}
            if result is None:
                emit({"found": False, "error": "not found in the evidence index"})
                return 1
            emit(result)
            return 0
        except ValueError as exc:
            emit({"error": str(exc)})
            return 2
        except (EvidenceIndexError, OSError) as exc:
            emit({"error": str(exc), "error_type": type(exc).__name__})
            return 1

    if not args.run_dir:
        parser.error("--run-dir is required to build the index")
    result_obj = build_evidence_index(EvidenceIndexConfig(
        run_dir=args.run_dir, frame_manifest_path=args.frame_manifest, preprocessing_manifest_path=args.preprocessing_manifest,
        detection_manifest_path=args.detection_manifest, clustering_manifest_path=args.clustering_manifest,
        output_dir=args.output_dir, existing_outputs=args.existing, write_csv=not args.no_csv,
        verify_crop_dimensions=not args.no_crop_check))
    emit(result_obj.to_dict())
    if result_obj.status == "complete":
        return 0
    if result_obj.status == "partial":
        return 3
    return 2 if result_obj.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
