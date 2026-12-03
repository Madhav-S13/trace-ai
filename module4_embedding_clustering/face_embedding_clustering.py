"""TRACE-AI Module 4: face embedding and unknown-face clustering.

Consumes Module 3's ``detection_manifest.json`` and the face crops it lists. For every valid crop it
computes a pretrained face embedding (SFace via OpenCV), L2-normalises it, and groups similar
observations with DBSCAN on cosine distance. Groups get provisional anonymous IDs (U01, U02, ...);
faces that do not fit a group stay unassigned (``cluster_id`` null).

A cluster is a group of VISUALLY SIMILAR face observations. It is not a verified person, never
carries a real-world identity, and IDs are only meaningful inside one run. This module does not
re-detect faces, correlate events, track people, or merge anything based on timestamps.
"""
from __future__ import annotations

import abc
import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import math
import numbers
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import product
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    "EmbeddingClusteringConfig", "ClusteringResult", "generate_embeddings_and_cluster", "verify_run",
    "make_contact_sheet", "check_model", "evaluate_labels", "load_labels_csv", "sweep_parameters",
    "write_labels_template", "join_observations", "cluster_observations", "cosine_similarity_matrix",
    "l2_normalize", "FaceEmbedder", "EmbeddingOutput", "SFaceEmbedder", "create_embedder",
    "EMBEDDER_REGISTRY", "main", "EmbeddingClusteringError", "ConfigError", "ManifestError",
    "EmbedderError", "OutputExistsError", "EvaluationError",
]

SCHEMA_VERSION = "1.0"
SUPPORTED_SOURCE_SCHEMA_VERSIONS = ("1.0",)
MODULE_NAME = "face_embedding_clustering"

EMBEDDINGS_DIRNAME = "embeddings"
CLUSTERS_DIRNAME = "clusters"
METADATA_DIRNAME = "metadata"
SOURCE_MANIFEST_FILENAME = "detection_manifest.json"
MANIFEST_FILENAME = "clustering_manifest.json"
EMBEDDINGS_FILENAME = "embeddings.npy"          # L2-normalised, float32, (n_valid, D); used for clustering
RAW_EMBEDDINGS_FILENAME = "embeddings_raw.npy"  # model output before normalisation, same shape
CONTACT_SHEET_FILENAME = "contact_sheet.jpg"
LABELS_TEMPLATE_FILENAME = "labels_template.csv"

DEFAULT_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
MODEL_ENV_VAR = "TRACE_AI_SFACE_MODEL"
SFACE_INPUT_SIZE = 112
SFACE_DIMENSION = 128
MODEL_HELP = (
    "Download face_recognition_sface_2021dec.onnx (full-precision file, about 38.7 MB) from the Hugging Face repo "
    "opencv/face_recognition_sface (also in the OpenCV Zoo, models/face_recognition_sface) and pass it with --model, "
    f"set {MODEL_ENV_VAR}, or place it in this module's models/ folder. It is never downloaded automatically.")

IMREAD_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
EXISTING_POLICIES = ("fail", "overwrite")
ID_ASSIGNMENT_RULE = ("clusters that pass the evidence rules are sorted by (earliest member timestamp_ms, "
                      "smallest member detection number) and numbered U01, U02, ...; width is max(2, digits of count)")
MIN_NORM = 1e-8
MAX_PAIRWISE_MEMBERS = 1500

logger = logging.getLogger("trace_ai.face_embedding_clustering")


# --------------------------------------------------------------------------- errors
class EmbeddingClusteringError(Exception):
    """Base class for expected, reportable failures."""


class ConfigError(EmbeddingClusteringError):
    """Invalid configuration or arguments."""


class ManifestError(EmbeddingClusteringError):
    """The input detection manifest is missing or violates the contract."""


class EmbedderError(EmbeddingClusteringError):
    """The embedding model could not be initialised."""


class OutputExistsError(EmbeddingClusteringError):
    """Output already exists and the policy is 'fail'."""


class EvaluationError(EmbeddingClusteringError):
    """Labels or saved data needed for evaluation/sweeps are missing or invalid."""


# ------------------------------------------------------------------- configuration
def _int_in(name: str, v: Any, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not lo <= int(v) <= hi:
        raise ConfigError(f"{name} must be an integer in {lo}..{hi}, got {v!r}")
    return int(v)


def _real_in(name: str, v: Any, lo: float, hi: float, lo_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
        raise ConfigError(f"{name} must be a finite number, got {v!r}")
    v = float(v)
    if (v <= lo if lo_open else v < lo) or v > hi:
        raise ConfigError(f"{name} must be in {'(' if lo_open else '['}{lo}, {hi}], got {v!r}")
    return v


@dataclass
class EmbeddingClusteringConfig:
    """Settings for embedding and clustering. Cluster parameters are UNCALIBRATED defaults."""
    embedder: str = "sface"
    model_path: Optional[Any] = None           # else $TRACE_AI_SFACE_MODEL, else models/<default file>
    device: str = "cpu"                        # "cpu" or "cuda" (needs a CUDA-enabled OpenCV build)
    min_crop_size: int = 40                    # px, shorter side of the crop; smaller crops are skipped (kept in manifest)
    similarity_metric: str = "cosine"
    clustering_algorithm: str = "dbscan"
    eps: float = 0.5                           # cosine DISTANCE (1 - similarity): 0.5 means similarity >= 0.5
    min_samples: int = 2                       # DBSCAN min_samples (includes the point itself)
    min_cluster_size: int = 2                  # evidence rule: members needed for a valid cluster
    min_distinct_frames: int = 2               # evidence rule: distinct frames needed ("recurring" observation)
    random_seed: int = 0                       # recorded for reproducibility; DBSCAN itself is deterministic
    make_contact_sheet: bool = True
    sheet_max_clusters: int = 40
    sheet_per_cluster: int = 10
    existing_outputs: str = "fail"             # "fail" | "overwrite"

    def validated(self) -> "EmbeddingClusteringConfig":
        if not isinstance(self.embedder, str) or self.embedder.lower() not in EMBEDDER_REGISTRY:
            raise ConfigError(f"unknown embedder {self.embedder!r}; available: {sorted(EMBEDDER_REGISTRY)}")
        if self.device not in ("cpu", "cuda"):
            raise ConfigError(f"device must be 'cpu' or 'cuda', got {self.device!r}")
        if self.similarity_metric != "cosine":
            raise ConfigError(f"similarity_metric must be 'cosine', got {self.similarity_metric!r}")
        if self.clustering_algorithm != "dbscan":
            raise ConfigError(f"clustering_algorithm must be 'dbscan', got {self.clustering_algorithm!r}")
        if self.existing_outputs not in EXISTING_POLICIES:
            raise ConfigError(f"existing_outputs must be one of {EXISTING_POLICIES}, got {self.existing_outputs!r}")
        if not isinstance(self.make_contact_sheet, bool):
            raise ConfigError(f"make_contact_sheet must be a bool, got {self.make_contact_sheet!r}")
        return dataclasses.replace(
            self, embedder=self.embedder.lower(),
            min_crop_size=_int_in("min_crop_size", self.min_crop_size, 0, 10000),
            eps=_real_in("eps", self.eps, 0.0, 2.0, lo_open=True),
            min_samples=_int_in("min_samples", self.min_samples, 1, 100000),
            min_cluster_size=_int_in("min_cluster_size", self.min_cluster_size, 1, 1000000),
            min_distinct_frames=_int_in("min_distinct_frames", self.min_distinct_frames, 1, 1000000),
            random_seed=_int_in("random_seed", self.random_seed, 0, 2**31 - 1),
            sheet_max_clusters=_int_in("sheet_max_clusters", self.sheet_max_clusters, 1, 1000),
            sheet_per_cluster=_int_in("sheet_per_cluster", self.sheet_per_cluster, 1, 100))

    def clustering_parameters(self) -> Dict[str, Any]:
        return {
            "eps": self.eps,
            "eps_meaning": "cosine distance = 1 - cosine similarity; eps 0.5 links faces with similarity >= 0.5",
            "min_samples": self.min_samples,
            "metric": "cosine",
            "implementation": "sklearn.cluster.DBSCAN(metric='cosine', algorithm='brute')",
            "min_cluster_size": self.min_cluster_size,
            "min_distinct_frames": self.min_distinct_frames,
            "min_crop_size": self.min_crop_size,
            "random_seed": self.random_seed,
            "deterministic_note": "DBSCAN has no random component; border points depend on input order, which is "
                                  "fixed (detection manifest order)",
            "calibration": "defaults are NOT calibrated on any footage; tune with --sweep / --evaluate",
        }


@dataclass
class ClusteringResult:
    status: str                              # "complete" | "partial" | "failed"
    run_id: Optional[str] = None
    output_root: Optional[Path] = None
    manifest_path: Optional[Path] = None
    embeddings_path: Optional[Path] = None
    contact_sheet_path: Optional[Path] = None
    input_detection_count: int = 0
    valid_embedding_count: int = 0
    failed_embedding_count: int = 0
    skipped_embedding_count: int = 0
    cluster_count: int = 0
    noise_observation_count: int = 0
    duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    error_type: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status in ("complete", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("output_root", "manifest_path", "embeddings_path", "contact_sheet_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


# ------------------------------------------------------------------ small helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relpath_posix(target: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:
        return Path(target).as_posix()


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _missing_dirs(path: Path) -> List[Path]:
    missing: List[Path] = []
    p = path
    while not p.exists() and p != p.parent:
        missing.append(p)
        p = p.parent
    return list(reversed(missing))


def _decode(raw: bytes) -> Optional[np.ndarray]:
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), IMREAD_FLAGS)
    return img if isinstance(img, np.ndarray) and img.size else None


def _remove_files(paths: Sequence[Path]) -> None:
    for p in paths:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("could not remove %s: %s", p, exc)


def _safe_join(base: Path, rel: str) -> Optional[Path]:
    norm = str(rel).replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or re.match(r"^[A-Za-z]:", norm) or ".." in p.parts:
        return None
    return base.joinpath(*p.parts)


def _locate(root: Path, rel_or_abs: str) -> Path:
    """Locate a source recorded by this module (trusted; may contain '..' when output_dir != run_dir)."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else root / p


def _det_key(detection_id: str) -> Tuple[int, str]:
    """Sort key: numeric suffix of 'DET_000012' (then the string), non-numeric ids last."""
    m = re.search(r"(\d+)$", detection_id)
    return (int(m.group(1)), detection_id) if m else (10 ** 18, detection_id)


def _owned_outputs(root: Path) -> List[Path]:
    paths = [root / EMBEDDINGS_DIRNAME / EMBEDDINGS_FILENAME, root / EMBEDDINGS_DIRNAME / RAW_EMBEDDINGS_FILENAME,
             root / CLUSTERS_DIRNAME / CONTACT_SHEET_FILENAME, root / METADATA_DIRNAME / MANIFEST_FILENAME]
    return [p for p in paths if p.exists()]


# ------------------------------------------------------- similarity and clustering
def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (float64 result). Zero rows raise ValueError."""
    a = np.asarray(x, dtype=np.float64)
    single = a.ndim == 1
    a = np.atleast_2d(a)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms < MIN_NORM):
        raise ValueError("cannot normalise a zero or non-finite vector")
    out = a / norms
    return out[0] if single else out


def cosine_similarity_matrix(x: np.ndarray) -> np.ndarray:
    """Cosine similarity of L2-normalised rows (dot product), clipped to [-1, 1]."""
    a = np.asarray(x, dtype=np.float64)
    return np.clip(a @ a.T, -1.0, 1.0)


def run_dbscan(x: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN on cosine distance. Returns raw labels (-1 = noise). Labels are NOT stable IDs."""
    from sklearn.cluster import DBSCAN
    if len(x) == 0:
        return np.zeros(0, dtype=int)
    return DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="cosine", algorithm="brute",
                  n_jobs=1).fit_predict(np.asarray(x, dtype=np.float64))


def finalize_clusters(raw_labels: Sequence[int], timestamps: Sequence[int], frame_ids: Sequence[str],
                      det_ids: Sequence[str], min_cluster_size: int, min_distinct_frames: int
                      ) -> Tuple[List[Optional[str]], List[Optional[str]], List[dict]]:
    """Apply evidence rules, then assign U01.. IDs deterministically (see ID_ASSIGNMENT_RULE).

    Returns (final cluster ids, noise reasons, dissolved cluster summaries), all aligned with the inputs.
    """
    groups: Dict[int, List[int]] = defaultdict(list)
    for i, lab in enumerate(raw_labels):
        if lab >= 0:
            groups[int(lab)].append(i)
    kept: List[List[int]] = []
    dissolved: List[dict] = []
    reasons: List[Optional[str]] = ["no_dense_neighbourhood" if lab < 0 else None for lab in raw_labels]
    for idxs in groups.values():
        distinct = len({frame_ids[i] for i in idxs})
        reason = None
        if len(idxs) < min_cluster_size:
            reason = "dissolved_below_min_cluster_size"
        elif distinct < min_distinct_frames:
            reason = "dissolved_below_min_distinct_frames"
        if reason:
            dissolved.append({"reason": reason, "member_detection_ids": sorted((det_ids[i] for i in idxs), key=_det_key),
                              "distinct_frames": distinct})
            for i in idxs:
                reasons[i] = reason
        else:
            kept.append(idxs)
    kept.sort(key=lambda idxs: (min(timestamps[i] for i in idxs), min(_det_key(det_ids[i]) for i in idxs)))
    dissolved.sort(key=lambda d: _det_key(d["member_detection_ids"][0]))
    width = max(2, len(str(len(kept))))
    final: List[Optional[str]] = [None] * len(raw_labels)
    for k, idxs in enumerate(kept, start=1):
        cid = f"U{k:0{width}d}"
        for i in idxs:
            final[i] = cid
    return final, reasons, dissolved


def cluster_observations(x: np.ndarray, timestamps: Sequence[int], frame_ids: Sequence[str], det_ids: Sequence[str],
                         eps: float, min_samples: int, min_cluster_size: int, min_distinct_frames: int
                         ) -> Tuple[List[Optional[str]], List[Optional[str]], List[dict]]:
    """DBSCAN + evidence rules + deterministic ID assignment on already-normalised embeddings."""
    raw = run_dbscan(x, eps, min_samples)
    return finalize_clusters(raw.tolist(), timestamps, frame_ids, det_ids, min_cluster_size, min_distinct_frames)


def _cluster_stats(members: List[int], x: np.ndarray, frame_ids: Sequence[str], det_ids: Sequence[str]) -> dict:
    xm = np.asarray(x[members], dtype=np.float64)
    centroid = xm.mean(axis=0)
    cn = np.linalg.norm(centroid)
    centroid = centroid / cn if cn > MIN_NORM else centroid
    sims = np.clip(xm @ centroid, -1.0, 1.0)
    best = max(range(len(members)), key=lambda k: (round(float(sims[k]), 9), -_det_key(det_ids[members[k]])[0]))
    pair_mean = pair_min = None
    if 2 <= len(members) <= MAX_PAIRWISE_MEMBERS:
        s = cosine_similarity_matrix(xm)
        off = s[~np.eye(len(members), dtype=bool)]
        pair_mean, pair_min = float(off.mean()), float(off.min())
    per_frame: Dict[str, int] = defaultdict(int)
    for i in members:
        per_frame[frame_ids[i]] += 1
    conflicts = sum(1 for c in per_frame.values() if c > 1)
    return {"sims": sims, "representative": det_ids[members[best]], "pair_mean": pair_mean, "pair_min": pair_min,
            "distinct_frames": len(per_frame), "same_frame_conflicts": conflicts}


# ----------------------------------------------------------- embedder interface
@dataclass(frozen=True)
class EmbeddingOutput:
    vector: np.ndarray
    alignment: str          # "landmarks_5pt" | "resize_only" | other adapter-specific label


class FaceEmbedder(abc.ABC):
    """Replaceable embedding-model interface."""
    name: str = "abstract"

    @property
    @abc.abstractmethod
    def version(self) -> str: ...

    @property
    @abc.abstractmethod
    def dimension(self) -> int: ...

    @abc.abstractmethod
    def describe(self) -> Dict[str, Any]:
        """Model identity and preprocessing description, recorded in the manifest."""

    @abc.abstractmethod
    def embed(self, crop_bgr: np.ndarray, landmarks_xy: Optional[Sequence[Sequence[float]]] = None) -> EmbeddingOutput:
        """Embed one BGR crop. ``landmarks_xy`` (5 points, crop pixel coordinates) is optional."""

    def close(self) -> None:
        pass


class SFaceEmbedder(FaceEmbedder):
    """SFace through ``cv2.FaceRecognizerSF`` (OpenCV Zoo, Apache-2.0, 128-d, MobileFaceNet + SFace loss).

    With the 5 YuNet landmarks the crop is aligned by OpenCV's own ``alignCrop`` (112x112, the model's
    documented input). Without landmarks the crop is only resized (less accurate; recorded per observation).
    OpenCV performs the model's input preprocessing inside ``feature``; no extra scaling is applied here.
    """
    name = "SFace"

    def __init__(self, model_path: Any, device: str = "cpu"):
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise EmbedderError(f"this OpenCV ({cv2.__version__}) has no FaceRecognizerSF; install opencv-python>=4.8")
        path = Path(model_path)
        if not path.is_file():
            raise EmbedderError(f"SFace model file not found: {path}. {MODEL_HELP}")
        raw = path.read_bytes()
        if raw.startswith(b"version https://git-lfs") or len(raw) < 1024:
            raise EmbedderError(f"{path} is not a valid model ({len(raw)} bytes; a Git LFS pointer or failed "
                                f"download?). Download the actual .onnx file. {MODEL_HELP}")
        if device == "cuda":
            try:
                n_cuda = cv2.cuda.getCudaEnabledDeviceCount()
            except Exception:
                n_cuda = 0
            if n_cuda <= 0:
                raise EmbedderError("device 'cuda' requested but this OpenCV build has no CUDA device support; "
                                    "use device 'cpu' (no silent fallback is performed)")
            backend, target = cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA
        else:
            backend, target = cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        self._info = {
            "model_file": path.name, "model_sha256": _sha256_bytes(raw), "model_size_bytes": len(raw),
            "model_source": "OpenCV Zoo face_recognition_sface (Apache-2.0)", "device": device,
            "input": f"{SFACE_INPUT_SIZE}x{SFACE_INPUT_SIZE} BGR; 5-landmark alignCrop when landmarks exist, "
                     "else resize-only",
        }
        self._version = f"{path.stem}; OpenCV {cv2.__version__}"
        try:
            self._rec = cv2.FaceRecognizerSF.create(str(path), "", backend, target)
        except cv2.error as exc:
            raise EmbedderError(f"OpenCV could not load the SFace model {path.name}: {exc}. "
                                f"Check the file is the real full-precision .onnx and OpenCV is 4.x. {MODEL_HELP}") from exc

    @property
    def version(self) -> str:
        return self._version

    @property
    def dimension(self) -> int:
        return SFACE_DIMENSION

    def describe(self) -> Dict[str, Any]:
        return dict(self._info)

    def embed(self, crop_bgr: np.ndarray, landmarks_xy: Optional[Sequence[Sequence[float]]] = None) -> EmbeddingOutput:
        h, w = crop_bgr.shape[:2]
        aligned, alignment = None, "resize_only"
        if landmarks_xy is not None:
            pts = np.asarray(landmarks_xy, dtype=np.float32).reshape(-1)
            if pts.size == 10 and np.isfinite(pts).all():
                face_row = np.concatenate([np.array([0, 0, w, h], dtype=np.float32), pts,
                                           np.array([1.0], dtype=np.float32)]).astype(np.float32)
                aligned = self._rec.alignCrop(crop_bgr, face_row)
                alignment = "landmarks_5pt"
        if aligned is None:
            interp = cv2.INTER_AREA if max(h, w) > SFACE_INPUT_SIZE else cv2.INTER_LINEAR
            aligned = cv2.resize(crop_bgr, (SFACE_INPUT_SIZE, SFACE_INPUT_SIZE), interpolation=interp)
        feat = self._rec.feature(aligned)
        return EmbeddingOutput(np.asarray(feat, dtype=np.float32).reshape(-1), alignment)


EMBEDDER_REGISTRY: Dict[str, Any] = {"sface": SFaceEmbedder}


def _resolve_model_path(cfg: EmbeddingClusteringConfig) -> Path:
    if cfg.model_path is not None and str(cfg.model_path).strip():
        return Path(cfg.model_path)
    if os.environ.get(MODEL_ENV_VAR):
        return Path(os.environ[MODEL_ENV_VAR])
    return Path(__file__).resolve().parent / "models" / DEFAULT_MODEL_FILENAME


def create_embedder(cfg: EmbeddingClusteringConfig) -> FaceEmbedder:
    cls = EMBEDDER_REGISTRY[cfg.embedder]
    if cls is SFaceEmbedder:
        return SFaceEmbedder(_resolve_model_path(cfg), cfg.device)
    return cls(cfg)


# ---------------------------------------------------------- input manifest loading
def _load_detection_manifest(path: Path) -> Tuple[dict, List[dict], int]:
    """Validate Module 3's manifest and flatten it to observations (manifest order).

    Returns (manifest, observations, number of unusable (failed/skipped) frames).
    """
    if not path.is_file():
        raise ManifestError(f"detection manifest not found: {path}")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"detection manifest unreadable or not valid JSON: {exc}") from exc
    if not isinstance(m, dict):
        raise ManifestError("detection manifest root must be a JSON object")
    for key in ("schema_version", "run_id", "processing_status", "frames"):
        if key not in m:
            raise ManifestError(f"detection manifest is missing required key '{key}'")
    if m["schema_version"] not in SUPPORTED_SOURCE_SCHEMA_VERSIONS:
        raise ManifestError(f"unsupported detection manifest schema_version {m['schema_version']!r}; "
                            f"supported: {SUPPORTED_SOURCE_SCHEMA_VERSIONS}")
    if m["processing_status"] not in ("complete", "partial"):
        raise ManifestError(f"detection manifest processing_status {m['processing_status']!r} is not usable "
                            "(Module 3 processed no frame)")
    if not isinstance(m["run_id"], str) or not m["run_id"]:
        raise ManifestError("detection manifest run_id must be a non-empty string")
    if not isinstance(m["frames"], list):
        raise ManifestError("detection manifest frames must be a list")
    observations: List[dict] = []
    seen, frame_ids, unusable = set(), set(), 0
    for i, fr in enumerate(m["frames"]):
        if not isinstance(fr, dict):
            raise ManifestError(f"frames[{i}] is not an object")
        for key in ("frame_id", "source_frame_index", "timestamp_ms", "status", "detections"):
            if key not in fr:
                raise ManifestError(f"frames[{i}] is missing required key '{key}'")
        if not isinstance(fr["frame_id"], str) or not fr["frame_id"]:
            raise ManifestError(f"frames[{i}].frame_id must be a non-empty string")
        if fr["frame_id"] in frame_ids:
            raise ManifestError(f"duplicate frame_id {fr['frame_id']}")
        frame_ids.add(fr["frame_id"])
        if not _is_int(fr["source_frame_index"]) or fr["source_frame_index"] < 0:
            raise ManifestError(f"frames[{i}].source_frame_index must be an integer >= 0")
        if not _is_int(fr["timestamp_ms"]) or fr["timestamp_ms"] < 0:
            raise ManifestError(f"frames[{i}].timestamp_ms must be an integer >= 0")
        if fr["status"] not in ("success", "failed", "skipped"):
            raise ManifestError(f"frames[{i}].status must be success/failed/skipped, got {fr['status']!r}")
        if not isinstance(fr["detections"], list):
            raise ManifestError(f"frames[{i}].detections must be a list")
        if fr["status"] != "success":
            unusable += 1
            continue
        for j, det in enumerate(fr["detections"]):
            where = f"frames[{i}].detections[{j}]"
            if not isinstance(det, dict):
                raise ManifestError(f"{where} is not an object")
            for key in ("detection_id", "face_crop_path", "bbox_xyxy", "confidence"):
                if key not in det:
                    raise ManifestError(f"{where} is missing required key '{key}'")
            did = det["detection_id"]
            if not isinstance(did, str) or not did:
                raise ManifestError(f"{where}.detection_id must be a non-empty string")
            if did in seen:
                raise ManifestError(f"duplicate detection_id {did}")
            seen.add(did)
            if not isinstance(det["face_crop_path"], str) or not det["face_crop_path"].strip():
                raise ManifestError(f"{where}.face_crop_path must be a non-empty string")
            box = det["bbox_xyxy"]
            if not (isinstance(box, list) and len(box) == 4 and all(_is_int(v) for v in box)):
                raise ManifestError(f"{where}.bbox_xyxy must be four integers")
            conf = det["confidence"]
            if isinstance(conf, bool) or not isinstance(conf, numbers.Real) or not 0.0 <= conf <= 1.0:
                raise ManifestError(f"{where}.confidence must be a number in [0, 1]")
            observations.append({
                "detection_id": did, "frame_id": fr["frame_id"], "source_frame_index": fr["source_frame_index"],
                "timestamp_ms": fr["timestamp_ms"], "processed_image_path": fr.get("processed_image_path"),
                "face_crop_path": det["face_crop_path"], "bbox_xyxy": box, "confidence": float(conf),
                "crop_bbox_xyxy": det.get("crop_bbox_xyxy"), "landmarks_xy": det.get("landmarks_xy"),
                "crop_width": det.get("crop_width"), "crop_height": det.get("crop_height"),
            })
    return m, observations, unusable


def _landmarks_in_crop(obs: dict) -> Optional[List[List[float]]]:
    """Shift Module 3's processed-image landmarks into crop coordinates (None if unavailable/invalid)."""
    lm, cb = obs.get("landmarks_xy"), obs.get("crop_bbox_xyxy")
    if not lm or not cb or len(cb) != 4 or not all(_is_int(v) for v in cb):
        return None
    try:
        pts = [[float(x) - cb[0], float(y) - cb[1]] for x, y in lm]
    except (TypeError, ValueError):
        return None
    if len(pts) != 5 or not all(math.isfinite(v) for p in pts for v in p):
        return None
    return pts


def _embed_observation(obs: dict, run_dir: Path, embedder: FaceEmbedder, cfg: EmbeddingClusteringConfig
                       ) -> Tuple[str, Optional[np.ndarray], Optional[str], Optional[str], Optional[Tuple[int, int]], List[str]]:
    """Return (status, raw vector, alignment, error, (crop_w, crop_h), warnings)."""
    warns: List[str] = []
    path = _safe_join(run_dir, obs["face_crop_path"])
    if path is None:
        return "failed", None, None, f"unsafe face_crop_path (must be relative): {obs['face_crop_path']}", None, warns
    try:
        path.resolve().relative_to(run_dir.resolve())
    except ValueError:
        return "failed", None, None, f"face_crop_path resolves outside the run directory: {obs['face_crop_path']}", None, warns
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "failed", None, None, f"face crop not found: {obs['face_crop_path']}", None, warns
    except OSError as exc:
        return "failed", None, None, f"could not read face crop: {exc}", None, warns
    crop = _decode(raw)
    if crop is None:
        return "failed", None, None, "face crop is empty or could not be decoded", None, warns
    h, w = crop.shape[:2]
    dims = (int(w), int(h))
    declared = (obs.get("crop_width"), obs.get("crop_height"))
    if all(_is_int(v) for v in declared) and declared != dims:
        warns.append(f"crop size {w}x{h} differs from manifest {declared[0]}x{declared[1]}")
    if min(w, h) < cfg.min_crop_size:
        return "skipped", None, None, f"crop {w}x{h} is smaller than min_crop_size {cfg.min_crop_size}", dims, warns
    try:
        out = embedder.embed(crop, _landmarks_in_crop(obs))
        vec = np.asarray(out.vector, dtype=np.float64).reshape(-1)
    except Exception as exc:
        logger.debug("embedder exception", exc_info=True)
        return "failed", None, None, f"embedding error: {exc}", dims, warns
    if vec.size != embedder.dimension:
        return "failed", None, None, f"embedding has {vec.size} values, expected {embedder.dimension}", dims, warns
    if not np.all(np.isfinite(vec)):
        return "failed", None, None, "embedding contains non-finite values", dims, warns
    if float(np.linalg.norm(vec)) < MIN_NORM:
        return "failed", None, None, "embedding has (near) zero length and cannot be normalised", dims, warns
    return "success", vec, out.alignment, None, dims, warns


# ------------------------------------------------------------------- main entry
def generate_embeddings_and_cluster(run_dir: Any, detection_manifest_path: Any = None, output_dir: Any = None,
                                    config: Any = None, embedder: Optional[FaceEmbedder] = None) -> ClusteringResult:
    """Embed every valid face crop listed in Module 3's manifest and cluster the embeddings.

    ``run_dir`` is the directory containing Module 3's ``faces/`` and ``metadata/`` (crop paths resolve
    against it). ``output_dir`` defaults to ``run_dir``. ``embedder`` may be injected (tests, custom models).
    Never raises for expected failures; inspect ``result.status``.
    """
    started = time.perf_counter()
    root: Optional[Path] = None
    try:
        if config is None:
            config = EmbeddingClusteringConfig()
        elif isinstance(config, Mapping):
            try:
                config = EmbeddingClusteringConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, EmbeddingClusteringConfig):
            raise ConfigError("config must be an EmbeddingClusteringConfig, a mapping, or None")
        cfg = config.validated()
        if run_dir is None or str(run_dir).strip() == "":
            raise ConfigError("run_dir is required")
        run_path = Path(run_dir)
        if not run_path.is_dir():
            raise ConfigError(f"run_dir does not exist or is not a directory: {run_path}")
        root = Path(output_dir) if output_dir is not None and str(output_dir).strip() else run_path
        manifest_in = (Path(detection_manifest_path) if detection_manifest_path is not None
                       else run_path / METADATA_DIRNAME / SOURCE_MANIFEST_FILENAME)
        return _run(run_path, manifest_in, root, cfg, embedder, started)
    except EmbeddingClusteringError as exc:
        logger.error("embedding/clustering failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:
        logger.exception("unexpected error during embedding/clustering")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return ClusteringResult(status="failed", output_root=root, duration_seconds=round(time.perf_counter() - started, 3),
                            error=err, error_type=err_type)


def _run(run_dir: Path, manifest_in: Path, root: Path, cfg: EmbeddingClusteringConfig,
         embedder: Optional[FaceEmbedder], started: float) -> ClusteringResult:
    warnings: List[str] = []
    src, observations, unusable_frames = _load_detection_manifest(manifest_in)
    run_id = src["run_id"]
    emb_dir, clu_dir, meta_dir = root / EMBEDDINGS_DIRNAME, root / CLUSTERS_DIRNAME, root / METADATA_DIRNAME
    manifest_out = meta_dir / MANIFEST_FILENAME

    existing = _owned_outputs(root)
    if existing and cfg.existing_outputs == "fail":
        raise OutputExistsError(f"embedding/clustering output already exists in {root}; use a different output_dir "
                                "or set existing_outputs to 'overwrite'")

    own = embedder is None
    emb = embedder if embedder is not None else create_embedder(cfg)    # before touching any old output
    created_dirs = _missing_dirs(emb_dir) + _missing_dirs(clu_dir) + _missing_dirs(meta_dir)
    written: List[Path] = []
    try:
        for d in (emb_dir, meta_dir):
            d.mkdir(parents=True, exist_ok=True)
        if cfg.make_contact_sheet:
            clu_dir.mkdir(parents=True, exist_ok=True)
        if existing:
            _remove_files(existing)
            warnings.append(f"overwrote {len(existing)} existing output file(s); anything built from the old "
                            "clusters (e.g. the next stage's evidence index) is now stale")
        if src["processing_status"] == "partial":
            warnings.append("source detection manifest has processing_status 'partial'; "
                            f"{unusable_frames} frame(s) were unusable upstream and contribute no observations")
        if not observations:
            warnings.append("the detection manifest contains no detections; nothing to embed or cluster")

        # ---- embeddings ------------------------------------------------------
        records: List[dict] = []
        raw_vectors: List[np.ndarray] = []
        for obs in observations:
            status, vec, alignment, error, dims, wns = _embed_observation(obs, run_dir, emb, cfg)
            if error:
                logger.warning("observation %s %s: %s", obs["detection_id"], status, error)
            rec = {
                "detection_id": obs["detection_id"], "frame_id": obs["frame_id"],
                "source_frame_index": obs["source_frame_index"], "timestamp_ms": obs["timestamp_ms"],
                "face_crop_path": obs["face_crop_path"], "embedding_path": None, "embedding_index": None,
                "embedding_status": status, "cluster_id": None,
            }
            if error:
                rec["error"] = error
            rec.update({
                "processed_image_path": obs["processed_image_path"], "bbox_xyxy": obs["bbox_xyxy"],
                "detection_confidence": obs["confidence"],
                "crop_width": dims[0] if dims else None, "crop_height": dims[1] if dims else None,
                "alignment": alignment, "cluster_similarity": None, "noise_reason": None,
                "warnings": wns,
            })
            if vec is not None:
                rec["embedding_index"] = len(raw_vectors)
                rec["embedding_path"] = f"{EMBEDDINGS_DIRNAME}/{EMBEDDINGS_FILENAME}"
                raw_vectors.append(vec)
            records.append(rec)

        dim = emb.dimension
        raw_arr = (np.stack(raw_vectors).astype(np.float32) if raw_vectors else np.zeros((0, dim), dtype=np.float32))
        norm_arr = (l2_normalize(np.stack(raw_vectors)).astype(np.float32) if raw_vectors
                    else np.zeros((0, dim), dtype=np.float32))
        _save_npy_atomic(emb_dir / EMBEDDINGS_FILENAME, norm_arr)
        written.append(emb_dir / EMBEDDINGS_FILENAME)
        _save_npy_atomic(emb_dir / RAW_EMBEDDINGS_FILENAME, raw_arr)
        written.append(emb_dir / RAW_EMBEDDINGS_FILENAME)

        # ---- clustering (on exactly the saved, normalised float32 values) ------
        valid = [r for r in records if r["embedding_status"] == "success"]
        final_ids, reasons, dissolved = cluster_observations(
            norm_arr, [r["timestamp_ms"] for r in valid], [r["frame_id"] for r in valid],
            [r["detection_id"] for r in valid], cfg.eps, cfg.min_samples, cfg.min_cluster_size, cfg.min_distinct_frames)
        for r, cid, why in zip(valid, final_ids, reasons):
            r["cluster_id"] = cid
            r["noise_reason"] = why if cid is None else None
        rec_by_id = {r["detection_id"]: r for r in valid}

        det_ids = [r["detection_id"] for r in valid]
        frame_ids = [r["frame_id"] for r in valid]
        cluster_members: Dict[str, List[int]] = defaultdict(list)
        for i, cid in enumerate(final_ids):
            if cid is not None:
                cluster_members[cid].append(i)
        clusters: List[dict] = []
        for cid in sorted(cluster_members):
            members = cluster_members[cid]
            stats = _cluster_stats(members, norm_arr, frame_ids, det_ids)
            ts = [valid[i]["timestamp_ms"] for i in members]
            for k, i in enumerate(members):
                rec_by_id[det_ids[i]]["cluster_similarity"] = round(float(stats["sims"][k]), 6)
            flags = ["same_frame_conflict"] if stats["same_frame_conflicts"] else []
            clusters.append({
                "cluster_id": cid,
                "member_detection_ids": [det_ids[i] for i in members],
                "member_count": len(members),
                "first_observed_timestamp_ms": min(ts),
                "last_observed_timestamp_ms": max(ts),
                # --- additive ---
                "distinct_frame_count": stats["distinct_frames"],
                "same_frame_conflict_count": stats["same_frame_conflicts"],
                "quality_flags": flags,
                "representative_detection_id": stats["representative"],
                "mean_pairwise_similarity": None if stats["pair_mean"] is None else round(stats["pair_mean"], 6),
                "min_pairwise_similarity": None if stats["pair_min"] is None else round(stats["pair_min"], 6),
            })
        for c in clusters:
            if c["same_frame_conflict_count"]:
                warnings.append(f"cluster {c['cluster_id']} contains {c['same_frame_conflict_count']} frame(s) with more "
                                "than one member: two faces in one frame cannot be one person, so this cluster may "
                                "merge different people")

        n_input = len(records)
        n_valid = len(valid)
        n_failed = sum(r["embedding_status"] == "failed" for r in records)
        n_skipped = sum(r["embedding_status"] == "skipped" for r in records)
        n_clustered = sum(r["cluster_id"] is not None for r in records)
        n_noise = n_valid - n_clustered
        alignment_counts: Dict[str, int] = defaultdict(int)
        for r in valid:
            alignment_counts[r["alignment"]] += 1
        if len(alignment_counts) > 1:
            warnings.append(f"mixed alignment methods {dict(alignment_counts)}: observations without landmarks are "
                            "only resized, which lowers embedding quality")
        if n_failed:
            warnings.append(f"{n_failed} observation(s) failed to embed; see per-observation errors")
        if n_skipped:
            warnings.append(f"{n_skipped} observation(s) skipped (crop smaller than min_crop_size {cfg.min_crop_size}); "
                            "they stay in the manifest with cluster_id null")
        status = "failed" if (n_input > 0 and n_valid == 0) else ("partial" if n_failed else "complete")

        sheet_rel: Optional[str] = None
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "source_detection_manifest": _relpath_posix(manifest_in, root),
            "embedding_model": {"name": emb.name, "version": emb.version, "dimension": dim, **emb.describe()},
            "embedding_dimension": dim,
            "embedding_normalization": "l2 (unit length); cosine similarity = dot product; "
                                       "embeddings.npy is normalised, embeddings_raw.npy is the raw model output",
            "similarity_metric": "cosine_similarity (cosine distance = 1 - similarity)",
            "clustering_algorithm": "dbscan",
            "clustering_parameters": cfg.clustering_parameters(),
            "processing_status": status,
            "input_detection_count": n_input,
            "valid_embedding_count": n_valid,
            "failed_embedding_count": n_failed,
            "cluster_count": len(clusters),
            "noise_observation_count": n_noise,
            "observations": records,
            "clusters": clusters,
            # --- additive fields ---
            "module": MODULE_NAME,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "sklearn_version": _sklearn_version(),
            "skipped_embedding_count": n_skipped,
            "clustered_observation_count": n_clustered,
            "alignment_counts": dict(alignment_counts),
            "dissolved_clusters": dissolved,
            "embedding_files": {"normalized": f"{EMBEDDINGS_DIRNAME}/{EMBEDDINGS_FILENAME}",
                                "raw": f"{EMBEDDINGS_DIRNAME}/{RAW_EMBEDDINGS_FILENAME}",
                                "shape": [int(norm_arr.shape[0]), int(norm_arr.shape[1])], "dtype": "float32"},
            "contact_sheet": None,
            "id_assignment_rule": ID_ASSIGNMENT_RULE,
            "source_run_dir": _relpath_posix(run_dir, root),
            "source_processing_status": src["processing_status"],
            "source_video": src.get("source_video"),
            "source_video_id": src.get("source_video_id"),
            "provisional_notice": ("Cluster IDs are provisional anonymous groups of visually similar faces within this "
                                   "run only. They are not verified identities, are not stable across runs or "
                                   "parameters, and say nothing about movement between cameras."),
            "warnings": warnings,
        }
        _write_json_atomic(manifest_out, manifest)
        written.append(manifest_out)

        sheet_path: Optional[Path] = None
        if cfg.make_contact_sheet:
            try:
                sheet_path = make_contact_sheet(root, cfg.sheet_max_clusters, cfg.sheet_per_cluster)
                written.append(sheet_path)
                sheet_rel = f"{CLUSTERS_DIRNAME}/{CONTACT_SHEET_FILENAME}"
                manifest["contact_sheet"] = sheet_rel
            except Exception as exc:                  # a preview problem must not fail the run
                logger.warning("contact sheet failed: %s", exc)
                manifest["warnings"].append(f"contact sheet could not be created: {exc}")
            _write_json_atomic(manifest_out, manifest)
    except BaseException:
        _remove_files(written + [manifest_out] if manifest_out.exists() else written)
        for d in reversed(created_dirs):
            try:
                d.rmdir()
            except OSError:
                pass
        raise
    finally:
        if own:
            emb.close()

    duration = round(time.perf_counter() - started, 3)
    logger.info("input=%d valid=%d failed=%d skipped=%d clusters=%d noise=%d status=%s duration=%.3fs run=%s",
                n_input, n_valid, n_failed, n_skipped, len(clusters), n_noise, status, duration, run_id)
    result = ClusteringResult(
        status=status, run_id=run_id, output_root=root, manifest_path=manifest_out,
        embeddings_path=emb_dir / EMBEDDINGS_FILENAME, contact_sheet_path=sheet_path,
        input_detection_count=n_input, valid_embedding_count=n_valid, failed_embedding_count=n_failed,
        skipped_embedding_count=n_skipped, cluster_count=len(clusters), noise_observation_count=n_noise,
        duration_seconds=duration, warnings=manifest["warnings"])
    if status == "failed":
        result.error = "no face crop could be embedded; see per-observation errors in the manifest"
        result.error_type = "NoEmbeddingsError"
    return result


def _sklearn_version() -> str:
    try:
        import sklearn
        return sklearn.__version__
    except Exception:
        return "unavailable"


# --------------------------------------------------------------- contact sheet
THUMB = 96


def _thumb(img: np.ndarray, label: str) -> np.ndarray:
    h, w = img.shape[:2]
    s = THUMB / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((THUMB, THUMB, 3), 45, dtype=np.uint8)
    y0, x0 = (THUMB - nh) // 2, (THUMB - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    cv2.putText(canvas, label, (3, THUMB - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, label, (3, THUMB - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _pick(items: List[Any], n: int, first: Optional[Any] = None) -> List[Any]:
    """Up to n items spread evenly across the list, with ``first`` (if given) always included and listed first."""
    rest = [x for x in items if x != first]
    if first is not None:
        n -= 1
    if n < len(rest):
        idx = sorted({int(round(v)) for v in np.linspace(0, len(rest) - 1, max(n, 0))}) if n > 0 else []
        rest = [rest[i] for i in idx]
    return ([first] if first is not None else []) + rest


def make_contact_sheet(output_root: Any, max_clusters: int = 40, per_cluster: int = 10) -> Path:
    """Write ``clusters/contact_sheet.jpg``: one row of face crops per cluster plus an unassigned row.

    A visual aid for inspection only. Each thumbnail is labelled with its detection number; the first
    thumbnail in a row is the cluster's representative (closest to the centroid).
    """
    root = Path(output_root)
    try:
        m = json.loads((root / METADATA_DIRNAME / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EmbeddingClusteringError(f"cannot read clustering manifest: {exc}") from exc
    src_run = _locate(root, str(m.get("source_run_dir", ".")))
    obs_by_id = {o["detection_id"]: o for o in m["observations"]}

    def load(det_id: str) -> np.ndarray:
        o = obs_by_id[det_id]
        p = _safe_join(src_run, o["face_crop_path"])
        img = _decode(p.read_bytes()) if p is not None and p.is_file() else None
        if img is None:
            img = np.full((THUMB, THUMB, 3), 90, dtype=np.uint8)
            cv2.putText(img, "missing", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return _thumb(img, det_id.split("_")[-1])

    width = max(per_cluster * (THUMB + 4) + 4, 900)        # wide enough for the header/footer text
    rows: List[np.ndarray] = []

    def header(text: str, color: Tuple[int, int, int] = (30, 30, 30)) -> np.ndarray:
        strip = np.full((26, width, 3), color, dtype=np.uint8)
        cv2.putText(strip, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return strip

    def row_of(det_ids: List[str]) -> np.ndarray:
        tiles = [load(d) for d in det_ids]
        row = np.full((THUMB + 4, width, 3), 255, dtype=np.uint8)
        for k, t in enumerate(tiles):
            row[2:2 + THUMB, 4 + k * (THUMB + 4): 4 + k * (THUMB + 4) + THUMB] = t
        return row

    clusters = m.get("clusters", [])
    for c in clusters[:max_clusters]:
        flag = "  [!same-frame members]" if c.get("same_frame_conflict_count") else ""
        rows.append(header(f"{c['cluster_id']}  members={c['member_count']}  frames={c.get('distinct_frame_count', '?')}  "
                           f"t={c['first_observed_timestamp_ms']}..{c['last_observed_timestamp_ms']} ms{flag}",
                           (0, 0, 120) if flag else (30, 30, 30)))
        ids = _pick(sorted(c["member_detection_ids"], key=_det_key), per_cluster, c.get("representative_detection_id"))
        rows.append(row_of(ids))
    if len(clusters) > max_clusters:
        rows.append(header(f"... {len(clusters) - max_clusters} more cluster(s) not shown (see manifest)", (60, 60, 60)))
    noise = [o["detection_id"] for o in m["observations"]
             if o["embedding_status"] == "success" and o["cluster_id"] is None]
    if noise:
        rows.append(header(f"UNASSIGNED (noise)  n={len(noise)}  (embedded but not in any cluster)", (90, 50, 0)))
        rows.append(row_of(_pick(noise, per_cluster)))
    n_failed = sum(o["embedding_status"] == "failed" for o in m["observations"])
    n_skipped = sum(o["embedding_status"] == "skipped" for o in m["observations"])
    rows.append(header(f"not embedded: failed={n_failed}  skipped(too small)={n_skipped}  |  clusters={len(clusters)}  "
                       "IDs are provisional, not verified identities", (50, 50, 50)))
    if not clusters and not noise:
        rows.insert(0, header("no embedded observations to show", (60, 60, 60)))
    sheet = np.vstack(rows)
    out_dir = root / CLUSTERS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / CONTACT_SHEET_FILENAME
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise EmbeddingClusteringError("could not encode contact sheet")
    out.write_bytes(buf.tobytes())
    return out


# --------------------------------------------------- evaluation and calibration
def load_labels_csv(path: Any) -> Dict[str, str]:
    """Read manual identity labels: CSV with columns ``detection_id`` and ``identity_label`` (blank = unlabeled)."""
    p = Path(path)
    if not p.is_file():
        raise EvaluationError(f"labels file not found: {p}")
    labels: Dict[str, str] = {}
    try:
        with open(p, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
            if "detection_id" not in cols or "identity_label" not in cols:
                raise EvaluationError("labels CSV needs the columns 'detection_id' and 'identity_label'")
            for row in reader:
                det = (row.get(cols["detection_id"]) or "").strip()
                lab = (row.get(cols["identity_label"]) or "").strip()
                if not det or not lab:
                    continue
                if det in labels and labels[det] != lab:
                    raise EvaluationError(f"conflicting labels for {det}: {labels[det]!r} and {lab!r}")
                labels[det] = lab
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise EvaluationError(f"could not read labels file: {exc}") from exc
    return labels


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def evaluate_labels(manifest: Mapping[str, Any], labels: Mapping[str, str]) -> Dict[str, Any]:
    """Compare clusters with manually labelled identities (labelled, embedded observations only).

    Unassigned (noise) observations are treated as singleton predicted groups, i.e. they are never
    credited as correct merges. Small label sets give noisy numbers: do not generalise from them.
    """
    from sklearn import metrics as skm
    obs = {o["detection_id"]: o for o in manifest["observations"]}
    unknown = sorted(d for d in labels if d not in obs)
    used = [(d, labels[d]) for d in sorted(labels, key=_det_key) if d in obs and obs[d]["embedding_status"] == "success"]
    without_embedding = sum(1 for d in labels if d in obs and obs[d]["embedding_status"] != "success")
    warns: List[str] = []
    n = len(used)
    true = [lab for _, lab in used]
    pred = [obs[d]["cluster_id"] if obs[d]["cluster_id"] is not None else f"noise::{d}" for d, _ in used]
    noise = sum(1 for d, _ in used if obs[d]["cluster_id"] is None)
    out: Dict[str, Any] = {
        "labeled_observations_used": n, "identities_in_labels": len(set(true)),
        "predicted_clusters": len({p for p in pred if not p.startswith("noise::")}),
        "noise_among_labeled": noise, "noise_rate": (noise / n) if n else None,
        "labels_unknown_to_manifest": unknown, "labeled_without_embedding": without_embedding,
        "adjusted_rand_index": None, "homogeneity": None, "completeness": None, "v_measure": None,
        "pairwise_precision": None, "pairwise_recall": None, "pairwise_f1": None, "warnings": warns,
    }
    if n < 2:
        warns.append("fewer than 2 usable labelled observations; no metrics computed")
        return out
    if n < 30:
        warns.append(f"only {n} labelled observations: these metrics are noisy and must not be presented as "
                     "general accuracy")
    out["adjusted_rand_index"] = float(skm.adjusted_rand_score(true, pred))
    h, c, v = skm.homogeneity_completeness_v_measure(true, pred)
    out["homogeneity"], out["completeness"], out["v_measure"] = float(h), float(c), float(v)
    cell: Dict[Tuple[str, str], int] = defaultdict(int)
    per_pred: Dict[str, int] = defaultdict(int)
    per_true: Dict[str, int] = defaultdict(int)
    for t, p in zip(true, pred):
        cell[(t, p)] += 1
        per_pred[p] += 1
        per_true[t] += 1
    tp = sum(_pairs(k) for k in cell.values())
    pp = sum(_pairs(k) for k in per_pred.values())
    tt = sum(_pairs(k) for k in per_true.values())
    prec = tp / pp if pp else None
    rec = tp / tt if tt else None
    out["pairwise_precision"], out["pairwise_recall"] = prec, rec
    if prec is not None and rec is not None and (prec + rec) > 0:
        out["pairwise_f1"] = 2 * prec * rec / (prec + rec)
    if prec is None:
        warns.append("no predicted same-cluster pairs among labelled observations (pairwise precision undefined)")
    return out


def _load_saved(output_root: Any) -> Tuple[dict, np.ndarray, Path]:
    root = Path(output_root)
    try:
        m = json.loads((root / METADATA_DIRNAME / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        x = np.load(root / EMBEDDINGS_DIRNAME / EMBEDDINGS_FILENAME, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"cannot read saved clustering output in {root}: {exc}") from exc
    return m, x, root


def sweep_parameters(output_root: Any, eps_values: Sequence[float], min_samples_values: Optional[Sequence[int]] = None,
                     labels: Optional[Mapping[str, str]] = None, min_cluster_size: Optional[int] = None,
                     min_distinct_frames: Optional[int] = None) -> List[Dict[str, Any]]:
    """Re-cluster the SAVED embeddings under several parameter settings (no model needed).

    Use it to see how cluster count, noise and (with labels) agreement change, and pick parameters on a
    small labelled sample. Does not modify any file.
    """
    m, x, _ = _load_saved(output_root)
    p = m["clustering_parameters"]
    valid = [o for o in m["observations"] if o["embedding_status"] == "success"]
    if len(valid) != x.shape[0]:
        raise EvaluationError("saved embeddings do not match the manifest (run --verify-run)")
    valid.sort(key=lambda o: o["embedding_index"])
    ms_values = list(min_samples_values) if min_samples_values else [p["min_samples"]]
    mcs = p["min_cluster_size"] if min_cluster_size is None else min_cluster_size
    mdf = p["min_distinct_frames"] if min_distinct_frames is None else min_distinct_frames
    rows: List[Dict[str, Any]] = []
    for eps, ms in product(list(eps_values), ms_values):
        ids, _, _ = cluster_observations(x, [o["timestamp_ms"] for o in valid], [o["frame_id"] for o in valid],
                                         [o["detection_id"] for o in valid], float(eps), int(ms), int(mcs), int(mdf))
        sizes: Dict[str, int] = defaultdict(int)
        frames_per: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for o, cid in zip(valid, ids):
            if cid is not None:
                sizes[cid] += 1
                frames_per[cid][o["frame_id"]] += 1
        row: Dict[str, Any] = {
            "eps": float(eps), "min_samples": int(ms), "clusters": len(sizes),
            "noise": sum(1 for c in ids if c is None), "largest_cluster": max(sizes.values()) if sizes else 0,
            "clusters_with_same_frame_conflict": sum(1 for c in frames_per.values() if any(v > 1 for v in c.values())),
        }
        if labels:
            fake = {"observations": [dict(detection_id=o["detection_id"], embedding_status="success", cluster_id=cid)
                                     for o, cid in zip(valid, ids)]}
            ev = evaluate_labels(fake, labels)
            row.update({k: ev[k] for k in ("labeled_observations_used", "adjusted_rand_index", "v_measure",
                                           "pairwise_precision", "pairwise_recall")})
        rows.append(row)
    return rows


def write_labels_template(output_root: Any, overwrite: bool = False) -> Path:
    """Write ``clusters/labels_template.csv`` for manual labelling (fill ``identity_label``; save under another name)."""
    m, _, root = _load_saved(output_root)
    out = root / CLUSTERS_DIRNAME / LABELS_TEMPLATE_FILENAME
    if out.exists() and not overwrite:
        raise EvaluationError(f"{out} already exists; pass overwrite to replace it (do not edit this file in place: "
                              "save your filled copy under another name)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["detection_id", "face_crop_path", "cluster_id_at_export", "identity_label"])
        for o in m["observations"]:
            w.writerow([o["detection_id"], o["face_crop_path"], o["cluster_id"] or "", ""])
    return out


# -------------------------------------------------------- consumer helper (next stage)
def join_observations(clustering_manifest: Mapping[str, Any], detection_manifest: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Combine the clustering and detection manifests into one record per observation.

    Shows the next stage how to obtain: anonymous cluster ID, crop and embedding references, confidence and
    box, frame ID and number, timestamp, and source-video identity. Unassigned observations
    (``cluster_id`` None) are kept. The next stage must not import this module; copy the pattern.
    """
    det_by_id: Dict[str, Tuple[dict, dict]] = {}
    for fr in detection_manifest["frames"]:
        for det in fr.get("detections", []):
            det_by_id[det["detection_id"]] = (fr, det)
    out: List[Dict[str, Any]] = []
    for o in clustering_manifest["observations"]:
        fr, det = det_by_id.get(o["detection_id"], ({}, {}))
        out.append({
            "detection_id": o["detection_id"], "cluster_id": o["cluster_id"],
            "embedding_status": o["embedding_status"], "embedding_path": o["embedding_path"],
            "embedding_index": o["embedding_index"], "face_crop_path": o["face_crop_path"],
            "detection_confidence": det.get("confidence", o.get("detection_confidence")),
            "bbox_xyxy": det.get("bbox_xyxy", o.get("bbox_xyxy")),
            "frame_id": o["frame_id"], "source_frame_index": o["source_frame_index"],
            "timestamp_ms": o["timestamp_ms"], "processed_image_path": fr.get("processed_image_path"),
            "source_video": clustering_manifest.get("source_video") or detection_manifest.get("source_video"),
            "source_video_id": clustering_manifest.get("source_video_id") or detection_manifest.get("source_video_id"),
        })
    return out


# ------------------------------------------------------------------- verification
REQUIRED_MANIFEST_KEYS = (
    "schema_version", "run_id", "source_detection_manifest", "embedding_model", "embedding_dimension",
    "embedding_normalization", "similarity_metric", "clustering_algorithm", "clustering_parameters",
    "processing_status", "input_detection_count", "valid_embedding_count", "failed_embedding_count",
    "cluster_count", "noise_observation_count", "observations", "clusters")
REQUIRED_OBSERVATION_KEYS = (
    "detection_id", "frame_id", "source_frame_index", "timestamp_ms", "face_crop_path", "embedding_path",
    "embedding_index", "embedding_status", "cluster_id")
REQUIRED_CLUSTER_KEYS = ("cluster_id", "member_detection_ids", "member_count",
                         "first_observed_timestamp_ms", "last_observed_timestamp_ms")


def verify_run(output_root: Any, recluster: bool = True) -> List[str]:
    """Check a clustering manifest against the files and the source detection manifest (empty list = OK).

    With ``recluster`` it also re-runs DBSCAN on the saved embeddings and requires the same cluster
    assignment, proving the result is reproducible from the saved data.
    """
    root = Path(output_root)
    mp = root / METADATA_DIRNAME / MANIFEST_FILENAME
    if not mp.is_file():
        return [f"clustering manifest not found: {mp}"]
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"manifest unreadable: {exc}"]
    if not isinstance(m, dict):
        return ["manifest root is not a JSON object"]
    problems = [f"missing manifest key: {k}" for k in REQUIRED_MANIFEST_KEYS if k not in m]
    if problems:
        return problems
    if m["schema_version"] != SCHEMA_VERSION:
        problems.append(f"unexpected schema_version {m['schema_version']!r}")
    obs, clusters = m["observations"], m["clusters"]
    if not isinstance(obs, list) or not isinstance(clusters, list):
        return problems + ["observations and clusters must be lists"]

    # --- embeddings on disk -------------------------------------------------
    dim = m["embedding_dimension"]
    valid = [o for o in obs if isinstance(o, dict) and o.get("embedding_status") == "success"]
    xn = xr = None
    try:
        xn = np.load(root / EMBEDDINGS_DIRNAME / EMBEDDINGS_FILENAME, allow_pickle=False)
        xr = np.load(root / EMBEDDINGS_DIRNAME / RAW_EMBEDDINGS_FILENAME, allow_pickle=False)
    except (OSError, ValueError) as exc:
        problems.append(f"embedding file(s) unreadable: {exc}")
    if xn is not None and xr is not None:
        if xn.shape != (len(valid), dim) or xr.shape != xn.shape:
            problems.append(f"embedding array shapes {xn.shape}/{xr.shape} != ({len(valid)}, {dim})")
        elif not (np.isfinite(xn).all() and np.isfinite(xr).all()):
            problems.append("embeddings contain non-finite values")
        elif len(xn):
            if not np.allclose(np.linalg.norm(xn.astype(np.float64), axis=1), 1.0, atol=1e-4):
                problems.append("normalised embeddings are not unit length")
            expect = l2_normalize(xr.astype(np.float64)).astype(np.float32)
            if not np.allclose(expect, xn, atol=1e-5):
                problems.append("normalised embeddings are not the L2 normalisation of the raw embeddings")

    # --- counts and observations --------------------------------------------
    statuses = [o.get("embedding_status") if isinstance(o, dict) else None for o in obs]
    n_ok, n_fail, n_skip = statuses.count("success"), statuses.count("failed"), statuses.count("skipped")
    if n_ok + n_fail + n_skip != len(obs):
        problems.append("an observation has an embedding_status other than success/failed/skipped")
    if m["input_detection_count"] != len(obs):
        problems.append("input_detection_count does not match the number of observations")
    if m["valid_embedding_count"] != n_ok or m["failed_embedding_count"] != n_fail:
        problems.append("valid/failed embedding counts do not match observation statuses")
    clustered = [o for o in obs if isinstance(o, dict) and o.get("cluster_id") is not None]
    if m["cluster_count"] != len(clusters):
        problems.append("cluster_count does not match the number of cluster records")
    if m["noise_observation_count"] != n_ok - len(clustered):
        problems.append("noise_observation_count != valid embeddings - clustered observations")
    expected_status = "failed" if (len(obs) > 0 and n_ok == 0) else ("partial" if n_fail else "complete")
    if m["processing_status"] != expected_status:
        problems.append(f"processing_status {m['processing_status']!r} inconsistent with observations "
                        f"(expected {expected_status!r})")

    src_dets: Dict[str, dict] = {}
    try:
        src = json.loads(_locate(root, str(m["source_detection_manifest"])).read_text(encoding="utf-8"))
        for fr in src["frames"]:
            if fr.get("status") == "success":
                for det in fr["detections"]:
                    src_dets[det["detection_id"]] = {**det, "_frame": fr}
        if [d for d in src_dets] != [o.get("detection_id") for o in obs if isinstance(o, dict)]:
            problems.append("observations differ from the source detection manifest (ids or order)")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        problems.append(f"source detection manifest could not be read: {m['source_detection_manifest']}")

    seen_idx = set()
    for i, o in enumerate(obs):
        if not isinstance(o, dict):
            problems.append(f"observation #{i}: not an object")
            continue
        missing = [k for k in REQUIRED_OBSERVATION_KEYS if k not in o]
        if missing:
            problems.append(f"observation #{i}: missing keys {missing}")
            continue
        did = o["detection_id"]
        s = src_dets.get(did)
        if s is not None:
            fr = s["_frame"]
            for key, val in (("frame_id", fr["frame_id"]), ("source_frame_index", fr["source_frame_index"]),
                             ("timestamp_ms", fr["timestamp_ms"]), ("face_crop_path", s["face_crop_path"])):
                if o[key] != val:
                    problems.append(f"{did}: {key} {o[key]!r} differs from source detection manifest {val!r}")
            if o.get("bbox_xyxy") is not None and o["bbox_xyxy"] != s["bbox_xyxy"]:
                problems.append(f"{did}: bbox_xyxy differs from source detection manifest")
            if o.get("detection_confidence") is not None and o["detection_confidence"] != s["confidence"]:
                problems.append(f"{did}: detection_confidence differs from source detection manifest")
        if o["embedding_status"] == "success":
            idx = o["embedding_index"]
            if not _is_int(idx) or not 0 <= idx < len(valid) or idx in seen_idx:
                problems.append(f"{did}: embedding_index {idx!r} invalid or duplicated")
            else:
                seen_idx.add(idx)
            if o["embedding_path"] != f"{EMBEDDINGS_DIRNAME}/{EMBEDDINGS_FILENAME}":
                problems.append(f"{did}: unexpected embedding_path {o['embedding_path']!r}")
        else:
            if o["embedding_index"] is not None or o["embedding_path"] is not None:
                problems.append(f"{did}: non-embedded observation must have null embedding_index/path")
            if o["cluster_id"] is not None:
                problems.append(f"{did}: non-embedded observation must have cluster_id null")
            if not o.get("error"):
                problems.append(f"{did}: {o['embedding_status']} observation has no error")

    # --- clusters -------------------------------------------------------------
    by_id = {o["detection_id"]: o for o in obs if isinstance(o, dict) and "detection_id" in o}
    cid_re = re.compile(r"^U\d{2,}$")
    prev_key = None
    params = m["clustering_parameters"] if isinstance(m["clustering_parameters"], dict) else {}
    member_total = 0
    for c in clusters:
        miss = [k for k in REQUIRED_CLUSTER_KEYS if k not in c]
        if miss:
            problems.append(f"cluster record missing keys {miss}")
            continue
        cid = c["cluster_id"]
        if not cid_re.match(str(cid)):
            problems.append(f"{cid}: cluster_id does not match U01 format")
        members = c["member_detection_ids"]
        member_total += len(members)
        if c["member_count"] != len(members) or len(set(members)) != len(members):
            problems.append(f"{cid}: member_count inconsistent or members duplicated")
        recs = [by_id.get(d) for d in members]
        if any(r is None or r["cluster_id"] != cid for r in recs):
            problems.append(f"{cid}: member observations do not all carry this cluster_id")
            continue
        ts = [r["timestamp_ms"] for r in recs]
        if c["first_observed_timestamp_ms"] != min(ts) or c["last_observed_timestamp_ms"] != max(ts):
            problems.append(f"{cid}: first/last observed timestamps do not match members")
        if len(members) < params.get("min_cluster_size", 1):
            problems.append(f"{cid}: has fewer members than min_cluster_size")
        if len({r["frame_id"] for r in recs}) < params.get("min_distinct_frames", 1):
            problems.append(f"{cid}: spans fewer distinct frames than min_distinct_frames")
        key = (min(ts), min(_det_key(d) for d in members))
        if prev_key is not None and key < prev_key:
            problems.append(f"{cid}: clusters are not ordered by (first timestamp, smallest detection id)")
        prev_key = key
    if member_total != len(clustered):
        problems.append("cluster member totals do not match the number of clustered observations")

    # --- reproducibility --------------------------------------------------------
    if recluster and xn is not None and not problems and len(valid) == xn.shape[0] and len(valid):
        vs = sorted(valid, key=lambda o: o["embedding_index"])
        ids, _, _ = cluster_observations(xn, [o["timestamp_ms"] for o in vs], [o["frame_id"] for o in vs],
                                         [o["detection_id"] for o in vs], params.get("eps", 0.5),
                                         params.get("min_samples", 2), params.get("min_cluster_size", 1),
                                         params.get("min_distinct_frames", 1))
        if ids != [o["cluster_id"] for o in vs]:
            problems.append("re-clustering the saved embeddings does not reproduce the recorded cluster assignment")
    sheet = m.get("contact_sheet")
    if sheet:
        sp = _safe_join(root, str(sheet))
        if sp is None or not sp.is_file() or _decode(sp.read_bytes()) is None:
            problems.append(f"contact sheet missing or unreadable: {sheet}")
    return problems


# ----------------------------------------------------------------------- check
def check_model(config: Any = None, image_paths: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Load the configured embedder and embed one or two images (no landmarks: resize-only alignment).

    With two images it reports their cosine similarity. Raises EmbedderError/ConfigError on problems.
    """
    cfg = (config if isinstance(config, EmbeddingClusteringConfig)
           else EmbeddingClusteringConfig(**(config or {}))).validated()
    emb = create_embedder(cfg)
    try:
        imgs: List[Tuple[str, np.ndarray]] = []
        if image_paths:
            for p in image_paths:
                pp = Path(p)
                if not pp.is_file():
                    raise ConfigError(f"check image not found: {pp}")
                img = _decode(pp.read_bytes())
                if img is None:
                    raise ConfigError(f"check image could not be decoded: {pp}")
                imgs.append((str(pp), img))
        else:
            imgs.append(("blank 112x112", np.full((112, 112, 3), 127, dtype=np.uint8)))
        results, vectors = [], []
        for name, img in imgs:
            t0 = time.perf_counter()
            out = emb.embed(img, None)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            v = np.asarray(out.vector, dtype=np.float64).reshape(-1)
            finite = bool(np.all(np.isfinite(v)))
            norm = float(np.linalg.norm(v)) if finite else float("nan")
            results.append({"image": name, "size": [int(img.shape[1]), int(img.shape[0])], "dimension": int(v.size),
                            "finite": finite, "raw_norm": norm, "alignment": out.alignment, "inference_ms": ms})
            if finite and norm >= MIN_NORM:
                vectors.append(v / norm)
        info: Dict[str, Any] = {"ok": all(r["finite"] and r["dimension"] == emb.dimension for r in results),
                                "embedder": emb.name, "version": emb.version, "opencv_version": cv2.__version__,
                                "model": emb.describe(), "images": results}
        if len(vectors) == 2:
            info["cosine_similarity"] = float(np.clip(vectors[0] @ vectors[1], -1, 1))
            info["note"] = ("Similarity between two crops is only a hint; OpenCV's documented same-identity cosine "
                            "threshold (0.363) comes from benchmark verification, not from clustering. Calibrate on your footage.")
        return info
    finally:
        emb.close()


# ------------------------------------------------------------------------- CLI
def _csv_floats(s: str) -> List[float]:
    try:
        return [float(v) for v in s.split(",") if v.strip()]
    except ValueError as exc:
        raise ConfigError(f"expected a comma-separated list of numbers, got {s!r}") from exc


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face_embedding_clustering.py",
        description="TRACE-AI Module 4: embed face crops (SFace) and group them into provisional anonymous clusters.",
        epilog="Exit codes: 0 complete, 1 failed, 2 invalid arguments/config, 3 partial.")
    p.add_argument("--run-dir", help="directory containing Module 3's faces/ and metadata/ (e.g. outputs/case01)")
    p.add_argument("--manifest", help="detection manifest (default: <run-dir>/metadata/detection_manifest.json)")
    p.add_argument("--output-dir", help="where to write embeddings/, clusters/ and metadata/ (default: the run dir)")
    p.add_argument("--embedder", default="sface")
    p.add_argument("--model", help=f"SFace .onnx path (else ${MODEL_ENV_VAR}, else models/{DEFAULT_MODEL_FILENAME})")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--min-crop-size", type=int, default=40, help="skip crops with a shorter side below this (default 40)")
    p.add_argument("--eps", type=float, default=0.5, help="DBSCAN eps as cosine distance (default 0.5; uncalibrated)")
    p.add_argument("--min-samples", type=int, default=2, help="DBSCAN min_samples (default 2)")
    p.add_argument("--min-cluster-size", type=int, default=2)
    p.add_argument("--min-distinct-frames", type=int, default=2)
    p.add_argument("--existing", default="fail", choices=list(EXISTING_POLICIES))
    p.add_argument("--no-contact-sheet", action="store_true")
    p.add_argument("--sheet-clusters", type=int, default=40)
    p.add_argument("--sheet-per-cluster", type=int, default=10)
    p.add_argument("--verify-run", metavar="OUTPUT_ROOT", help="verify an existing output (incl. re-clustering) and exit")
    p.add_argument("--no-recluster", action="store_true", help="with --verify-run: skip the re-clustering check")
    p.add_argument("--make-contact-sheet", metavar="OUTPUT_ROOT", help="rebuild the contact sheet for an existing output")
    p.add_argument("--check-model", action="store_true", help="load the embedder and embed a blank/given image, then exit")
    p.add_argument("--check-image", nargs="+", metavar="IMG", help="with --check-model: one or two images (two -> similarity)")
    p.add_argument("--sweep", metavar="OUTPUT_ROOT", help="re-cluster saved embeddings for several parameter values")
    p.add_argument("--eps-values", default="0.3,0.4,0.5,0.6", help="with --sweep: comma-separated eps values")
    p.add_argument("--min-samples-values", default=None, help="with --sweep: comma-separated min_samples values")
    p.add_argument("--labels", metavar="CSV", help="manual identity labels (columns detection_id, identity_label)")
    p.add_argument("--evaluate", metavar="OUTPUT_ROOT", help="compare saved clusters with --labels and exit")
    p.add_argument("--export-labels-template", metavar="OUTPUT_ROOT", help="write clusters/labels_template.csv and exit")
    p.add_argument("--overwrite-template", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _config_from_args(a: argparse.Namespace) -> EmbeddingClusteringConfig:
    return EmbeddingClusteringConfig(
        embedder=a.embedder, model_path=a.model, device=a.device, min_crop_size=a.min_crop_size, eps=a.eps,
        min_samples=a.min_samples, min_cluster_size=a.min_cluster_size, min_distinct_frames=a.min_distinct_frames,
        existing_outputs=a.existing, make_contact_sheet=not a.no_contact_sheet, sheet_max_clusters=a.sheet_clusters,
        sheet_per_cluster=a.sheet_per_cluster)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    def fail(exc: Exception, code: int) -> int:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, indent=2))
        return code

    try:
        if args.verify_run:
            problems = verify_run(args.verify_run, recluster=not args.no_recluster)
            print(json.dumps({"verified": not problems, "problems": problems}, indent=2))
            return 1 if problems else 0
        if args.make_contact_sheet:
            print(json.dumps({"contact_sheet": str(make_contact_sheet(args.make_contact_sheet, args.sheet_clusters,
                                                                      args.sheet_per_cluster))}, indent=2))
            return 0
        if args.export_labels_template:
            print(json.dumps({"labels_template": str(write_labels_template(args.export_labels_template,
                                                                           args.overwrite_template))}, indent=2))
            return 0
        if args.evaluate:
            if not args.labels:
                parser.error("--evaluate requires --labels")
            m, _, _ = _load_saved(args.evaluate)
            print(json.dumps(evaluate_labels(m, load_labels_csv(args.labels)), indent=2))
            return 0
        if args.sweep:
            labels = load_labels_csv(args.labels) if args.labels else None
            ms = [int(v) for v in _csv_floats(args.min_samples_values)] if args.min_samples_values else None
            rows = sweep_parameters(args.sweep, _csv_floats(args.eps_values), ms, labels,
                                    args.min_cluster_size, args.min_distinct_frames)
            for r in rows:
                print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()),
                      file=sys.stderr)
            print(json.dumps({"rows": rows}, indent=2))
            return 0
        if args.check_model:
            print(json.dumps(check_model(_config_from_args(args), args.check_image), indent=2))
            return 0
    except ConfigError as exc:
        return fail(exc, 2)
    except EmbeddingClusteringError as exc:
        return fail(exc, 1)

    if not args.run_dir:
        parser.error("--run-dir is required (unless a utility option such as --verify-run is used)")
    result = generate_embeddings_and_cluster(args.run_dir, args.manifest, args.output_dir, _config_from_args(args))
    print(json.dumps(result.to_dict(), indent=2))
    if result.status == "complete":
        return 0
    if result.status == "partial":
        return 3
    return 2 if result.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
