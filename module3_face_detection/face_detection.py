"""TRACE-AI Module 3: face detection and cropping.

Consumes Module 2's ``preprocessing_manifest.json``, detects faces in the processed
images with a pretrained detector (YuNet via OpenCV), saves one crop per retained
detection and writes ``metadata/detection_manifest.json`` for Module 4.

It answers only "where are the detectable faces in each frame?". A detection is NOT a
person: the same individual may appear in many detections and many individuals in one
frame. No embeddings, clustering, identification, tracking or re-identification here.

Coordinate convention: ``bbox_xyxy = [x_min, y_min, x_max, y_max]`` in processed-image
pixels, origin top-left, ``x_max``/``y_max`` EXCLUSIVE (crop = image[y_min:y_max, x_min:x_max],
width = x_max - x_min). Frame identity (``frame_id``, ``source_frame_index``, ``timestamp_ms``)
is copied verbatim from the input manifest and never inferred from filenames.
"""
from __future__ import annotations

import abc
import argparse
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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    "FaceDetectionConfig", "DetectionResult", "detect_faces", "verify_run", "make_preview",
    "check_model", "iter_detections", "FaceDetector", "RawDetection", "YuNetDetector",
    "create_detector", "DETECTOR_REGISTRY", "main",
    "DetectionError", "ConfigError", "ManifestError", "DetectorError", "OutputExistsError",
]

SCHEMA_VERSION = "1.0"
SUPPORTED_SOURCE_SCHEMA_VERSIONS = ("1.0",)
MODULE_NAME = "face_detection"

FACES_DIRNAME = "faces"
METADATA_DIRNAME = "metadata"
PREVIEW_DIRNAME = "preview"
SOURCE_MANIFEST_FILENAME = "preprocessing_manifest.json"
MANIFEST_FILENAME = "detection_manifest.json"
PREVIEW_FILENAME = "detections_preview.jpg"

DEFAULT_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
MODEL_ENV_VAR = "TRACE_AI_YUNET_MODEL"
MODEL_HELP = (
    "Download face_detection_yunet_2023mar.onnx from the OpenCV Zoo (github.com/opencv/opencv_zoo, "
    "folder models/face_detection_yunet, or huggingface.co/opencv/face_detection_yunet) and pass it with "
    f"--model, set {MODEL_ENV_VAR}, or place it in this module's models/ folder. It is never downloaded automatically.")
IMREAD_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
DET_FILE_PATTERN = re.compile(r"^DET_\d{6,}\.(jpg|png)$")
EXISTING_POLICIES = ("fail", "overwrite")
BBOX_CONVENTION = "[x_min, y_min, x_max, y_max], pixels in the processed image, origin top-left, max values exclusive"

logger = logging.getLogger("trace_ai.face_detection")


# --------------------------------------------------------------------------- errors
class DetectionError(Exception):
    """Base class for expected, reportable failures."""


class ConfigError(DetectionError):
    """Invalid configuration or arguments."""


class ManifestError(DetectionError):
    """The input preprocessing manifest is missing or violates the contract."""


class DetectorError(DetectionError):
    """The detector (model file, OpenCV support, device) could not be initialised."""


class OutputExistsError(DetectionError):
    """Detection output already exists and the policy is 'fail'."""


# ------------------------------------------------------------------- configuration
def _bounded_real(name: str, v: Any, lo: float, hi: float, lo_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
        raise ConfigError(f"{name} must be a finite number, got {v!r}")
    v = float(v)
    if (v <= lo if lo_open else v < lo) or v > hi:
        raise ConfigError(f"{name} must be in {'(' if lo_open else '['}{lo}, {hi}], got {v!r}")
    return v


def _bounded_int(name: str, v: Any, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not lo <= int(v) <= hi:
        raise ConfigError(f"{name} must be an integer in {lo}..{hi}, got {v!r}")
    return int(v)


@dataclass
class FaceDetectionConfig:
    """Face-detection settings (batching is not supported by the YuNet API; one image at a time)."""
    detector: str = "yunet"
    model_path: Optional[Any] = None          # else $TRACE_AI_YUNET_MODEL, else models/<default file>
    confidence_threshold: float = 0.7         # detections below this are rejected (and counted)
    nms_threshold: float = 0.3                # overlap suppression inside the detector
    top_k: int = 5000
    min_face_size: int = 20                   # px, shorter side of the clipped box; 0 disables
    crop_padding_ratio: float = 0.15          # each side, as a fraction of box width/height
    device: str = "cpu"                       # "cpu" or "cuda" (needs a CUDA-enabled OpenCV build)
    image_format: str = "jpg"                 # crop format: "jpg" or "png"
    jpeg_quality: int = 95
    existing_outputs: str = "fail"            # "fail" | "overwrite"

    def validated(self) -> "FaceDetectionConfig":
        if not isinstance(self.detector, str) or self.detector.lower() not in DETECTOR_REGISTRY:
            raise ConfigError(f"unknown detector {self.detector!r}; available: {sorted(DETECTOR_REGISTRY)}")
        if self.device not in ("cpu", "cuda"):
            raise ConfigError(f"device must be 'cpu' or 'cuda', got {self.device!r}")
        fmt = str(self.image_format).lower().lstrip(".")
        fmt = "jpg" if fmt == "jpeg" else fmt
        if fmt not in ("jpg", "png"):
            raise ConfigError(f"image_format must be 'jpg' or 'png', got {self.image_format!r}")
        if self.existing_outputs not in EXISTING_POLICIES:
            raise ConfigError(f"existing_outputs must be one of {EXISTING_POLICIES}, got {self.existing_outputs!r}")
        return dataclasses.replace(
            self, detector=self.detector.lower(),
            confidence_threshold=_bounded_real("confidence_threshold", self.confidence_threshold, 0.0, 1.0),
            nms_threshold=_bounded_real("nms_threshold", self.nms_threshold, 0.0, 1.0, lo_open=True),
            top_k=_bounded_int("top_k", self.top_k, 1, 100000),
            min_face_size=_bounded_int("min_face_size", self.min_face_size, 0, 10000),
            crop_padding_ratio=_bounded_real("crop_padding_ratio", self.crop_padding_ratio, 0.0, 1.0),
            jpeg_quality=_bounded_int("jpeg_quality", self.jpeg_quality, 1, 100),
            image_format=fmt)

    def pipeline_settings(self) -> Dict[str, Any]:
        return {
            "confidence_threshold": self.confidence_threshold,
            "min_face_size": self.min_face_size,
            "crop_padding_ratio": self.crop_padding_ratio,
            "device": self.device,
            "image_format": self.image_format,
            "jpeg_quality": self.jpeg_quality,
            "bbox_convention": BBOX_CONVENTION,
            "batch_size": 1,
        }

    def internal_score_floor(self) -> float:
        """Detector-internal score threshold: low, so near-threshold candidates can be counted as rejected."""
        return min(0.3, self.confidence_threshold) if self.confidence_threshold > 0 else 0.01


@dataclass
class DetectionResult:
    status: str                              # "complete" | "partial" | "failed"
    run_id: Optional[str] = None
    output_root: Optional[Path] = None
    faces_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    detector_name: Optional[str] = None
    input_frame_count: int = 0
    frames_processed: int = 0
    frames_failed: int = 0
    frames_skipped: int = 0
    total_faces_detected: int = 0
    duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    error_type: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status in ("complete", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("output_root", "faces_dir", "manifest_path"):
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


def _owned_outputs(faces_dir: Path, manifest_path: Path) -> List[Path]:
    found: List[Path] = []
    if faces_dir.is_dir():
        found += [p for p in faces_dir.iterdir() if p.is_file() and DET_FILE_PATTERN.match(p.name)]
    if manifest_path.exists():
        found.append(manifest_path)
    return found


def _safe_join(base: Path, rel: str) -> Optional[Path]:
    norm = rel.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or re.match(r"^[A-Za-z]:", norm) or ".." in p.parts:
        return None
    return base.joinpath(*p.parts)


def _locate(root: Path, rel_or_abs: str) -> Path:
    """Locate a source recorded by this module (trusted; may contain '..' when output_dir != run_dir)."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else root / p


# ------------------------------------------------------------- detector interface
@dataclass(frozen=True)
class RawDetection:
    """One detector output in processed-image pixels (before validation/clipping)."""
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    landmarks: Optional[Tuple[Tuple[float, float], ...]] = None


class FaceDetector(abc.ABC):
    """Replaceable detector interface. Implementations must be deterministic for a given image."""
    name: str = "abstract"

    @property
    @abc.abstractmethod
    def version(self) -> str: ...

    @abc.abstractmethod
    def describe(self) -> Dict[str, Any]:
        """Detector-specific parameters and model identity, recorded in the manifest."""

    @abc.abstractmethod
    def detect(self, image_bgr: np.ndarray) -> List[RawDetection]:
        """Detect faces in an HxWx3 uint8 BGR image."""

    def close(self) -> None:
        pass


class YuNetDetector(FaceDetector):
    """YuNet via ``cv2.FaceDetectorYN`` (OpenCV Zoo model, MIT licence).

    Output per face (15 values): x, y, w, h, five landmarks (right eye, left eye, nose tip,
    right mouth corner, left mouth corner) as x,y pairs, and the score in column 14.
    """
    name = "YuNet"

    def __init__(self, model_path: Any, score_floor: float, nms_threshold: float, top_k: int, device: str):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise DetectorError(f"this OpenCV ({cv2.__version__}) has no FaceDetectorYN; install opencv-python>=4.8")
        path = Path(model_path)
        if not path.is_file():
            raise DetectorError(f"YuNet model file not found: {path}. {MODEL_HELP}")
        raw = path.read_bytes()
        if raw.startswith(b"version https://git-lfs") or len(raw) < 1024:
            raise DetectorError(
                f"{path} is not a valid model ({len(raw)} bytes; a Git LFS pointer or failed download?). "
                "Download the actual .onnx file. " + MODEL_HELP)
        if device == "cuda":
            try:
                n_cuda = cv2.cuda.getCudaEnabledDeviceCount()
            except Exception:
                n_cuda = 0
            if n_cuda <= 0:
                raise DetectorError("device 'cuda' requested but this OpenCV build has no CUDA device support; "
                                    "use device 'cpu' (no silent fallback is performed)")
            backend, target = cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA
        else:
            backend, target = cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        self._info = {
            "model_file": path.name, "model_sha256": _sha256_bytes(raw), "model_size_bytes": len(raw),
            "model_source": "OpenCV Zoo face_detection_yunet (MIT licence)",
            "internal_score_threshold": score_floor, "nms_threshold": nms_threshold,
            "top_k": top_k, "backend": "cuda" if device == "cuda" else "opencv", "target": device,
        }
        self._version = f"{path.stem}; OpenCV {cv2.__version__}"
        try:
            self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), float(score_floor),
                                                  float(nms_threshold), int(top_k), backend, target)
        except cv2.error as exc:
            hint = (" This OpenCV is 5.x, which needs a different (dynamic-shape) YuNet variant; use OpenCV 4.x "
                    "with face_detection_yunet_2023mar.onnx." if cv2.__version__.startswith("5") else "")
            raise DetectorError(f"OpenCV could not load the YuNet model {path.name}: {exc}. "
                                f"Check the file is the real .onnx and OpenCV is 4.8 or newer 4.x.{hint} {MODEL_HELP}") from exc
        self._input_size: Optional[Tuple[int, int]] = None

    @property
    def version(self) -> str:
        return self._version

    def describe(self) -> Dict[str, Any]:
        return dict(self._info)

    def detect(self, image_bgr: np.ndarray) -> List[RawDetection]:
        h, w = image_bgr.shape[:2]
        if self._input_size != (w, h):
            self._det.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self._det.detect(image_bgr)
        if faces is None:
            return []
        arr = np.asarray(faces, dtype=np.float32).reshape(-1, 15)
        out: List[RawDetection] = []
        for row in arr:
            x, y, bw, bh = (float(v) for v in row[:4])
            lm = tuple((float(row[4 + 2 * k]), float(row[5 + 2 * k])) for k in range(5))
            out.append(RawDetection((x, y, x + bw, y + bh), float(row[14]), lm))
        return out


DETECTOR_REGISTRY: Dict[str, Any] = {"yunet": YuNetDetector}


def _resolve_model_path(cfg: FaceDetectionConfig) -> Path:
    if cfg.model_path is not None and str(cfg.model_path).strip():
        return Path(cfg.model_path)
    if os.environ.get(MODEL_ENV_VAR):
        return Path(os.environ[MODEL_ENV_VAR])
    return Path(__file__).resolve().parent / "models" / DEFAULT_MODEL_FILENAME


def create_detector(cfg: FaceDetectionConfig) -> FaceDetector:
    """Build the configured detector. Raises DetectorError if it cannot be initialised."""
    cls = DETECTOR_REGISTRY[cfg.detector]
    if cls is YuNetDetector:
        return YuNetDetector(_resolve_model_path(cfg), cfg.internal_score_floor(),
                             cfg.nms_threshold, cfg.top_k, cfg.device)
    return cls(cfg)       # custom registered detectors receive the config


# ---------------------------------------------------------- input manifest loading
def _load_source_manifest(path: Path) -> dict:
    if not path.is_file():
        raise ManifestError(f"preprocessing manifest not found: {path}")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"preprocessing manifest unreadable or not valid JSON: {exc}") from exc
    if not isinstance(m, dict):
        raise ManifestError("preprocessing manifest root must be a JSON object")
    for key in ("schema_version", "run_id", "processing_status", "frames"):
        if key not in m:
            raise ManifestError(f"preprocessing manifest is missing required key '{key}'")
    if m["schema_version"] not in SUPPORTED_SOURCE_SCHEMA_VERSIONS:
        raise ManifestError(f"unsupported preprocessing manifest schema_version {m['schema_version']!r}; "
                            f"supported: {SUPPORTED_SOURCE_SCHEMA_VERSIONS}")
    if m["processing_status"] not in ("complete", "partial"):
        raise ManifestError(f"preprocessing manifest processing_status {m['processing_status']!r} is not usable "
                            "(Module 2 did not produce any processed frame)")
    if not isinstance(m["run_id"], str) or not m["run_id"]:
        raise ManifestError("preprocessing manifest run_id must be a non-empty string")
    frames = m["frames"]
    if not isinstance(frames, list) or not frames:
        raise ManifestError("preprocessing manifest has no frames")
    ids, paths = set(), set()
    for i, rec in enumerate(frames):
        if not isinstance(rec, dict):
            raise ManifestError(f"frames[{i}] is not an object")
        for key in ("frame_id", "source_frame_index", "timestamp_ms", "status"):
            if key not in rec:
                raise ManifestError(f"frames[{i}] is missing required key '{key}'")
        if not isinstance(rec["frame_id"], str) or not rec["frame_id"]:
            raise ManifestError(f"frames[{i}].frame_id must be a non-empty string")
        if not _is_int(rec["source_frame_index"]) or rec["source_frame_index"] < 0:
            raise ManifestError(f"frames[{i}].source_frame_index must be an integer >= 0")
        if not _is_int(rec["timestamp_ms"]) or rec["timestamp_ms"] < 0:
            raise ManifestError(f"frames[{i}].timestamp_ms must be an integer >= 0")
        if rec["status"] not in ("success", "failed"):
            raise ManifestError(f"frames[{i}].status must be 'success' or 'failed', got {rec['status']!r}")
        if rec["frame_id"] in ids:
            raise ManifestError(f"duplicate frame_id {rec['frame_id']}")
        ids.add(rec["frame_id"])
        if rec["status"] == "success":
            p = rec.get("processed_image_path")
            if not isinstance(p, str) or not p.strip():
                raise ManifestError(f"frames[{i}] has status success but no processed_image_path")
            if p in paths:
                raise ManifestError(f"duplicate processed_image_path {p}")
            paths.add(p)
    return m


def _resolve_image(run_dir: Path, image_path: str) -> Tuple[Optional[Path], Optional[str]]:
    p = _safe_join(run_dir, image_path)
    if p is None:
        return None, f"unsafe processed_image_path (must be relative, inside the run directory): {image_path}"
    try:
        p.resolve().relative_to(run_dir.resolve())
    except ValueError:
        return None, f"processed_image_path resolves outside the run directory: {image_path}"
    return p, None


# -------------------------------------------------------------- frame processing
def _frame_record(entry: dict, *, status: str, detections: Optional[List[dict]] = None,
                  error: Optional[str] = None, image_wh: Optional[Tuple[int, int]] = None,
                  rejected: Optional[Dict[str, int]] = None) -> dict:
    dets = detections or []
    rec = {
        "frame_id": entry["frame_id"],
        "source_frame_index": entry["source_frame_index"],
        "timestamp_ms": entry["timestamp_ms"],
        "processed_image_path": entry.get("processed_image_path"),
        "status": status,
        "detections": dets,
        # --- additive fields ---
        "original_image_path": entry.get("original_image_path"),
        "image_width": image_wh[0] if image_wh else None,
        "image_height": image_wh[1] if image_wh else None,
        "original_width": entry.get("original_width"),
        "original_height": entry.get("original_height"),
        "num_detections": len(dets),
        "rejected": rejected if rejected is not None else {"invalid": 0, "below_confidence": 0, "below_min_size": 0},
    }
    if error is not None:
        rec["error"] = error
    return rec


def _failed(entry: dict, error: str, **kw: Any) -> dict:
    logger.warning("frame %s failed: %s", entry["frame_id"], error)
    return _frame_record(entry, status="failed", error=error, **kw)


def _filter_detections(raw: Sequence[RawDetection], width: int, height: int,
                       cfg: FaceDetectionConfig) -> Tuple[List[dict], Dict[str, int]]:
    """Validate, threshold, clip and size-filter raw detections.

    Checks run in this order and each rejection is counted once: invalid numbers ->
    below_confidence -> invalid box after clipping (zero area / outside image) -> below_min_size.
    """
    rejected = {"invalid": 0, "below_confidence": 0, "below_min_size": 0}
    kept: List[dict] = []
    for d in raw:
        try:
            x1, y1, x2, y2 = (float(v) for v in d.bbox_xyxy)
            conf = float(d.confidence)
        except (TypeError, ValueError):
            rejected["invalid"] += 1
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf)) or not 0.0 <= conf <= 1.0:
            rejected["invalid"] += 1
            continue
        conf = round(conf, 6)
        if conf < cfg.confidence_threshold:
            rejected["below_confidence"] += 1
            continue
        xmin, ymin = max(0, math.floor(x1)), max(0, math.floor(y1))
        xmax, ymax = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if xmax <= xmin or ymax <= ymin:
            rejected["invalid"] += 1
            continue
        if min(xmax - xmin, ymax - ymin) < cfg.min_face_size:
            rejected["below_min_size"] += 1
            continue
        landmarks = None
        if d.landmarks is not None:
            try:
                pts = [[round(float(px), 2), round(float(py), 2)] for px, py in d.landmarks]
                landmarks = pts if all(math.isfinite(v) for p in pts for v in p) else None
            except (TypeError, ValueError):
                landmarks = None
        kept.append({"bbox": [xmin, ymin, xmax, ymax], "conf": conf, "landmarks": landmarks})
    kept.sort(key=lambda k: (k["bbox"][0], k["bbox"][1], -k["conf"]))
    return kept, rejected


def _padded_box(bbox: Sequence[int], width: int, height: int, ratio: float) -> List[int]:
    x1, y1, x2, y2 = bbox
    px, py = ratio * (x2 - x1), ratio * (y2 - y1)
    return [max(0, math.floor(x1 - px)), max(0, math.floor(y1 - py)),
            min(width, math.ceil(x2 + px)), min(height, math.ceil(y2 + py))]


def _process_frame(entry: dict, resolved: Optional[Path], path_error: Optional[str], detector: FaceDetector,
                   cfg: FaceDetectionConfig, faces_dir: Path, next_index: int,
                   written: List[Path]) -> Tuple[dict, int]:
    """Return (frame record, number of detection IDs consumed)."""
    if entry["status"] == "failed":
        return _frame_record(entry, status="skipped",
                             error=f"preprocessing failed upstream: {entry.get('error') or 'no detail'}"), 0
    if path_error:
        return _failed(entry, path_error), 0
    try:
        raw_bytes = resolved.read_bytes()
    except FileNotFoundError:
        return _failed(entry, f"processed image not found: {entry['processed_image_path']}"), 0
    except OSError as exc:
        return _failed(entry, f"could not read processed image: {exc}"), 0
    img = _decode(raw_bytes)
    if img is None:
        return _failed(entry, "processed image is empty or could not be decoded"), 0
    height, width = img.shape[:2]

    try:
        raw = detector.detect(img)
    except Exception as exc:
        logger.debug("detector exception", exc_info=True)
        return _failed(entry, f"detector error: {exc}", image_wh=(width, height)), 0

    kept, rejected = _filter_detections(raw, width, height, cfg)
    ow, oh = entry.get("original_width"), entry.get("original_height")
    can_map = _is_int(ow) and _is_int(oh) and ow > 0 and oh > 0
    ext = "." + cfg.image_format
    params = ([cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality] if cfg.image_format == "jpg"
              else [cv2.IMWRITE_PNG_COMPRESSION, 3])

    detections: List[dict] = []
    payloads: List[Tuple[Path, bytes]] = []
    for k, d in enumerate(kept):
        det_id = f"DET_{next_index + k:06d}"
        cx1, cy1, cx2, cy2 = _padded_box(d["bbox"], width, height, cfg.crop_padding_ratio)
        crop = img[cy1:cy2, cx1:cx2]
        ok, buf = cv2.imencode(ext, crop, params)
        if not ok:
            return _failed(entry, f"could not encode crop for {det_id}", image_wh=(width, height)), 0
        name = f"{det_id}{ext}"
        payloads.append((faces_dir / name, buf.tobytes()))
        x1, y1, x2, y2 = d["bbox"]
        detections.append({
            "detection_id": det_id,
            "face_crop_path": f"{FACES_DIRNAME}/{name}",
            "bbox_xyxy": d["bbox"],
            "confidence": d["conf"],
            "crop_width": int(crop.shape[1]),
            "crop_height": int(crop.shape[0]),
            # --- additive fields ---
            "crop_bbox_xyxy": [cx1, cy1, cx2, cy2],
            "landmarks_xy": d["landmarks"],
            "bbox_xyxy_original_frame": ([round(x1 * ow / width, 1), round(y1 * oh / height, 1),
                                          round(x2 * ow / width, 1), round(y2 * oh / height, 1)]
                                         if can_map else None),
        })

    new_files: List[Path] = []
    try:
        for path, data in payloads:
            path.write_bytes(data)
            new_files.append(path)
            if path.stat().st_size != len(data):
                raise OSError("written file size does not match expected size")
    except OSError as exc:
        _remove_files(new_files + [p for p, _ in payloads])
        return _failed(entry, f"could not write face crops: {exc}", image_wh=(width, height)), 0
    written.extend(new_files)
    return _frame_record(entry, status="success", detections=detections,
                         image_wh=(width, height), rejected=rejected), len(detections)


# ------------------------------------------------------------------- main entry
def detect_faces(run_dir: Any, preprocessing_manifest_path: Any = None, output_dir: Any = None,
                 config: Any = None, detector: Optional[FaceDetector] = None) -> DetectionResult:
    """Detect faces in the frames listed in Module 2's manifest. Never raises for expected failures.

    ``run_dir`` is the directory that contains Module 2's ``preprocessed/`` folder and
    ``metadata/`` (processed image paths are resolved against it). ``output_dir`` defaults to
    ``run_dir``. ``detector`` may be supplied to override the configured one (tests, custom models).
    """
    started = time.perf_counter()
    run_id: Optional[str] = None
    root: Optional[Path] = None
    try:
        if config is None:
            config = FaceDetectionConfig()
        elif isinstance(config, Mapping):
            try:
                config = FaceDetectionConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, FaceDetectionConfig):
            raise ConfigError("config must be a FaceDetectionConfig, a mapping, or None")
        cfg = config.validated()
        if run_dir is None or str(run_dir).strip() == "":
            raise ConfigError("run_dir is required")
        run_path = Path(run_dir)
        if not run_path.is_dir():
            raise ConfigError(f"run_dir does not exist or is not a directory: {run_path}")
        root = Path(output_dir) if output_dir is not None and str(output_dir).strip() else run_path
        manifest_in = (Path(preprocessing_manifest_path) if preprocessing_manifest_path is not None
                       else run_path / METADATA_DIRNAME / SOURCE_MANIFEST_FILENAME)
        return _detect(run_path, manifest_in, root, cfg, detector, started)
    except DetectionError as exc:
        logger.error("face detection failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:
        logger.exception("unexpected error during face detection")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return DetectionResult(status="failed", run_id=run_id, output_root=root,
                           duration_seconds=round(time.perf_counter() - started, 3),
                           error=err, error_type=err_type)


def _detect(run_dir: Path, manifest_in: Path, root: Path, cfg: FaceDetectionConfig,
            detector: Optional[FaceDetector], started: float) -> DetectionResult:
    warnings: List[str] = []
    src = _load_source_manifest(manifest_in)
    run_id = src["run_id"]
    entries: List[dict] = src["frames"]

    faces_dir = root / FACES_DIRNAME
    meta_dir = root / METADATA_DIRNAME
    manifest_out = meta_dir / MANIFEST_FILENAME

    plan: List[Tuple[dict, Optional[Path], Optional[str]]] = []
    faces_resolved = faces_dir.resolve()
    for e in entries:
        if e["status"] == "success":
            path, perr = _resolve_image(run_dir, e["processed_image_path"])
            if path is not None:
                try:
                    path.resolve().relative_to(faces_resolved)
                except ValueError:
                    pass
                else:
                    raise ConfigError(f"input image {e['processed_image_path']} lies inside the output faces "
                                      f"directory {faces_dir}; refusing to risk overwriting inputs")
            plan.append((e, path, perr))
        else:
            plan.append((e, None, None))

    existing = _owned_outputs(faces_dir, manifest_out)
    if existing and cfg.existing_outputs == "fail":
        raise OutputExistsError(f"face-detection output already exists in {root}; use a different output_dir "
                                "or set existing_outputs to 'overwrite'")

    own_detector = detector is None
    det = detector if detector is not None else create_detector(cfg)      # before touching any old output
    written: List[Path] = []
    created_dirs = _missing_dirs(faces_dir) + _missing_dirs(meta_dir)
    try:
        faces_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)
        if existing:
            _remove_files(existing)           # old manifest first-class removed too: no stale manifest survives
            warnings.append(f"overwrote {len(existing)} existing output file(s); anything built from the old "
                            "detections (e.g. Module 4 output) is now stale")
        if src["processing_status"] == "partial":
            warnings.append("source preprocessing manifest has processing_status 'partial'; "
                            "frames that failed in Module 2 are recorded here as 'skipped'")

        records: List[dict] = []
        next_index = 0
        for entry, resolved, path_error in plan:
            try:
                rec, used = _process_frame(entry, resolved, path_error, det, cfg, faces_dir, next_index, written)
            except Exception as exc:
                logger.exception("unexpected error on frame %s", entry["frame_id"])
                rec, used = _failed(entry, f"unexpected error: {exc}"), 0
            next_index += used
            records.append(rec)

        n_ok = sum(r["status"] == "success" for r in records)
        n_failed = sum(r["status"] == "failed" for r in records)
        n_skipped = sum(r["status"] == "skipped" for r in records)
        total_faces = next_index
        status = "failed" if n_ok == 0 else ("partial" if (n_failed or n_skipped) else "complete")
        with_faces = sum(1 for r in records if r["status"] == "success" and r["num_detections"] > 0)
        rejected_totals = {k: sum(r["rejected"][k] for r in records) for k in ("invalid", "below_confidence", "below_min_size")}
        if n_failed:
            warnings.append(f"{n_failed} frame(s) failed during detection; see per-frame errors")
        if n_ok > 0 and total_faces == 0:
            warnings.append("no faces were detected in any frame; check the confidence threshold, the footage "
                            "and the model before relying on this run")

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "source_preprocessing_manifest": _relpath_posix(manifest_in, root),
            "detector_name": det.name,
            "detector_version": det.version,
            "detector_config": {**det.describe(), **cfg.pipeline_settings()},
            "processing_status": status,
            "input_frame_count": len(records),
            "frames_processed": n_ok,
            "total_faces_detected": total_faces,
            "frames": records,
            # --- additive fields ---
            "module": MODULE_NAME,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "opencv_version": cv2.__version__,
            "bbox_coordinate_space": "processed_image_pixels",
            "bbox_convention": BBOX_CONVENTION,
            "source_run_dir": _relpath_posix(run_dir, root),
            "source_processing_status": src["processing_status"],
            "source_video": src.get("source_video"),
            "source_video_id": src.get("source_video_id"),
            "frames_failed": n_failed,
            "frames_skipped": n_skipped,
            "frames_with_faces": with_faces,
            "frames_without_faces": n_ok - with_faces,
            "rejected_totals": rejected_totals,
            "warnings": warnings,
        }
        _write_json_atomic(manifest_out, manifest)
    except BaseException:
        _remove_files(written)
        _remove_files([manifest_out] if manifest_out.exists() else [])
        for d in reversed(created_dirs):
            try:
                d.rmdir()
            except OSError:
                pass
        raise
    finally:
        if own_detector:
            det.close()

    duration = round(time.perf_counter() - started, 3)
    logger.info("input=%d processed=%d failed=%d skipped=%d faces=%d status=%s duration=%.3fs run=%s",
                len(records), n_ok, n_failed, n_skipped, total_faces, status, duration, run_id)
    result = DetectionResult(
        status=status, run_id=run_id, output_root=root, faces_dir=faces_dir, manifest_path=manifest_out,
        detector_name=det.name, input_frame_count=len(records), frames_processed=n_ok,
        frames_failed=n_failed, frames_skipped=n_skipped, total_faces_detected=total_faces,
        duration_seconds=duration, warnings=warnings)
    if status == "failed":
        result.error = "no frame could be processed; see per-frame errors in the manifest"
        result.error_type = "NoFramesProcessedError"
    return result


# --------------------------------------------------------- consumer helper (Module 4)
def iter_detections(manifest: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    """Flatten the nested manifest into one dict per detection, carrying frame identity.

    This is the iteration pattern Module 4 should copy (it must not import this module).
    """
    for frame in manifest["frames"]:
        if frame.get("status") != "success":
            continue
        for det in frame["detections"]:
            yield {
                "detection_id": det["detection_id"],
                "frame_id": frame["frame_id"],
                "source_frame_index": frame["source_frame_index"],
                "timestamp_ms": frame["timestamp_ms"],
                "bbox_xyxy": det["bbox_xyxy"],
                "confidence": det["confidence"],
                "face_crop_path": det["face_crop_path"],
            }


# ------------------------------------------------------------------- verification
REQUIRED_MANIFEST_KEYS = (
    "schema_version", "run_id", "source_preprocessing_manifest", "detector_name", "detector_version",
    "detector_config", "processing_status", "input_frame_count", "frames_processed",
    "total_faces_detected", "frames")
REQUIRED_FRAME_KEYS = ("frame_id", "source_frame_index", "timestamp_ms", "processed_image_path", "status", "detections")
REQUIRED_DETECTION_KEYS = ("detection_id", "face_crop_path", "bbox_xyxy", "confidence", "crop_width", "crop_height")


def _crop_matches_region(crop: np.ndarray, region: np.ndarray) -> bool:
    """True if a saved crop is (a lossy-compressed copy of) the recorded image region.

    Lossless crops match exactly; JPEG crops differ slightly. A crop is flagged only when it differs
    substantially AND is uncorrelated with the region, so JPEG noise on busy images is not a false alarm
    while a wrong or swapped crop still is.
    """
    a, b = region.astype(np.float32), crop.astype(np.float32)
    if float(np.abs(a - b).mean()) <= 10.0:
        return True
    if a.std() < 1e-6 or b.std() < 1e-6:
        return False
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) >= 0.9


def verify_run(output_root: Any) -> List[str]:
    """Check a detection manifest against the filesystem and the source manifest (empty list = OK)."""
    root = Path(output_root)
    mp = root / METADATA_DIRNAME / MANIFEST_FILENAME
    if not mp.is_file():
        return [f"detection manifest not found: {mp}"]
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
    frames = m["frames"]
    if not isinstance(frames, list):
        return problems + ["frames must be a list"]
    cfg = m["detector_config"] if isinstance(m["detector_config"], dict) else {}
    threshold = cfg.get("confidence_threshold", 0.0)
    fmt = cfg.get("image_format", "jpg")

    statuses = [f.get("status") if isinstance(f, dict) else None for f in frames]
    n_ok, n_fail, n_skip = statuses.count("success"), statuses.count("failed"), statuses.count("skipped")
    if n_ok + n_fail + n_skip != len(frames):
        problems.append("a frame has a status other than success/failed/skipped")
    if m["input_frame_count"] != len(frames):
        problems.append("input_frame_count does not match number of frame entries")
    if m["frames_processed"] != n_ok:
        problems.append("frames_processed does not match the number of 'success' frames")
    expected = "failed" if n_ok == 0 else ("partial" if (n_fail or n_skip) else "complete")
    if m["processing_status"] != expected:
        problems.append(f"processing_status {m['processing_status']!r} inconsistent with frames (expected {expected!r})")

    src_by_id: Dict[str, dict] = {}
    try:
        src = json.loads(_locate(root, str(m["source_preprocessing_manifest"])).read_text(encoding="utf-8"))
        src_by_id = {r["frame_id"]: r for r in src["frames"]}
        if [r["frame_id"] for r in src["frames"]] != [f.get("frame_id") for f in frames if isinstance(f, dict)]:
            problems.append("frame ids/order differ from the source preprocessing manifest")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        problems.append(f"source preprocessing manifest could not be read: {m['source_preprocessing_manifest']}")
    src_run = _locate(root, str(m.get("source_run_dir", ".")))

    expected_idx = 0
    referenced = set()
    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            problems.append(f"frame #{i}: not an object")
            continue
        missing = [k for k in REQUIRED_FRAME_KEYS if k not in fr]
        if missing:
            problems.append(f"frame #{i}: missing keys {missing}")
            continue
        fid = fr["frame_id"]
        s = src_by_id.get(fid)
        if s is not None:
            for key in ("source_frame_index", "timestamp_ms", "processed_image_path"):
                if fr[key] != s.get(key):
                    problems.append(f"{fid}: {key} {fr[key]!r} differs from source manifest {s.get(key)!r}")
        if fr["status"] in ("failed", "skipped"):
            if not fr.get("error"):
                problems.append(f"{fid}: {fr['status']} frame has no error")
            if fr["detections"]:
                problems.append(f"{fid}: {fr['status']} frame must not have detections")
            continue
        img = None
        ip = _safe_join(src_run, str(fr["processed_image_path"]))
        if ip is None or not ip.is_file():
            problems.append(f"{fid}: processed image missing: {fr['processed_image_path']}")
        else:
            img = _decode(ip.read_bytes())
            if img is None:
                problems.append(f"{fid}: processed image unreadable")
            elif (img.shape[1], img.shape[0]) != (fr.get("image_width"), fr.get("image_height")):
                problems.append(f"{fid}: image size {img.shape[1]}x{img.shape[0]} != manifest "
                                f"{fr.get('image_width')}x{fr.get('image_height')}")
        if fr.get("num_detections") != len(fr["detections"]):
            problems.append(f"{fid}: num_detections does not match detections")
        for det in fr["detections"]:
            miss = [k for k in REQUIRED_DETECTION_KEYS if k not in det]
            if miss:
                problems.append(f"{fid}: detection missing keys {miss}")
                continue
            did = det["detection_id"]
            if did != f"DET_{expected_idx:06d}":
                problems.append(f"{did}: expected id DET_{expected_idx:06d} (ids must be sequential, no gaps/duplicates)")
            expected_idx += 1
            conf = det["confidence"]
            if not (isinstance(conf, numbers.Real) and 0.0 <= conf <= 1.0) or conf < threshold:
                problems.append(f"{did}: confidence {conf!r} invalid or below threshold {threshold}")
            box = det["bbox_xyxy"]
            if not (isinstance(box, list) and len(box) == 4 and all(_is_int(v) for v in box)):
                problems.append(f"{did}: bbox_xyxy must be four integers")
                continue
            if img is not None:
                h, w = img.shape[:2]
                if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                    problems.append(f"{did}: bbox {box} invalid or outside the {w}x{h} image")
            cb = det.get("crop_bbox_xyxy")
            if cb is not None:
                if not (cb[0] <= box[0] and cb[1] <= box[1] and cb[2] >= box[2] and cb[3] >= box[3]):
                    problems.append(f"{did}: crop_bbox_xyxy does not contain bbox_xyxy")
                if (cb[2] - cb[0], cb[3] - cb[1]) != (det["crop_width"], det["crop_height"]):
                    problems.append(f"{did}: crop dimensions do not match crop_bbox_xyxy")
            expected_path = f"{FACES_DIRNAME}/{did}.{fmt}"
            if det["face_crop_path"] != expected_path:
                problems.append(f"{did}: face_crop_path {det['face_crop_path']!r} != {expected_path!r}")
            cp = _safe_join(root, str(det["face_crop_path"]))
            if cp is None or not cp.is_file():
                problems.append(f"{did}: crop file missing: {det['face_crop_path']}")
                continue
            referenced.add(cp.name)
            crop = _decode(cp.read_bytes())
            if crop is None:
                problems.append(f"{did}: crop unreadable")
                continue
            if (crop.shape[1], crop.shape[0]) != (det["crop_width"], det["crop_height"]):
                problems.append(f"{did}: crop file size {crop.shape[1]}x{crop.shape[0]} != manifest "
                                f"{det['crop_width']}x{det['crop_height']}")
            elif img is not None and cb is not None and 0 <= cb[0] < cb[2] <= img.shape[1] and 0 <= cb[1] < cb[3] <= img.shape[0]:
                region = img[cb[1]:cb[3], cb[0]:cb[2]]
                if region.shape == crop.shape and not _crop_matches_region(crop, region):
                    problems.append(f"{did}: crop pixels do not match the recorded region of the processed image")
    if m["total_faces_detected"] != expected_idx:
        problems.append(f"total_faces_detected {m['total_faces_detected']} != number of detections {expected_idx}")
    fd = root / FACES_DIRNAME
    if fd.is_dir():
        orphans = sorted(p.name for p in fd.iterdir() if p.is_file() and DET_FILE_PATTERN.match(p.name)
                         and p.name not in referenced)
        if orphans:
            problems.append(f"crop files not referenced by the manifest: {orphans[:5]}")
    return problems


# ------------------------------------------------------------------ preview / checks
def make_preview(output_root: Any, max_frames: int = 6, tile_width: int = 640) -> Path:
    """Write ``preview/detections_preview.jpg``: frames with their boxes and IDs drawn (visual aid only)."""
    root = Path(output_root)
    try:
        m = json.loads((root / METADATA_DIRNAME / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DetectionError(f"cannot read detection manifest: {exc}") from exc
    ok = [f for f in m.get("frames", []) if f.get("status") == "success"]
    if not ok:
        raise DetectionError("no successfully processed frames to preview")
    with_faces = [f for f in ok if f["num_detections"] > 0]
    pool = with_faces if with_faces else ok
    n = max(1, min(int(max_frames), len(pool)))
    picks = sorted({int(round(x)) for x in np.linspace(0, len(pool) - 1, n)})
    src_run = _locate(root, str(m.get("source_run_dir", ".")))

    tiles = []
    for idx in picks:
        fr = pool[idx]
        img = _decode((src_run / PurePosixPath(fr["processed_image_path"])).read_bytes())
        if img is None:
            raise DetectionError(f"cannot read processed image for {fr['frame_id']}")
        s = tile_width / img.shape[1]
        tile = cv2.resize(img, (tile_width, max(1, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)
        for det in fr["detections"]:
            x1, y1, x2, y2 = (int(round(v * s)) for v in det["bbox_xyxy"])
            cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label, org = f"{det['detection_id']} {det['confidence']:.2f}", (x1, max(14, y1 - 6))
            cv2.putText(tile, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)     # outline
            cv2.putText(tile, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            for lx, ly in (det.get("landmarks_xy") or []):
                cv2.circle(tile, (int(round(lx * s)), int(round(ly * s))), 2, (0, 0, 255), -1)
        strip = np.full((26, tile.shape[1], 3), 30, dtype=np.uint8)
        cv2.putText(strip, f"{fr['frame_id']}  t={fr['timestamp_ms']} ms  faces={fr['num_detections']}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([strip, tile]))
    height = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, height - t.shape[0]), (0, 6), (0, 0)), constant_values=255) for t in tiles]
    rows = []
    for i in range(0, len(tiles), 2):
        row = tiles[i:i + 2]
        if len(row) == 1:
            row.append(np.full_like(row[0], 255))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    out_dir = root / PREVIEW_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / PREVIEW_FILENAME
    ok_enc, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok_enc:
        raise DetectionError("could not encode preview image")
    out.write_bytes(buf.tobytes())
    return out


def check_model(config: Any = None, image_path: Any = None) -> Dict[str, Any]:
    """Load the configured detector and run it once (on ``image_path`` or a blank image).

    Raises DetectorError/ConfigError on problems. Use it to verify a model download.
    """
    cfg = (config if isinstance(config, FaceDetectionConfig) else FaceDetectionConfig(**(config or {}))).validated()
    det = create_detector(cfg)
    try:
        if image_path is not None:
            p = Path(image_path)
            if not p.is_file():
                raise ConfigError(f"check image not found: {p}")
            img = _decode(p.read_bytes())
            if img is None:
                raise ConfigError(f"check image could not be decoded: {p}")
        else:
            img = np.full((240, 320, 3), 127, dtype=np.uint8)
        t0 = time.perf_counter()
        raw = det.detect(img)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        kept, rejected = _filter_detections(raw, img.shape[1], img.shape[0], cfg)
        return {"ok": True, "detector": det.name, "version": det.version, "opencv_version": cv2.__version__,
                "detector_config": det.describe(), "image": str(image_path) if image_path else "blank 320x240",
                "image_size": [int(img.shape[1]), int(img.shape[0])], "raw_detections": len(raw),
                "kept_detections": len(kept), "rejected": rejected,
                "confidences": [k["conf"] for k in kept], "boxes_xyxy": [k["bbox"] for k in kept],
                "inference_ms": ms}
    finally:
        det.close()


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face_detection.py",
        description="TRACE-AI Module 3: detect faces in Module 2's processed frames and save face crops.",
        epilog="Exit codes: 0 complete, 1 failed, 2 invalid arguments/config, 3 partial.")
    p.add_argument("--run-dir", help="directory containing Module 2's preprocessed/ and metadata/ (e.g. outputs/case01)")
    p.add_argument("--manifest", help="preprocessing manifest (default: <run-dir>/metadata/preprocessing_manifest.json)")
    p.add_argument("--output-dir", help="where to write faces/ and metadata/ (default: the run dir)")
    p.add_argument("--detector", default="yunet")
    p.add_argument("--model", help=f"path to the YuNet .onnx (else ${MODEL_ENV_VAR}, else models/{DEFAULT_MODEL_FILENAME})")
    p.add_argument("--confidence", type=float, default=0.7, help="confidence threshold (default 0.7)")
    p.add_argument("--nms", type=float, default=0.3, help="NMS threshold (default 0.3)")
    p.add_argument("--top-k", type=int, default=5000)
    p.add_argument("--min-face-size", type=int, default=20, help="min shorter side of a face box in px; 0 = off (default 20)")
    p.add_argument("--padding", type=float, default=0.15, help="crop padding ratio per side (default 0.15)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--image-format", default="jpg", choices=["jpg", "png"])
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--existing", default="fail", choices=list(EXISTING_POLICIES))
    p.add_argument("--preview", action="store_true", help="also write preview/detections_preview.jpg")
    p.add_argument("--preview-frames", type=int, default=6)
    p.add_argument("--verify-run", metavar="OUTPUT_ROOT", help="verify an existing detection output and exit")
    p.add_argument("--make-preview", metavar="OUTPUT_ROOT", help="build the preview image for an existing output and exit")
    p.add_argument("--check-model", action="store_true", help="load the detector and run it once, then exit")
    p.add_argument("--check-image", help="with --check-model: run on this image and report the faces found")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _config_from_args(args: argparse.Namespace) -> FaceDetectionConfig:
    return FaceDetectionConfig(
        detector=args.detector, model_path=args.model, confidence_threshold=args.confidence,
        nms_threshold=args.nms, top_k=args.top_k, min_face_size=args.min_face_size,
        crop_padding_ratio=args.padding, device=args.device, image_format=args.image_format,
        jpeg_quality=args.jpeg_quality, existing_outputs=args.existing)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    if args.verify_run:
        problems = verify_run(args.verify_run)
        print(json.dumps({"verified": not problems, "problems": problems}, indent=2))
        return 1 if problems else 0
    if args.make_preview:
        try:
            print(json.dumps({"preview_image": str(make_preview(args.make_preview, args.preview_frames))}, indent=2))
            return 0
        except DetectionError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
    if args.check_model:
        try:
            print(json.dumps(check_model(_config_from_args(args), args.check_image), indent=2))
            return 0
        except ConfigError as exc:
            print(json.dumps({"ok": False, "error": str(exc), "error_type": "ConfigError"}, indent=2))
            return 2
        except DetectionError as exc:
            print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, indent=2))
            return 1
    if not args.run_dir:
        parser.error("--run-dir is required (unless --verify-run, --make-preview or --check-model is used)")

    result = detect_faces(args.run_dir, args.manifest, args.output_dir, _config_from_args(args))
    payload = result.to_dict()
    if args.preview and result.manifest_path is not None and result.frames_processed > 0:
        try:
            payload["preview_image"] = str(make_preview(result.output_root, args.preview_frames))
        except DetectionError as exc:
            payload["preview_error"] = str(exc)
    print(json.dumps(payload, indent=2))
    if result.status == "complete":
        return 0
    if result.status == "partial":
        return 3
    return 2 if result.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
