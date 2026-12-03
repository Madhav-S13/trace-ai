"""TRACE-AI Module 2: video frame preprocessing.

Consumes Module 1's ``frame_manifest.json`` and produces standardised images for
downstream face detection, plus ``metadata/preprocessing_manifest.json``.

Scope: aspect-preserving resize and optional (off by default) denoise and
brightness/contrast adjustment. No face detection, embeddings, clustering or
identification. Original frames are only ever read, never modified. This module does
not import Module 1 or Module 3; the manifests are the contract.

Every ``frame_id``, ``source_frame_index`` and ``timestamp_ms`` is copied unchanged from
the input manifest. Timestamps are never recomputed or taken from filenames.
"""
from __future__ import annotations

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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    "PreprocessingConfig", "PreprocessingResult", "preprocess_frames", "verify_run",
    "make_comparison", "compute_target_size", "main",
    "PreprocessingError", "ConfigError", "ManifestError", "OutputExistsError",
]

SCHEMA_VERSION = "1.0"
SUPPORTED_SOURCE_SCHEMA_VERSIONS = ("1.0",)
MODULE_NAME = "preprocessing"

METADATA_DIRNAME = "metadata"
PREPROCESSED_DIRNAME = "preprocessed"
COMPARISON_DIRNAME = "comparison"
SOURCE_MANIFEST_FILENAME = "frame_manifest.json"
MANIFEST_FILENAME = "preprocessing_manifest.json"
COMPARISON_FILENAME = "before_after.jpg"

MAX_ALLOWED_DIMENSION = 16384
OPERATION_ORDER = ("resize", "denoise", "brightness_contrast")
EXISTING_POLICIES = ("fail", "skip", "overwrite")
RESIZE_POLICY = "preserve_aspect_ratio_no_upscale"
INTERPOLATION = "INTER_AREA"
DENOISE_METHOD = "fastNlMeansDenoisingColored(templateWindowSize=7, searchWindowSize=21)"
IMREAD_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION   # dimensions as stored

logger = logging.getLogger("trace_ai.preprocessing")


# --------------------------------------------------------------------------- errors
class PreprocessingError(Exception):
    """Base class for expected, reportable failures."""


class ConfigError(PreprocessingError):
    """Invalid configuration or arguments."""


class ManifestError(PreprocessingError):
    """The input frame manifest is missing, unreadable or violates the contract."""


class OutputExistsError(PreprocessingError):
    """Preprocessing output already exists and the policy is 'fail'."""


# ------------------------------------------------------------------- configuration
def _opt_dimension(name: str, v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not 1 <= int(v) <= MAX_ALLOWED_DIMENSION:
        raise ConfigError(f"{name} must be None or an integer in 1..{MAX_ALLOWED_DIMENSION}, got {v!r}")
    return int(v)


def _bounded_real(name: str, v: Any, lo: float, hi: float, lo_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
        raise ConfigError(f"{name} must be a finite number, got {v!r}")
    v = float(v)
    if (v <= lo if lo_open else v < lo) or v > hi:
        raise ConfigError(f"{name} must be in {'(' if lo_open else '['}{lo}, {hi}], got {v!r}")
    return v


@dataclass
class PreprocessingConfig:
    """Preprocessing settings. Enhancement is OFF by default.

    ``max_width`` / ``max_height``: images larger than these are scaled down with the
    aspect ratio preserved; smaller images are never upscaled. ``None`` = no limit on
    that axis. Operation order when enabled: resize -> denoise -> brightness_contrast.
    """
    max_width: Optional[int] = 1280
    max_height: Optional[int] = 720
    brightness_contrast: bool = False
    contrast_alpha: float = 1.0        # multiplier, 0.1..5.0
    brightness_beta: float = 0.0       # additive offset, -255..255
    denoise: bool = False
    denoise_strength: float = 3.0      # h for fastNlMeansDenoisingColored, (0, 30]
    image_format: str = "jpg"          # "jpg" or "png"
    jpeg_quality: int = 95
    existing_outputs: str = "fail"     # "fail" | "skip" | "overwrite"

    def validated(self) -> "PreprocessingConfig":
        for flag in ("brightness_contrast", "denoise"):
            if not isinstance(getattr(self, flag), bool):
                raise ConfigError(f"{flag} must be a bool, got {getattr(self, flag)!r}")
        fmt = str(self.image_format).lower().lstrip(".")
        fmt = "jpg" if fmt == "jpeg" else fmt
        if fmt not in ("jpg", "png"):
            raise ConfigError(f"image_format must be 'jpg' or 'png', got {self.image_format!r}")
        q = self.jpeg_quality
        if isinstance(q, bool) or not isinstance(q, numbers.Integral) or not 1 <= int(q) <= 100:
            raise ConfigError(f"jpeg_quality must be an integer in 1..100, got {q!r}")
        if self.existing_outputs not in EXISTING_POLICIES:
            raise ConfigError(f"existing_outputs must be one of {EXISTING_POLICIES}, got {self.existing_outputs!r}")
        return dataclasses.replace(
            self,
            max_width=_opt_dimension("max_width", self.max_width),
            max_height=_opt_dimension("max_height", self.max_height),
            contrast_alpha=_bounded_real("contrast_alpha", self.contrast_alpha, 0.1, 5.0),
            brightness_beta=_bounded_real("brightness_beta", self.brightness_beta, -255.0, 255.0),
            denoise_strength=_bounded_real("denoise_strength", self.denoise_strength, 0.0, 30.0, lo_open=True),
            image_format=fmt, jpeg_quality=int(q))

    def settings(self) -> Dict[str, Any]:
        """Settings that affect output pixels; recorded in the manifest."""
        return {
            "max_width": self.max_width,
            "max_height": self.max_height,
            "resize_policy": RESIZE_POLICY,
            "interpolation": INTERPOLATION,
            "brightness_contrast": {"enabled": self.brightness_contrast,
                                    "contrast_alpha": self.contrast_alpha,
                                    "brightness_beta": self.brightness_beta},
            "denoise": {"enabled": self.denoise, "strength": self.denoise_strength,
                        "method": DENOISE_METHOD},
            "operation_order": list(OPERATION_ORDER),
            "image_format": self.image_format,
            "jpeg_quality": self.jpeg_quality,
        }


@dataclass
class PreprocessingResult:
    status: str                          # "complete" | "partial" | "failed"
    run_id: Optional[str] = None
    output_root: Optional[Path] = None
    preprocessed_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    input_frame_count: int = 0
    processed_frame_count: int = 0
    failed_frame_count: int = 0
    reused_frame_count: int = 0
    duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    error_type: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status in ("complete", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("output_root", "preprocessed_dir", "manifest_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


# ------------------------------------------------------------------ pure helpers
def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def compute_target_size(width: int, height: int, max_width: Optional[int],
                        max_height: Optional[int]) -> Tuple[int, int]:
    """Aspect-preserving size within the limits. Never upscales, never stretches."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    scale = 1.0
    if max_width is not None:
        scale = min(scale, max_width / width)
    if max_height is not None:
        scale = min(scale, max_height / height)
    if scale >= 1.0:
        return width, height
    new_w = max(1, _round_half_up(width * scale))
    new_h = max(1, _round_half_up(height * scale))
    if max_width is not None:
        new_w = min(new_w, max_width)
    if max_height is not None:
        new_h = min(new_h, max_height)
    return new_w, new_h


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relpath_posix(target: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:                      # e.g. different drives on Windows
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


def _input_format(path: Path) -> Optional[str]:
    return {".jpg": "jpg", ".jpeg": "jpg", ".png": "png"}.get(path.suffix.lower())


def _owned_outputs(preprocessed_dir: Path, manifest_path: Path) -> List[Path]:
    found: List[Path] = []
    if preprocessed_dir.is_dir():
        found += [p for p in preprocessed_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in (".jpg", ".png")]
    if manifest_path.exists():
        found.append(manifest_path)
    return found


def _remove_files(paths: Sequence[Path]) -> None:
    for p in paths:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("could not remove %s: %s", p, exc)


# ---------------------------------------------------------- input manifest loading
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _load_source_manifest(path: Path, fmt: str) -> dict:
    """Load and validate Module 1's manifest. Raises ManifestError on contract violations."""
    if not path.is_file():
        raise ManifestError(f"frame manifest not found: {path}")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"frame manifest unreadable or not valid JSON: {exc}") from exc
    if not isinstance(m, dict):
        raise ManifestError("frame manifest root must be a JSON object")
    for key in ("schema_version", "run_id", "extraction_status", "frames"):
        if key not in m:
            raise ManifestError(f"frame manifest is missing required key '{key}'")
    if m["schema_version"] not in SUPPORTED_SOURCE_SCHEMA_VERSIONS:
        raise ManifestError(
            f"unsupported frame manifest schema_version {m['schema_version']!r}; "
            f"supported: {SUPPORTED_SOURCE_SCHEMA_VERSIONS}")
    if m["extraction_status"] not in ("success", "partial"):
        raise ManifestError(f"frame manifest extraction_status {m['extraction_status']!r} is not usable")
    if not isinstance(m["run_id"], str) or not m["run_id"]:
        raise ManifestError("frame manifest run_id must be a non-empty string")
    frames = m["frames"]
    if not isinstance(frames, list) or not frames:
        raise ManifestError("frame manifest has no frames")
    ids, paths, names = set(), set(), set()
    for i, rec in enumerate(frames):
        if not isinstance(rec, dict):
            raise ManifestError(f"frames[{i}] is not an object")
        for key in ("frame_id", "source_frame_index", "timestamp_ms", "image_path"):
            if key not in rec:
                raise ManifestError(f"frames[{i}] is missing required key '{key}'")
        if not isinstance(rec["frame_id"], str) or not rec["frame_id"]:
            raise ManifestError(f"frames[{i}].frame_id must be a non-empty string")
        if not _is_int(rec["source_frame_index"]) or rec["source_frame_index"] < 0:
            raise ManifestError(f"frames[{i}].source_frame_index must be an integer >= 0")
        if not _is_int(rec["timestamp_ms"]) or rec["timestamp_ms"] < 0:
            raise ManifestError(f"frames[{i}].timestamp_ms must be an integer >= 0")
        if not isinstance(rec["image_path"], str) or not rec["image_path"].strip():
            raise ManifestError(f"frames[{i}].image_path must be a non-empty string")
        if rec["frame_id"] in ids:
            raise ManifestError(f"duplicate frame_id {rec['frame_id']}")
        if rec["image_path"] in paths:
            raise ManifestError(f"duplicate image_path {rec['image_path']}")
        name = _output_name(rec["image_path"], fmt)
        if name in names:
            raise ManifestError(f"two frames would produce the same output file name {name}")
        ids.add(rec["frame_id"]); paths.add(rec["image_path"]); names.add(name)
    return m


def _output_name(image_path: str, fmt: str) -> str:
    stem = PurePosixPath(image_path.replace("\\", "/")).stem
    return f"{stem}.{fmt}"


def _resolve_input_image(run_dir: Path, image_path: str) -> Tuple[Optional[Path], Optional[str]]:
    """Resolve a manifest-relative path safely. Returns (path, error_reason)."""
    norm = image_path.replace("\\", "/")
    rel = PurePosixPath(norm)
    if rel.is_absolute() or re.match(r"^[A-Za-z]:", norm) or ".." in rel.parts:
        return None, f"unsafe image_path (must be relative, inside the run directory): {image_path}"
    candidate = run_dir.joinpath(*rel.parts)
    try:
        candidate.resolve().relative_to(run_dir.resolve())
    except ValueError:
        return None, f"image_path resolves outside the run directory: {image_path}"
    return candidate, None


# ------------------------------------------------------------ record construction
def _frame_record(entry: dict, *, status: str, processed_path: Optional[str] = None,
                  ow: Optional[int] = None, oh: Optional[int] = None,
                  pw: Optional[int] = None, ph: Optional[int] = None,
                  ops: Optional[List[str]] = None, error: Optional[str] = None,
                  sha: Optional[str] = None, reused: bool = False,
                  warnings: Optional[List[str]] = None) -> dict:
    rec = {
        "frame_id": entry["frame_id"],
        "source_frame_index": entry["source_frame_index"],
        "timestamp_ms": entry["timestamp_ms"],
        "original_image_path": entry["image_path"],
        "processed_image_path": processed_path,
        "original_width": ow,
        "original_height": oh,
        "processed_width": pw,
        "processed_height": ph,
        "operations_applied": ops or [],
        "status": status,
    }
    if error is not None:
        rec["error"] = error
    rec["original_sha256"] = sha
    rec["reused_existing_output"] = reused
    rec["warnings"] = warnings or []
    return rec


def _failed(entry: dict, error: str, **kw: Any) -> dict:
    logger.warning("frame %s failed: %s", entry["frame_id"], error)
    return _frame_record(entry, status="failed", error=error, **kw)


def _try_reuse(prev: Optional[dict], sha: str, dest: Path, rel_out: str) -> Optional[dict]:
    """Return the previous record if its output is still valid for these exact inputs."""
    if not prev or prev.get("status") != "success":
        return None
    if prev.get("original_sha256") != sha or prev.get("processed_image_path") != rel_out:
        return None
    try:
        img = _decode(dest.read_bytes())
    except OSError:
        return None
    if img is None or (img.shape[1], img.shape[0]) != (prev.get("processed_width"), prev.get("processed_height")):
        return None
    return prev


def _process_entry(entry: dict, resolved: Optional[Path], path_error: Optional[str],
                   preprocessed_dir: Path, cfg: PreprocessingConfig, prev: Optional[dict],
                   written: List[Path]) -> dict:
    if path_error:
        return _failed(entry, path_error)
    try:
        raw = resolved.read_bytes()
    except FileNotFoundError:
        return _failed(entry, f"input image not found: {entry['image_path']}")
    except OSError as exc:
        return _failed(entry, f"could not read input image: {exc}")
    if not raw:
        return _failed(entry, "input image is empty (0 bytes)")
    sha = _sha256_bytes(raw)
    img = _decode(raw)
    if img is None:
        return _failed(entry, "input image could not be decoded (corrupt or unsupported format)", sha=sha)

    oh, ow = img.shape[:2]
    warnings: List[str] = []
    for key, actual in (("width", ow), ("height", oh)):
        declared = entry.get(key)
        if _is_int(declared) and declared != actual:
            warnings.append(f"decoded {key} {actual} differs from frame manifest {key} {declared}")

    name = _output_name(entry["image_path"], cfg.image_format)
    rel_out = f"{PREPROCESSED_DIRNAME}/{name}"
    dest = preprocessed_dir / name

    reused = _try_reuse(prev, sha, dest, rel_out)
    if reused is not None:
        return _frame_record(
            entry, status="success", processed_path=rel_out, ow=ow, oh=oh,
            pw=reused["processed_width"], ph=reused["processed_height"],
            ops=list(reused.get("operations_applied", [])), sha=sha, reused=True, warnings=warnings)

    ops: List[str] = []
    out = img
    new_w, new_h = compute_target_size(ow, oh, cfg.max_width, cfg.max_height)
    if (new_w, new_h) != (ow, oh):
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ops.append("resize")
    if cfg.denoise:
        h = cfg.denoise_strength
        out = cv2.fastNlMeansDenoisingColored(out, None, h, h, 7, 21)
        ops.append("denoise")
    if cfg.brightness_contrast:
        if cfg.contrast_alpha == 1.0 and cfg.brightness_beta == 0.0:
            warnings.append("brightness_contrast enabled but alpha=1.0 and beta=0.0 is a no-op; skipped")
        else:
            out = cv2.convertScaleAbs(out, alpha=cfg.contrast_alpha, beta=cfg.brightness_beta)
            ops.append("brightness_contrast")

    if not ops and _input_format(resolved) == cfg.image_format:
        payload = raw                       # nothing to change: byte-identical copy, no re-encoding loss
    else:
        params = ([cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality] if cfg.image_format == "jpg"
                  else [cv2.IMWRITE_PNG_COMPRESSION, 3])
        ok, buf = cv2.imencode("." + cfg.image_format, out, params)
        if not ok:
            return _failed(entry, "could not encode processed image", ow=ow, oh=oh, sha=sha, warnings=warnings)
        payload = buf.tobytes()
    try:
        dest.write_bytes(payload)
        written.append(dest)
        if dest.stat().st_size != len(payload):
            raise OSError("written file size does not match expected size")
    except OSError as exc:
        dest.unlink(missing_ok=True)
        return _failed(entry, f"could not write processed image: {exc}", ow=ow, oh=oh, sha=sha, warnings=warnings)

    ph, pw = out.shape[:2]
    return _frame_record(entry, status="success", processed_path=rel_out, ow=ow, oh=oh,
                         pw=int(pw), ph=int(ph), ops=ops, sha=sha, warnings=warnings)


# ------------------------------------------------------------------- main entry
def preprocess_frames(run_dir: Any, frame_manifest_path: Any = None, output_dir: Any = None,
                      config: Any = None) -> PreprocessingResult:
    """Preprocess the frames listed in Module 1's manifest. Never raises for expected failures.

    ``output_dir`` defaults to ``run_dir``. ``config`` is a PreprocessingConfig, a mapping of
    its fields, or None for defaults. Returns status ``complete`` / ``partial`` / ``failed``.
    """
    started = time.perf_counter()
    run_id: Optional[str] = None
    root: Optional[Path] = None
    try:
        if config is None:
            config = PreprocessingConfig()
        elif isinstance(config, Mapping):
            try:
                config = PreprocessingConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, PreprocessingConfig):
            raise ConfigError("config must be a PreprocessingConfig, a mapping, or None")
        cfg = config.validated()
        if run_dir is None or str(run_dir).strip() == "":
            raise ConfigError("run_dir is required")
        run_path = Path(run_dir)
        if not run_path.is_dir():
            raise ConfigError(f"run_dir does not exist or is not a directory: {run_path}")
        root = Path(output_dir) if output_dir is not None and str(output_dir).strip() else run_path
        manifest_in = (Path(frame_manifest_path) if frame_manifest_path is not None
                       else run_path / METADATA_DIRNAME / SOURCE_MANIFEST_FILENAME)
        return _preprocess(run_path, manifest_in, root, cfg, started)
    except PreprocessingError as exc:
        logger.error("preprocessing failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:
        logger.exception("unexpected error during preprocessing")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return PreprocessingResult(status="failed", run_id=run_id, output_root=root,
                               duration_seconds=round(time.perf_counter() - started, 3),
                               error=err, error_type=err_type)


def _load_previous(manifest_path: Path, settings: dict, warnings: List[str]) -> Dict[str, dict]:
    """Records from an earlier run usable for 'skip', or {} if that run is not comparable."""
    try:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        same = (prev.get("preprocessing_config") == json.loads(json.dumps(settings))
                and prev.get("opencv_version") == cv2.__version__)
        if not same:
            warnings.append("existing output was made with different settings or OpenCV version; reprocessing all frames")
            return {}
        return {r["frame_id"]: r for r in prev.get("frames", []) if isinstance(r, dict) and "frame_id" in r}
    except (OSError, ValueError, AttributeError, TypeError):
        warnings.append("existing preprocessing manifest unreadable; reprocessing all frames")
        return {}


def _preprocess(run_dir: Path, manifest_in: Path, root: Path, cfg: PreprocessingConfig,
                started: float) -> PreprocessingResult:
    warnings: List[str] = []
    src = _load_source_manifest(manifest_in, cfg.image_format)
    run_id = src["run_id"]
    entries: List[dict] = src["frames"]

    preprocessed_dir = root / PREPROCESSED_DIRNAME
    meta_dir = root / METADATA_DIRNAME
    manifest_out = meta_dir / MANIFEST_FILENAME

    plan = [(e, *_resolve_input_image(run_dir, e["image_path"])) for e in entries]
    pre_resolved = preprocessed_dir.resolve()
    for e, path, _ in plan:
        if path is not None:
            try:
                path.resolve().relative_to(pre_resolved)
            except ValueError:
                continue
            raise ConfigError(
                f"input image {e['image_path']} lies inside the output directory {preprocessed_dir}; "
                "refusing to risk modifying original frames")

    existing = _owned_outputs(preprocessed_dir, manifest_out)
    if existing and cfg.existing_outputs == "fail":
        raise OutputExistsError(
            f"preprocessing output already exists in {root}; use a different output_dir or set "
            "existing_outputs to 'skip' or 'overwrite'")

    settings = cfg.settings()
    previous: Dict[str, dict] = {}
    if existing and cfg.existing_outputs == "skip" and manifest_out.exists():
        previous = _load_previous(manifest_out, settings, warnings)

    created_dirs = _missing_dirs(preprocessed_dir) + _missing_dirs(meta_dir)
    written: List[Path] = []
    try:
        preprocessed_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)
        if existing:
            # Invalidate the old manifest first: a manifest must only exist if it is complete.
            _remove_files([manifest_out])
            if cfg.existing_outputs == "overwrite":
                _remove_files([p for p in existing if p != manifest_out])
                warnings.append(f"overwrote {len(existing)} existing output file(s); anything built from "
                                "the old preprocessing output (e.g. later modules) is now stale")
        if src["extraction_status"] == "partial":
            warnings.append("source frame manifest has extraction_status 'partial'; "
                            "the video may not have been fully extracted")

        records: List[dict] = []
        for entry, resolved, path_error in plan:
            try:
                rec = _process_entry(entry, resolved, path_error, preprocessed_dir, cfg,
                                     previous.get(entry["frame_id"]), written)
            except Exception as exc:     # one bad frame must not stop the run
                logger.exception("unexpected error on frame %s", entry["frame_id"])
                rec = _failed(entry, f"unexpected error: {exc}")
            records.append(rec)

        n_ok = sum(r["status"] == "success" for r in records)
        n_failed = len(records) - n_ok
        n_reused = sum(bool(r["reused_existing_output"]) for r in records)
        status = "failed" if n_ok == 0 else ("partial" if n_failed else "complete")

        referenced = {PurePosixPath(r["processed_image_path"]).name for r in records if r["status"] == "success"}
        stale = [p for p in _owned_outputs(preprocessed_dir, manifest_out)
                 if p != manifest_out and p.name not in referenced]
        _remove_files(stale)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "source_manifest_path": _relpath_posix(manifest_in, root),
            "preprocessing_config": settings,
            "processing_status": status,
            "input_frame_count": len(records),
            "processed_frame_count": n_ok,
            "failed_frame_count": n_failed,
            "frames": records,
            # --- additive fields ---
            "module": MODULE_NAME,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "opencv_version": cv2.__version__,
            "path_base": ("processed_image_path is relative to the output root (the directory containing "
                          "'metadata/'); original_image_path is relative to source_run_dir, which is itself "
                          "relative to the output root"),
            "source_run_dir": _relpath_posix(run_dir, root),
            "source_extraction_status": src["extraction_status"],
            "source_video": src.get("source_video"),
            "source_video_id": src.get("source_video_id"),
            "reused_frame_count": n_reused,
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

    duration = round(time.perf_counter() - started, 3)
    logger.info("input=%d processed=%d failed=%d reused=%d status=%s duration=%.3fs run=%s",
                len(records), n_ok, n_failed, n_reused, status, duration, run_id)
    result = PreprocessingResult(
        status=status, run_id=run_id, output_root=root, preprocessed_dir=preprocessed_dir,
        manifest_path=manifest_out, input_frame_count=len(records), processed_frame_count=n_ok,
        failed_frame_count=n_failed, reused_frame_count=n_reused, duration_seconds=duration,
        warnings=warnings)
    if status == "failed":
        result.error = "no frame could be processed; see per-frame errors in the manifest"
        result.error_type = "NoFramesProcessedError"
    return result


# ------------------------------------------------------------------- verification
REQUIRED_MANIFEST_KEYS = (
    "schema_version", "run_id", "source_manifest_path", "preprocessing_config", "processing_status",
    "input_frame_count", "processed_frame_count", "failed_frame_count", "frames")
REQUIRED_FRAME_KEYS = (
    "frame_id", "source_frame_index", "timestamp_ms", "original_image_path", "processed_image_path",
    "original_width", "original_height", "processed_width", "processed_height",
    "operations_applied", "status")


def _safe_join(base: Path, rel: str) -> Optional[Path]:
    norm = rel.replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or re.match(r"^[A-Za-z]:", norm) or ".." in p.parts:
        return None
    return base.joinpath(*p.parts)


def _locate(root: Path, rel_or_abs: str) -> Path:
    """Locate the source manifest / run dir recorded by this module (trusted, may contain '..')."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else root / p


def verify_run(output_root: Any, check_originals: bool = True) -> List[str]:
    """Check a preprocessing manifest against the filesystem and the source manifest.

    Returns a list of problems (empty = OK). With ``check_originals`` it also proves the
    original frames still match the SHA-256 recorded at processing time.
    """
    root = Path(output_root)
    mp = root / METADATA_DIRNAME / MANIFEST_FILENAME
    if not mp.is_file():
        return [f"preprocessing manifest not found: {mp}"]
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
    statuses = [r.get("status") if isinstance(r, dict) else None for r in frames]
    n_ok, n_fail = statuses.count("success"), statuses.count("failed")
    if m["input_frame_count"] != len(frames):
        problems.append("input_frame_count does not match number of frame records")
    if m["processed_frame_count"] != n_ok or m["failed_frame_count"] != n_fail:
        problems.append("processed/failed counts do not match frame record statuses")
    if n_ok + n_fail != len(frames):
        problems.append("a frame record has a status other than 'success' or 'failed'")
    expected_status = "failed" if n_ok == 0 else ("partial" if n_fail else "complete")
    if m["processing_status"] != expected_status:
        problems.append(f"processing_status {m['processing_status']!r} inconsistent with records "
                        f"(expected {expected_status!r})")

    cfg = m["preprocessing_config"] if isinstance(m["preprocessing_config"], dict) else {}
    max_w, max_h = cfg.get("max_width"), cfg.get("max_height")

    src_by_id: Dict[str, dict] = {}
    # These two fields locate the source (may legitimately contain '..' when output_dir != run_dir)
    src_path = _locate(root, str(m["source_manifest_path"]))
    try:
        src = json.loads(src_path.read_text(encoding="utf-8"))
        src_frames = src["frames"]
        src_by_id = {r["frame_id"]: r for r in src_frames}
        if [r["frame_id"] for r in src_frames] != [r.get("frame_id") for r in frames if isinstance(r, dict)]:
            problems.append("frame ids/order differ from the source frame manifest")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        problems.append(f"source frame manifest could not be read: {m['source_manifest_path']}")

    src_run = _locate(root, str(m.get("source_run_dir", ".")))
    for i, rec in enumerate(frames):
        if not isinstance(rec, dict):
            problems.append(f"frame #{i}: not an object")
            continue
        missing = [k for k in REQUIRED_FRAME_KEYS if k not in rec]
        if missing:
            problems.append(f"frame #{i}: missing keys {missing}")
            continue
        fid = rec["frame_id"]
        s = src_by_id.get(fid)
        if s is not None:
            for a, b in (("source_frame_index", "source_frame_index"), ("timestamp_ms", "timestamp_ms"),
                         ("original_image_path", "image_path")):
                if rec[a] != s.get(b):
                    problems.append(f"{fid}: {a} {rec[a]!r} differs from source manifest {s.get(b)!r}")
        if rec["status"] == "failed":
            if not rec.get("error"):
                problems.append(f"{fid}: failed record has no error")
            if rec["processed_image_path"] is not None:
                problems.append(f"{fid}: failed record must have processed_image_path null")
            continue
        if rec["status"] != "success":
            continue
        bad_ops = [o for o in rec["operations_applied"] if o not in OPERATION_ORDER]
        if bad_ops:
            problems.append(f"{fid}: unknown operations {bad_ops}")
        out_path = _safe_join(root, str(rec["processed_image_path"]))
        if out_path is None:
            problems.append(f"{fid}: processed_image_path must be relative: {rec['processed_image_path']}")
        elif not out_path.is_file():
            problems.append(f"{fid}: processed image missing: {rec['processed_image_path']}")
        else:
            img = _decode(out_path.read_bytes())
            if img is None:
                problems.append(f"{fid}: processed image unreadable")
            elif (img.shape[1], img.shape[0]) != (rec["processed_width"], rec["processed_height"]):
                problems.append(f"{fid}: processed image size {img.shape[1]}x{img.shape[0]} != manifest "
                                f"{rec['processed_width']}x{rec['processed_height']}")
        try:
            exp = compute_target_size(rec["original_width"], rec["original_height"], max_w, max_h)
            if exp != (rec["processed_width"], rec["processed_height"]):
                problems.append(f"{fid}: processed size {rec['processed_width']}x{rec['processed_height']} "
                                f"is not the aspect-preserving size {exp[0]}x{exp[1]}")
        except (ValueError, TypeError):
            problems.append(f"{fid}: invalid original/processed dimensions")
        if check_originals:
            orig = _safe_join(src_run, str(rec["original_image_path"]))
            if orig is None or not orig.is_file():
                problems.append(f"{fid}: original frame missing: {rec['original_image_path']}")
            elif rec.get("original_sha256") and _sha256_bytes(orig.read_bytes()) != rec["original_sha256"]:
                problems.append(f"{fid}: original frame has CHANGED since preprocessing (SHA-256 mismatch)")
    return problems


# --------------------------------------------------------- before/after comparison
def make_comparison(output_root: Any, num_pairs: int = 3, tile_height: int = 360) -> Path:
    """Write ``comparison/before_after.jpg``: original | processed rows for a few frames.

    A visual aid for demonstrations only. It does not show that preprocessing improves
    detection or recognition.
    """
    root = Path(output_root)
    mp = root / METADATA_DIRNAME / MANIFEST_FILENAME
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreprocessingError(f"cannot read preprocessing manifest: {exc}") from exc
    ok = [r for r in m.get("frames", []) if r.get("status") == "success"]
    if not ok:
        raise PreprocessingError("no successfully processed frames to compare")
    num_pairs = max(1, min(int(num_pairs), len(ok)))
    picks = sorted({int(round(x)) for x in np.linspace(0, len(ok) - 1, num_pairs)})
    src_run = _locate(root, str(m.get("source_run_dir", ".")))

    def label(img: np.ndarray, lines: List[str]) -> np.ndarray:
        strip = np.full((22 * len(lines) + 8, img.shape[1], 3), 30, dtype=np.uint8)
        for k, text in enumerate(lines):
            cv2.putText(strip, text, (6, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([strip, img])

    def fit(img: np.ndarray) -> np.ndarray:
        s = tile_height / img.shape[0]
        return cv2.resize(img, (max(1, int(round(img.shape[1] * s))), tile_height), interpolation=cv2.INTER_AREA)

    rows = []
    for idx in picks:
        r = ok[idx]
        orig = _decode((src_run / PurePosixPath(r["original_image_path"].replace("\\", "/"))).read_bytes())
        proc = _decode((root / PurePosixPath(r["processed_image_path"])).read_bytes())
        if orig is None or proc is None:
            raise PreprocessingError(f"cannot read images for {r['frame_id']}")
        ops = ", ".join(r["operations_applied"]) or "none (copied unchanged)"
        left = label(fit(orig), [f"ORIGINAL {r['original_width']}x{r['original_height']}",
                                 f"{r['frame_id']}  t={r['timestamp_ms']} ms"])
        right = label(fit(proc), [f"PROCESSED {r['processed_width']}x{r['processed_height']}",
                                  f"ops: {ops}"])
        rows.append(np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right]))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    sheet = np.vstack(rows)
    if sheet.shape[1] > 1800:
        s = 1800 / sheet.shape[1]
        sheet = cv2.resize(sheet, (1800, int(sheet.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out_dir = root / COMPARISON_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / COMPARISON_FILENAME
    ok_enc, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok_enc:
        raise PreprocessingError("could not encode comparison image")
    out.write_bytes(buf.tobytes())
    return out


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preprocessing.py",
        description="TRACE-AI Module 2: preprocess frames listed in Module 1's frame manifest.",
        epilog="Exit codes: 0 complete, 1 failed, 2 invalid arguments/config, 3 partial.")
    p.add_argument("--run-dir", help="run directory produced by Module 1 (e.g. outputs/case01)")
    p.add_argument("--manifest", help="frame manifest path (default: <run-dir>/metadata/frame_manifest.json)")
    p.add_argument("--output-dir", help="where to write preprocessed/ and metadata/ (default: the run dir)")
    p.add_argument("--max-width", type=int, default=1280, help="max width in px; 0 = no limit (default 1280)")
    p.add_argument("--max-height", type=int, default=720, help="max height in px; 0 = no limit (default 720)")
    p.add_argument("--brightness-contrast", action="store_true", help="enable brightness/contrast adjustment")
    p.add_argument("--contrast-alpha", type=float, default=1.0, help="contrast multiplier (default 1.0)")
    p.add_argument("--brightness-beta", type=float, default=0.0, help="brightness offset (default 0)")
    p.add_argument("--denoise", action="store_true", help="enable denoising (slow on large images)")
    p.add_argument("--denoise-strength", type=float, default=3.0, help="denoise strength h (default 3.0)")
    p.add_argument("--image-format", default="jpg", choices=["jpg", "png"])
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--existing", default="fail", choices=list(EXISTING_POLICIES),
                   help="what to do if outputs already exist (default: fail)")
    p.add_argument("--compare", action="store_true", help="also write comparison/before_after.jpg")
    p.add_argument("--pairs", type=int, default=3, help="frames shown in the comparison (default 3)")
    p.add_argument("--verify-run", metavar="OUTPUT_ROOT", help="verify an existing preprocessing output and exit")
    p.add_argument("--make-comparison", metavar="OUTPUT_ROOT", help="build the before/after image for an existing output and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    if args.verify_run:
        problems = verify_run(args.verify_run)
        print(json.dumps({"verified": not problems, "problems": problems}, indent=2))
        return 1 if problems else 0
    if args.make_comparison:
        try:
            print(json.dumps({"comparison_image": str(make_comparison(args.make_comparison, args.pairs))}, indent=2))
            return 0
        except PreprocessingError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
    if not args.run_dir:
        parser.error("--run-dir is required (unless --verify-run or --make-comparison is used)")

    cfg = PreprocessingConfig(
        max_width=args.max_width or None, max_height=args.max_height or None,
        brightness_contrast=args.brightness_contrast, contrast_alpha=args.contrast_alpha,
        brightness_beta=args.brightness_beta, denoise=args.denoise, denoise_strength=args.denoise_strength,
        image_format=args.image_format, jpeg_quality=args.jpeg_quality, existing_outputs=args.existing)
    result = preprocess_frames(args.run_dir, args.manifest, args.output_dir, cfg)
    payload = result.to_dict()
    if args.compare and result.manifest_path is not None and result.processed_frame_count > 0:
        try:
            payload["comparison_image"] = str(make_comparison(result.output_root, args.pairs))
        except PreprocessingError as exc:
            payload["comparison_error"] = str(exc)
    print(json.dumps(payload, indent=2))
    if result.status == "complete":
        return 0
    if result.status == "partial":
        return 3
    return 2 if result.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
