"""TRACE-AI Module 1: CCTV frame extraction.

Reads a local video, samples frames at a deterministic interval, saves them as
images and writes ``metadata/frame_manifest.json`` so later modules can trace every
frame back to its source video, frame index and (nominal) timestamp.

This module ONLY extracts frames. It performs no enhancement, detection,
recognition, clustering or reporting, and it does not import any other module.

Timestamps are NOMINAL: ``source_frame_index / video_fps`` from container
metadata. They are not capture times and assume a constant frame rate.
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
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, List, Mapping, Optional, Sequence

import cv2
import numpy as np

__all__ = [
    "ExtractionConfig", "ExtractionResult", "extract_frames", "verify_run",
    "compute_sampling_interval_frames", "compute_timestamp_ms", "main",
    "ExtractionError", "ConfigError", "VideoNotFoundError", "UnsupportedFormatError",
    "VideoOpenError", "VideoMetadataError", "NoFramesExtractedError", "RunExistsError",
]

SCHEMA_VERSION = "1.0"
MODULE_NAME = "frame_extraction"
DEFAULT_SUPPORTED_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm")
DEFAULT_OUTPUT_DIR = "outputs"

FRAMES_DIRNAME = "frames"
METADATA_DIRNAME = "metadata"
MANIFEST_FILENAME = "frame_manifest.json"

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
FRAME_FILE_PATTERN = re.compile(r"^frame_\d{6,}\.(jpg|png)$")

# Reported frame counts in containers are often approximate. Decoding that ends
# earlier than (reported - tolerance) is treated as a suspected truncation.
FRAME_COUNT_TOLERANCE_RATIO = 0.01
FRAME_COUNT_TOLERANCE_MIN = 2
HIGH_FPS_WARNING_THRESHOLD = 240.0

TIMESTAMP_BASIS = (
    "nominal: round_half_up(source_frame_index * 1000 / video_fps) using container "
    "FPS metadata; not an exact capture time; assumes constant frame rate"
)

logger = logging.getLogger("trace_ai.frame_extraction")


# --------------------------------------------------------------------------- errors
class ExtractionError(Exception):
    """Base class for expected, reportable extraction failures."""


class ConfigError(ExtractionError):
    """Invalid configuration value."""


class VideoNotFoundError(ExtractionError):
    """Video path does not exist or is not a regular file."""


class UnsupportedFormatError(ExtractionError):
    """Video extension is not in the supported list."""


class VideoOpenError(ExtractionError):
    """Video exists but cannot be opened or read."""


class VideoMetadataError(ExtractionError):
    """Video metadata (e.g. FPS) is unusable for computing timestamps."""


class NoFramesExtractedError(ExtractionError):
    """The video opened but no frame could be extracted."""


class RunExistsError(ExtractionError):
    """Run already contains frame-extraction output and overwrite is disabled."""


# ------------------------------------------------------------------- configuration
@dataclass
class ExtractionConfig:
    """Inputs for :func:`extract_frames`.

    ``output_dir`` is the base directory; results go to ``<output_dir>/<run_id>/``.
    """
    video_path: Any
    output_dir: Any = DEFAULT_OUTPUT_DIR
    sampling_interval_seconds: float = 1.0
    run_id: Optional[str] = None
    supported_extensions: Sequence[str] = DEFAULT_SUPPORTED_EXTENSIONS
    overwrite: bool = False
    image_format: str = "jpg"          # "jpg" or "png"
    jpeg_quality: int = 95             # 1-100, used for jpg only

    def validated(self) -> "ExtractionConfig":
        """Return a normalised, validated copy. Raises ConfigError."""
        if self.video_path is None or str(self.video_path).strip() == "":
            raise ConfigError("video_path is required")
        if self.output_dir is None or str(self.output_dir).strip() == "":
            raise ConfigError("output_dir must not be empty")

        interval = self.sampling_interval_seconds
        if isinstance(interval, bool) or not isinstance(interval, numbers.Real):
            raise ConfigError(
                f"sampling_interval_seconds must be a positive number, got {interval!r}")
        interval = float(interval)
        if not math.isfinite(interval) or interval <= 0:
            raise ConfigError(
                f"sampling_interval_seconds must be finite and > 0, got {interval!r}")

        run_id = self.run_id if self.run_id is not None else generate_run_id()
        if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
            raise ConfigError(
                f"run_id {run_id!r} is invalid: use 1-64 chars of letters, digits, '.', "
                "'_' or '-', starting with a letter or digit")

        exts = _normalise_extensions(self.supported_extensions)

        fmt = str(self.image_format).lower().lstrip(".")
        fmt = "jpg" if fmt == "jpeg" else fmt
        if fmt not in ("jpg", "png"):
            raise ConfigError(f"image_format must be 'jpg' or 'png', got {self.image_format!r}")

        q = self.jpeg_quality
        if isinstance(q, bool) or not isinstance(q, numbers.Integral) or not 1 <= int(q) <= 100:
            raise ConfigError(f"jpeg_quality must be an integer in 1..100, got {q!r}")

        if not isinstance(self.overwrite, bool):
            raise ConfigError(f"overwrite must be a bool, got {self.overwrite!r}")

        return dataclasses.replace(
            self, video_path=Path(self.video_path), output_dir=Path(self.output_dir),
            sampling_interval_seconds=interval, run_id=run_id,
            supported_extensions=exts, image_format=fmt, jpeg_quality=int(q))


def _normalise_extensions(exts: Sequence[str]) -> tuple:
    if isinstance(exts, str) or not exts:
        raise ConfigError("supported_extensions must be a non-empty sequence of strings")
    out = []
    for e in exts:
        if not isinstance(e, str) or not e.strip():
            raise ConfigError(f"invalid extension {e!r}")
        e = e.strip().lower()
        out.append(e if e.startswith(".") else "." + e)
    return tuple(out)


def generate_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]


@dataclass
class ExtractionResult:
    status: str                              # "success" | "partial" | "failed"
    run_id: Optional[str] = None
    run_dir: Optional[Path] = None
    frames_dir: Optional[Path] = None
    manifest_path: Optional[Path] = None
    frames_read: int = 0
    frames_extracted: int = 0
    frames_failed: int = 0
    duration_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    error_type: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status in ("success", "partial")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("run_dir", "frames_dir", "manifest_path"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


# ------------------------------------------------------------------ pure helpers
def _round_half_up(x: float) -> int:
    """Deterministic rounding (Python's round() is banker's rounding)."""
    return int(math.floor(x + 0.5))


def compute_sampling_interval_frames(interval_seconds: float, fps: float) -> int:
    """Frames between samples: round_half_up(interval * fps), at least 1."""
    if not (isinstance(fps, numbers.Real) and math.isfinite(fps) and fps > 0):
        raise VideoMetadataError(f"cannot compute sampling interval: invalid FPS {fps!r}")
    return max(1, _round_half_up(interval_seconds * fps))


def compute_timestamp_ms(source_frame_index: int, fps: float) -> int:
    """Nominal timestamp in ms for a zero-based frame index."""
    if not (isinstance(fps, numbers.Real) and math.isfinite(fps) and fps > 0):
        raise VideoMetadataError(f"cannot compute timestamp: invalid FPS {fps!r}")
    return _round_half_up(source_frame_index * 1000.0 / fps)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _validate_video_file(path: Path, extensions: Sequence[str]) -> None:
    if not path.exists():
        raise VideoNotFoundError(f"video file not found: {path}")
    if not path.is_file():
        raise VideoNotFoundError(f"video path is not a regular file: {path}")
    if path.suffix.lower() not in extensions:
        raise UnsupportedFormatError(
            f"unsupported video extension {path.suffix!r}; supported: {', '.join(extensions)}")
    if not os.access(path, os.R_OK):
        raise VideoOpenError(f"video file is not readable (permissions): {path}")
    if path.stat().st_size == 0:
        raise VideoOpenError(f"video file is empty: {path}")


@dataclass
class _VideoMetadata:
    fps: float
    frame_count: Optional[int]
    width: Optional[int]
    height: Optional[int]
    duration_ms: Optional[int]


def _positive_int_or_none(raw: Any, upper: float = 1e9) -> Optional[int]:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v <= 0 or v > upper:
        return None
    return int(round(v))


def _read_video_metadata(cap: Any, warnings: List[str]) -> _VideoMetadata:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        raise VideoMetadataError(
            f"video reports invalid FPS ({fps!r}); refusing to fabricate timestamps")
    if fps > HIGH_FPS_WARNING_THRESHOLD:
        warnings.append(
            f"reported FPS {fps:g} is unusually high (possibly a container timebase); "
            "timestamps may be unreliable")
    frame_count = _positive_int_or_none(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count is None:
        warnings.append("frame count not reported by container; duration unavailable")
    width = _positive_int_or_none(cap.get(cv2.CAP_PROP_FRAME_WIDTH), upper=1e6)
    height = _positive_int_or_none(cap.get(cv2.CAP_PROP_FRAME_HEIGHT), upper=1e6)
    duration_ms = _round_half_up(frame_count * 1000.0 / fps) if frame_count else None
    return _VideoMetadata(fps, frame_count, width, height, duration_ms)


def _check_frame(ok: Any, img: Any) -> Optional[str]:
    """Return a failure reason, or None if the decoded frame is usable."""
    if not ok:
        return "decoder returned no frame"
    if not isinstance(img, np.ndarray) or img.ndim < 2 or img.size == 0:
        return "decoder returned an empty or invalid image"
    return None


def _existing_outputs(run_dir: Path) -> List[Path]:
    found: List[Path] = []
    frames_dir = run_dir / FRAMES_DIRNAME
    if frames_dir.is_dir():
        found += [p for p in frames_dir.iterdir() if p.is_file() and FRAME_FILE_PATTERN.match(p.name)]
    manifest = run_dir / METADATA_DIRNAME / MANIFEST_FILENAME
    if manifest.exists():
        found.append(manifest)
    return found


def _missing_dirs(path: Path) -> List[Path]:
    """Directories in the chain down to ``path`` that do not exist yet (outermost first)."""
    missing: List[Path] = []
    p = path
    while not p.exists() and p != p.parent:
        missing.append(p)
        p = p.parent
    return list(reversed(missing))


def _remove_files(paths: Sequence[Path]) -> None:
    for p in paths:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("could not remove %s: %s", p, exc)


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


# ------------------------------------------------------------------- main entry
def extract_frames(config: Any) -> ExtractionResult:
    """Run frame extraction. Never raises for expected failures.

    ``config`` is an :class:`ExtractionConfig` or a mapping of its fields.
    Returns an :class:`ExtractionResult` with status ``success``, ``partial`` or
    ``failed``. No manifest is written when the status is ``failed``.
    """
    started = time.perf_counter()
    run_id: Optional[str] = None
    run_dir: Optional[Path] = None
    try:
        if isinstance(config, Mapping):
            try:
                config = ExtractionConfig(**config)
            except TypeError as exc:
                raise ConfigError(f"invalid configuration: {exc}") from exc
        elif not isinstance(config, ExtractionConfig):
            raise ConfigError("config must be an ExtractionConfig or a mapping")
        cfg = config.validated()
        run_id = cfg.run_id
        run_dir = cfg.output_dir / run_id
        return _extract(cfg, started)
    except ExtractionError as exc:
        logger.error("frame extraction failed: %s: %s", type(exc).__name__, exc)
        err, err_type = str(exc), type(exc).__name__
    except Exception as exc:  # unexpected: still reported, with traceback in the log
        logger.exception("unexpected error during frame extraction")
        err, err_type = f"unexpected error: {exc}", type(exc).__name__
    return ExtractionResult(
        status="failed", run_id=run_id, run_dir=run_dir,
        duration_seconds=round(time.perf_counter() - started, 3),
        error=err, error_type=err_type)


def _extract(cfg: ExtractionConfig, started: float) -> ExtractionResult:
    warnings: List[str] = []
    video: Path = cfg.video_path
    run_dir: Path = cfg.output_dir / cfg.run_id
    frames_dir = run_dir / FRAMES_DIRNAME
    meta_dir = run_dir / METADATA_DIRNAME
    manifest_path = meta_dir / MANIFEST_FILENAME

    _validate_video_file(video, cfg.supported_extensions)

    stale = _existing_outputs(run_dir)
    if stale and not cfg.overwrite:
        raise RunExistsError(
            f"run '{cfg.run_id}' already contains frame-extraction output in {run_dir}; "
            "use a new run_id or enable overwrite")

    ext = "." + cfg.image_format
    imwrite_params = ([cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
                      if cfg.image_format == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3])

    written: List[Path] = []
    created_dirs: List[Path] = []
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"OpenCV could not open the video (corrupt or unsupported codec?): {video}")
        meta = _read_video_metadata(cap, warnings)
        interval_frames = compute_sampling_interval_frames(cfg.sampling_interval_seconds, meta.fps)
        if cfg.sampling_interval_seconds * meta.fps < 1:
            warnings.append(
                f"interval {cfg.sampling_interval_seconds}s is shorter than one frame at "
                f"{meta.fps:g} FPS; every frame will be extracted")
        video_sha = _sha256_file(video)

        if stale:  # overwrite explicitly enabled, and the video is known to open
            _remove_files(stale)
            warnings.append(
                f"overwrote {len(stale)} existing file(s); outputs of later modules in this "
                "run directory (if any) are now stale")
            logger.warning("overwrote %d existing files in %s", len(stale), run_dir)

        created_dirs = _missing_dirs(frames_dir) + _missing_dirs(meta_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        records: List[dict] = []
        failed: List[dict] = []
        frames_read = 0
        index = 0
        while True:
            if not cap.grab():          # end of stream OR decode error; checked below
                break
            frames_read += 1
            if index % interval_frames == 0:
                ts = compute_timestamp_ms(index, meta.fps)
                ok, img = cap.retrieve()
                reason = _check_frame(ok, img)
                if reason is None:
                    name = f"frame_{index:06d}{ext}"
                    enc_ok, buf = cv2.imencode(ext, img, imwrite_params)
                    if not enc_ok:
                        reason = "image encoding failed"
                    else:
                        path = frames_dir / name
                        try:
                            path.write_bytes(buf.tobytes())
                            written.append(path)
                        except OSError as exc:
                            path.unlink(missing_ok=True)
                            reason = f"could not write image: {exc}"
                if reason is None:
                    h, w = img.shape[:2]
                    records.append({
                        "frame_id": f"FRAME_{len(records):06d}",
                        "source_frame_index": index,
                        "timestamp_ms": ts,
                        "image_path": f"{FRAMES_DIRNAME}/{name}",
                        "width": int(w),
                        "height": int(h),
                    })
                else:
                    failed.append({"source_frame_index": index, "timestamp_ms": ts, "reason": reason})
                    logger.warning("sampled frame %d failed: %s", index, reason)
            index += 1

        if frames_read == 0:
            raise NoFramesExtractedError(
                "video opened but no frames could be decoded (empty or corrupt stream)")
        if not records:
            raise NoFramesExtractedError(
                f"{frames_read} frame(s) decoded but none could be extracted "
                f"({len(failed)} sampled-frame failure(s))")

        status = "success"
        if failed:
            status = "partial"
            warnings.append(f"{len(failed)} sampled frame(s) failed; see failed_frames")
        if meta.frame_count:
            tol = max(FRAME_COUNT_TOLERANCE_MIN, math.ceil(meta.frame_count * FRAME_COUNT_TOLERANCE_RATIO))
            if frames_read < meta.frame_count - tol:
                status = "partial"
                warnings.append(
                    f"decoding ended after {frames_read} frames but the container reports "
                    f"{meta.frame_count}; the video may be truncated or corrupt, so later "
                    "footage was NOT processed")
            elif frames_read != meta.frame_count:
                warnings.append(
                    f"frames read ({frames_read}) differs slightly from reported frame count "
                    f"({meta.frame_count}); within tolerance")

        width = meta.width or records[0]["width"]
        height = meta.height or records[0]["height"]
        if meta.width and meta.height and (records[0]["width"], records[0]["height"]) != (meta.width, meta.height):
            warnings.append(
                f"decoded frame size {records[0]['width']}x{records[0]['height']} differs from "
                f"reported {meta.width}x{meta.height}; per-frame sizes are authoritative")

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": cfg.run_id,
            "source_video": video.as_posix(),
            "source_video_id": "VID_" + video_sha[:12].upper(),
            "video_fps": meta.fps,
            "video_frame_count": meta.frame_count,
            "video_width": width,
            "video_height": height,
            "reported_duration_ms": meta.duration_ms,
            "sampling_interval_seconds": cfg.sampling_interval_seconds,
            "extraction_status": status,
            "extracted_frame_count": len(records),
            "frames": records,
            # --- additive fields (not required by the Module 2 contract) ---
            "module": MODULE_NAME,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_video_sha256": video_sha,
            "sampling_interval_frames": interval_frames,
            "effective_sampling_interval_seconds": interval_frames / meta.fps,
            "timestamp_basis": TIMESTAMP_BASIS,
            "image_format": cfg.image_format,
            "frames_read": frames_read,
            "failed_frames": failed,
            "warnings": warnings,
        }
        _write_json_atomic(manifest_path, manifest)

        duration = round(time.perf_counter() - started, 3)
        logger.info("frames read=%d extracted=%d failed=%d status=%s duration=%.3fs run=%s",
                    frames_read, len(records), len(failed), status, duration, cfg.run_id)
        return ExtractionResult(
            status=status, run_id=cfg.run_id, run_dir=run_dir, frames_dir=frames_dir,
            manifest_path=manifest_path, frames_read=frames_read,
            frames_extracted=len(records), frames_failed=len(failed),
            duration_seconds=duration, warnings=warnings)
    except BaseException:
        _remove_files(written)
        if manifest_path.exists() and manifest_path not in stale:
            _remove_files([manifest_path])
        for d in reversed(created_dirs):      # remove only directories we created, if empty
            try:
                d.rmdir()
            except OSError:
                pass
        raise
    finally:
        cap.release()


# ------------------------------------------------------------------- verification
REQUIRED_MANIFEST_KEYS = (
    "schema_version", "run_id", "source_video", "source_video_id", "video_fps",
    "video_frame_count", "video_width", "video_height", "reported_duration_ms",
    "sampling_interval_seconds", "extraction_status", "extracted_frame_count", "frames")
REQUIRED_FRAME_KEYS = ("frame_id", "source_frame_index", "timestamp_ms", "image_path", "width", "height")


def verify_run(run_dir: Any) -> List[str]:
    """Check a run's manifest against the filesystem. Returns a list of problems (empty = OK)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / METADATA_DIRNAME / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return [f"manifest not found: {manifest_path}"]
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"manifest unreadable: {exc}"]
    if not isinstance(m, dict):
        return ["manifest root is not a JSON object"]

    problems = [f"missing manifest key: {k}" for k in REQUIRED_MANIFEST_KEYS if k not in m]
    if problems:
        return problems
    if m["schema_version"] != SCHEMA_VERSION:
        problems.append(f"unexpected schema_version {m['schema_version']!r}")
    if m["extraction_status"] not in ("success", "partial"):
        problems.append(f"unexpected extraction_status {m['extraction_status']!r}")
    frames = m["frames"]
    if not isinstance(frames, list) or not frames:
        return problems + ["frames must be a non-empty list"]
    if m["extracted_frame_count"] != len(frames):
        problems.append(f"extracted_frame_count {m['extracted_frame_count']} != len(frames) {len(frames)}")
    fps = m["video_fps"]
    fps_ok = isinstance(fps, numbers.Real) and not isinstance(fps, bool) and math.isfinite(fps) and fps > 0
    if not fps_ok:
        problems.append(f"invalid video_fps {fps!r}")

    prev, seen = -1, set()
    root = run_dir.resolve()
    for i, rec in enumerate(frames):
        missing = [k for k in REQUIRED_FRAME_KEYS if not isinstance(rec, dict) or k not in rec]
        if missing:
            problems.append(f"frame #{i}: missing keys {missing}")
            continue
        fid, idx = rec["frame_id"], rec["source_frame_index"]
        if fid in seen:
            problems.append(f"frame #{i}: duplicate frame_id {fid}")
        seen.add(fid)
        if fid != f"FRAME_{i:06d}":
            problems.append(f"frame #{i}: frame_id {fid} is not the expected ordinal FRAME_{i:06d}")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx <= prev:
            problems.append(f"frame #{i}: source_frame_index {idx!r} invalid or not increasing")
        else:
            prev = idx
            if fps_ok and rec["timestamp_ms"] != compute_timestamp_ms(idx, fps):
                problems.append(f"frame #{i}: timestamp_ms {rec['timestamp_ms']} does not match index/fps")
        rel = PurePosixPath(str(rec["image_path"]))
        if rel.is_absolute() or ".." in rel.parts or re.match(r"^[A-Za-z]:", str(rec["image_path"])):
            problems.append(f"frame #{i}: image_path must be relative to the run dir: {rec['image_path']}")
            continue
        img_path = run_dir.joinpath(*rel.parts)
        try:
            img_path.resolve().relative_to(root)
        except ValueError:
            problems.append(f"frame #{i}: image_path escapes run dir: {rec['image_path']}")
            continue
        if not img_path.is_file():
            problems.append(f"frame #{i}: image missing: {rec['image_path']}")
            continue
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            problems.append(f"frame #{i}: image unreadable: {rec['image_path']}")
        elif (img.shape[1], img.shape[0]) != (rec["width"], rec["height"]):
            problems.append(f"frame #{i}: image size {img.shape[1]}x{img.shape[0]} != manifest "
                            f"{rec['width']}x{rec['height']}")
    return problems


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="frame_extraction.py",
        description="TRACE-AI Module 1: extract frames from a CCTV video with a frame manifest.",
        epilog="Exit codes: 0 success, 1 failed, 2 invalid arguments/config, 3 partial.")
    p.add_argument("--video", help="path to a local video file")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                   help="base output directory; results go to <output-dir>/<run-id>/ (default: outputs)")
    p.add_argument("--interval", type=float, default=1.0, dest="interval",
                   help="sampling interval in seconds (default: 1.0)")
    p.add_argument("--run-id", default=None, help="run identifier (generated if omitted)")
    p.add_argument("--overwrite", action="store_true",
                   help="replace existing frame-extraction output for this run-id")
    p.add_argument("--image-format", default="jpg", choices=["jpg", "png"])
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--extensions", default=",".join(DEFAULT_SUPPORTED_EXTENSIONS),
                   help="comma-separated supported video extensions")
    p.add_argument("--verify-run", metavar="RUN_DIR",
                   help="verify an existing run directory's manifest and images, then exit")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    if args.verify_run:
        problems = verify_run(args.verify_run)
        if problems:
            print(json.dumps({"verified": False, "problems": problems}, indent=2))
            return 1
        print(json.dumps({"verified": True, "problems": []}, indent=2))
        return 0

    if not args.video:
        parser.error("--video is required (unless --verify-run is used)")

    cfg = ExtractionConfig(
        video_path=args.video, output_dir=args.output_dir,
        sampling_interval_seconds=args.interval, run_id=args.run_id,
        supported_extensions=[e for e in args.extensions.split(",") if e.strip()],
        overwrite=args.overwrite, image_format=args.image_format, jpeg_quality=args.jpeg_quality)
    result = extract_frames(cfg)
    print(json.dumps(result.to_dict(), indent=2))
    if result.status == "success":
        return 0
    if result.status == "partial":
        return 3
    return 2 if result.error_type == "ConfigError" else 1


if __name__ == "__main__":
    sys.exit(main())
