# TRACE-AI — Module 1: CCTV Frame Extraction

Extracts frames from a local video at a configurable interval and writes a manifest
that preserves each frame's source video, source frame index and nominal timestamp.
Frame extraction only: no enhancement, detection, recognition or clustering. It does not
import any other module; Module 2 consumes its manifest.

**Python:** written for 3.11+ (uses nothing newer than 3.9 features). Developed and tested
on **3.12.3** with OpenCV 4.13 and NumPy 2.4; other versions have not been tested.

## Setup

```bash
cd module1_frame_extraction
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # runtime only: requirements.txt
```

## Usage

```bash
python frame_extraction.py --video path/to/cctv.mp4 --interval 1.0 --output-dir outputs --run-id case01
python frame_extraction.py --verify-run outputs/case01
```

```python
from frame_extraction import ExtractionConfig, extract_frames
result = extract_frames(ExtractionConfig(video_path="cctv.mp4", output_dir="outputs",
                                         sampling_interval_seconds=1.0, run_id="case01"))
print(result.status, result.manifest_path)    # "success" | "partial" | "failed"
```

`extract_frames` never raises for expected failures; inspect `result.status`,
`result.error` and `result.error_type`. A mapping of config fields is also accepted.

### CLI options

| Option | Default | Meaning |
|---|---|---|
| `--video` | required | local video file |
| `--output-dir` | `outputs` | base directory; results go to `<output-dir>/<run-id>/` |
| `--interval` | `1.0` | seconds between sampled frames (finite, > 0) |
| `--run-id` | generated `run_<UTC>_<hex>` | letters/digits/`.`/`_`/`-`, 1–64 chars |
| `--overwrite` | off | replace existing frame-extraction output for this run-id |
| `--image-format` | `jpg` | `jpg` (lossy, quality 95) or `png` (lossless, larger) |
| `--jpeg-quality` | `95` | 1–100 |
| `--extensions` | `.mp4,.avi,.mov,.mkv,.m4v,.wmv,.webm` | supported video extensions |
| `--verify-run DIR` | — | check a run's manifest against its files and exit |

**Exit codes:** `0` success · `1` failed · `2` invalid arguments/config · `3` partial.

## Output

```
outputs/<run_id>/
├── frames/frame_<source_frame_index:06d>.jpg
└── metadata/frame_manifest.json
```

A complete example run is in `examples/sample_run/` (synthetic clip).

### `frame_manifest.json`

Required fields (the Module 2 contract): `schema_version` (`"1.0"`), `run_id`, `source_video`,
`source_video_id`, `video_fps`, `video_frame_count`, `video_width`, `video_height`,
`reported_duration_ms`, `sampling_interval_seconds`, `extraction_status`,
`extracted_frame_count`, `frames`.

Each `frames` record: `frame_id`, `source_frame_index`, `timestamp_ms`, `image_path`, `width`, `height`.

| Field | Notes |
|---|---|
| `frame_id` | `FRAME_<n:06d>`, zero-based ordinal of successfully extracted frames; contiguous |
| `source_frame_index` | zero-based index in the source video |
| `timestamp_ms` | nominal: `round_half_up(index × 1000 / video_fps)` — **not** an exact capture time |
| `image_path` | forward-slash path relative to the run directory |
| `width`/`height` | measured from the decoded image |
| `source_video` | path as supplied by the caller (relative if given relative) |
| `source_video_id` | `VID_` + first 12 hex chars (upper case) of the file's SHA-256 |
| `video_frame_count`, `reported_duration_ms` | `null` when the container does not report them; duration is derived as `frame_count / fps` |
| `extraction_status` | `success` or `partial` (a `failed` run writes no manifest) |

Additive fields (not required by Module 2): `module`, `created_utc`, `source_video_sha256`,
`sampling_interval_frames`, `effective_sampling_interval_seconds`, `timestamp_basis`,
`image_format`, `frames_read`, `failed_frames` (index, timestamp, reason), `warnings`.

## Behaviour

- **Sampling:** every `N`th frame starting at index 0, `N = max(1, round_half_up(interval × fps))`.
  The interval actually used is recorded (`sampling_interval_frames`, `effective_…`); e.g. 0.25 s at
  10 fps gives `N = 3`. Frames are decoded sequentially (no seeking, which is inaccurate on many codecs).
- **FPS:** if FPS is missing, zero, negative or non-finite the run **fails** with `VideoMetadataError`;
  timestamps are never guessed.
- **Decode failures** are never recorded as frames. They go to `failed_frames` and the status becomes `partial`.
  If no frame can be extracted, the run fails.
- **Truncation:** if decoding ends more than `max(2, 1 %)` of the reported frame count early, the status is
  `partial` with a warning. This relies on the container's reported count; when it is absent, truncation
  cannot be detected.
- **Overwrite:** an existing run is refused unless `--overwrite`. Overwrite deletes only this module's files
  (`frame_*.jpg|png`, the manifest), and only after the new video has opened successfully. Outputs of later
  modules in the same run directory are left in place but become stale (a warning is recorded); prefer a new `run_id`.
- **Cleanup:** on failure, files and directories created by that run are removed. The video capture is always released.

## Interface to Module 2

Module 2 receives the run directory, the manifest path and its own config. It must read `frame_id`,
`source_frame_index`, `timestamp_ms` and `image_path` from the manifest (resolve `image_path` against the run
directory), and must not re-extract frames or derive timestamps from filenames.

## Tests

```bash
pytest -v            # from module1_frame_extraction/
```

Tests build tiny synthetic videos on the fly (`tests/synthetic_video.py`) and cover: valid video, missing file,
unsupported extension, corrupt and empty files, invalid interval/config, zero-frame video, truncated video,
indices/timestamps (including that pixels come from the claimed frame), rounding, manifest/file consistency,
deterministic naming and byte-identical repeat output, overwrite policy, injected decode failures, invalid FPS,
capture release on exceptions, logging, and the CLI.

Manual check on your own footage:

```bash
python tests/synthetic_video.py sample.avi --frames 90 --fps 30      # or use a real clip
python frame_extraction.py --video sample.avi --interval 1 --run-id demo
python frame_extraction.py --verify-run outputs/demo                  # {"verified": true, ...}
```

Also open a few saved frames and confirm the content matches the video at `timestamp_ms` in a media player.

## Measured results (honest scope)

- 29 tests pass. **They were executed through a minimal stand-in for pytest** because pytest could not be
  installed in the development sandbox (no network). Please run the real `pytest` once on your machine.
- Synthetic 720p, 25 fps MP4, 1000 frames, 2 s interval: 20 frames extracted at exact 50-frame steps in ~2.0 s
  (single run, one machine, includes hashing the 27 MB file).
- **No real CCTV footage has been tested.** Real footage (H.264/H.265, variable frame rate, dropped frames,
  overlaid clocks) must be validated before relying on the timestamps.

## Known limitations

- Timestamps are derived from container FPS and assume constant frame rate. Variable-frame-rate or
  dropped-frame footage drifts, and they will not match a clock overlaid on the video.
- Sampling can miss anything shorter than the interval. A face visible for 0.5 s is likely absent from 1 s sampling.
  Choose the interval with downstream detection in mind.
- Every frame is still decoded (`grab`), so run time scales with video length, not with the number of samples.
- Codec support depends on the OpenCV build. Non-ASCII video paths may fail to open on Windows.
- JPEG is lossy; use `--image-format png` if compression artefacts matter downstream.
- OpenCV may auto-rotate by container metadata; per-frame sizes in the manifest are authoritative.
- Single video file only: no live streams, multi-stream containers, resuming, or parallelism.
