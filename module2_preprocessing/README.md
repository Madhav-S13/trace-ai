# TRACE-AI — Module 2: Video Frame Preprocessing

Reads Module 1's `frame_manifest.json`, prepares each frame for face detection (aspect-preserving
resize, plus optional denoise and brightness/contrast), and writes `preprocessing_manifest.json`.
It preserves every `frame_id`, `source_frame_index` and `timestamp_ms` unchanged.

Not in scope: face detection, embeddings, clustering, identification. Original frames are only
read, never modified. This module does not import Module 1 or Module 3; the manifests are the contract.

**Python:** same environment as Module 1 (written for 3.11+, uses nothing newer than 3.9 features;
Module 1 was verified on 3.12.3 and on Windows with 3.10.11). Dependencies: OpenCV, NumPy (pytest for tests).

## Setup

```bash
cd module2_preprocessing
# reuse Module 1's virtual environment, or create one:
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Usage

Run Module 1 first, then point Module 2 at its run directory:

```bash
python preprocessing.py --run-dir "path/to/module1_frame_extraction/outputs/case01"
python preprocessing.py --verify-run "path/to/.../outputs/case01"
```

By default the results are written **into the same run directory** (`preprocessed/` and
`metadata/preprocessing_manifest.json` beside Module 1's `frames/`). Use `--output-dir` to write elsewhere.

Demo with enhancement and a before/after image:

```bash
python preprocessing.py --run-dir "<run dir>" --existing overwrite --max-width 960 --max-height 540 \
    --denoise --brightness-contrast --contrast-alpha 1.3 --brightness-beta 15 --compare
```

```python
from preprocessing import PreprocessingConfig, preprocess_frames
result = preprocess_frames("outputs/case01", config=PreprocessingConfig(max_width=1280, max_height=720))
print(result.status, result.manifest_path)       # "complete" | "partial" | "failed"
```

`preprocess_frames(run_dir, frame_manifest_path=None, output_dir=None, config=None)` never raises for
expected failures. `config` may be a `PreprocessingConfig`, a dict, or `None`.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--run-dir` | required | Module 1 run directory |
| `--manifest` | `<run-dir>/metadata/frame_manifest.json` | input manifest |
| `--output-dir` | the run dir | root that receives `preprocessed/` and `metadata/` |
| `--max-width` / `--max-height` | `1280` / `720` | larger images are scaled down keeping aspect ratio; `0` = no limit on that axis. Images are **never upscaled or stretched** |
| `--denoise`, `--denoise-strength` | off, `3.0` | OpenCV `fastNlMeansDenoisingColored` (slow; can soften detail) |
| `--brightness-contrast`, `--contrast-alpha`, `--brightness-beta` | off, `1.0`, `0` | `pixel * alpha + beta`, saturated to 0–255 |
| `--image-format`, `--jpeg-quality` | `jpg`, `95` | `png` is lossless |
| `--existing` | `fail` | `fail`, `skip` (reuse valid outputs) or `overwrite` |
| `--compare`, `--pairs` | off, `3` | also write `comparison/before_after.jpg` |
| `--verify-run DIR` / `--make-comparison DIR` | — | check an existing output / build the comparison image, then exit |

Operation order when enabled is fixed: **resize → denoise → brightness_contrast**.
**Exit codes:** `0` complete · `1` failed · `2` invalid arguments/config · `3` partial.

The default 1280×720 limit matches the project example, but downscaling shrinks small faces. For
distant faces in CCTV use `--max-width 0 --max-height 0` or a larger limit.

## Output

```
<output root>/
├── preprocessed/frame_<source_frame_index:06d>.jpg     # one per successful frame
├── metadata/preprocessing_manifest.json
└── comparison/before_after.jpg                          # only with --compare
```

A complete example (Module 1 output + Module 2 output + comparison, synthetic scene) is in `examples/sample_run/`.

### `preprocessing_manifest.json` contract

Machine-readable schema: `preprocessing_manifest.schema.json`. Top level (required): `schema_version` (`"1.0"`),
`run_id`, `source_manifest_path`, `preprocessing_config`, `processing_status`, `input_frame_count`,
`processed_frame_count`, `failed_frame_count`, `frames`.

Each `frames` record (required): `frame_id`, `source_frame_index`, `timestamp_ms`, `original_image_path`,
`processed_image_path`, `original_width`, `original_height`, `processed_width`, `processed_height`,
`operations_applied`, `status` (`success` | `failed`), plus `error` when failed.

```json
{
  "frame_id": "FRAME_000001", "source_frame_index": 50, "timestamp_ms": 2000,
  "original_image_path": "frames/frame_000050.jpg",
  "processed_image_path": "preprocessed/frame_000050.jpg",
  "original_width": 1920, "original_height": 1080, "processed_width": 960, "processed_height": 540,
  "operations_applied": ["resize", "denoise"], "status": "success"
}
```

| Rule | Detail |
|---|---|
| Identity | `frame_id`, `source_frame_index`, `timestamp_ms` are copied verbatim from Module 1's manifest; never recomputed or read from filenames |
| `processing_status` | `complete` = all frames succeeded · `partial` = some failed · `failed` = none succeeded (the manifest is **still written** so the per-frame errors are visible) |
| Failed frames | stay in `frames` with `status: "failed"`, `error`, `processed_image_path: null`; they are never omitted |
| `operations_applied` | only operations that actually changed the image; `[]` means the frame was copied byte-for-byte (no re-encoding) |
| Paths | `processed_image_path` is relative to the output root (the folder containing `metadata/`). `original_image_path` is Module 1's string, relative to `source_run_dir` |
| Additive fields | `original_sha256`, `reused_existing_output`, `warnings` (per frame); `source_run_dir`, `source_extraction_status`, `source_video`, `source_video_id`, `opencv_version`, `created_utc`, `reused_frame_count`, `warnings`, `path_base`, `module` (top level) |

### Contract for Module 3

Module 3 must: read `metadata/preprocessing_manifest.json`; **refuse `processing_status == "failed"`**; process only
records with `status == "success"`; load images from `processed_image_path` (resolved against the output root); and
carry `frame_id`, `source_frame_index` and `timestamp_ms` into every detection. It must not guess timestamps.

```python
import json
from pathlib import Path
root = Path("outputs/case01")
m = json.loads((root / "metadata" / "preprocessing_manifest.json").read_text())
assert m["processing_status"] != "failed"
for f in m["frames"]:
    if f["status"] == "success":
        image_file = root / f["processed_image_path"]
```

## Behaviour

- **Resize:** scale = `min(max_w / w, max_h / h, 1)`; sizes rounded half-up (±0.5 px per axis); `INTER_AREA`.
- **Per-frame failures** (missing/empty/corrupt image, unsafe path, write error) are recorded and processing continues.
  Unsafe `image_path` values (absolute, `..`, outside the run directory) are rejected per frame.
- **Input manifest errors** (missing, invalid JSON, unsupported schema, missing keys, duplicate IDs or output names,
  `extraction_status` other than success/partial) stop the run before anything is written.
- **Originals:** never written. Each original's SHA-256 is recorded; `--verify-run` reports any original that changed.
  The module refuses to run if an input image lies inside its own `preprocessed/` folder.
- **Existing output:** `fail` refuses (default). `overwrite` deletes this module's earlier files first (anything
  built from them is stale). `skip` reuses a frame only if config, OpenCV version and the original's SHA-256 are
  unchanged and the old output still decodes with the recorded size; otherwise it is redone.
- **Manifest safety:** the old manifest is removed before reprocessing and the new one is written atomically, so a
  manifest only exists if it is complete. If the run crashes unexpectedly, this run's files are cleaned up; re-run with `overwrite`.

## Tests

```bash
pytest -v          # from module2_preprocessing/
```

33 tests cover: manifest loading and every kind of invalid manifest, metadata and timestamp preservation (with
deliberately inconsistent filenames), resize rules and exact output dimensions, aspect ratio, no-upscale, enhancement
off by default and exact pixel results when on, operation order, missing/corrupt/empty images and partial/failed status,
unsafe paths, config validation, originals unchanged (SHA-256), existence of every listed output, verifier tamper
detection, byte-identical repeat runs, all three existing-output policies, separate `output_dir`, the before/after
image, schema-file consistency, logging, CLI exit codes, and an integration test that runs the **real Module 1 CLI**
and then Module 2 (skipped if Module 1 is not next to this folder).

## Measured results (honest scope)

- All 33 tests passed in the development sandbox, which had no pytest, so they were run through a minimal stand-in
  for pytest (Python 3.12.3, OpenCV 4.13). **Please run the real `pytest` once.** Module 1's 29 tests still pass.
- Real Module 1 → Module 2 chain on synthetic video: verified with `--verify-run`.
- Timing (one machine, indicative): 20 frames, 1280×720 → 640×360 with denoise + brightness/contrast: ~9 s
  (denoise dominates, ~0.45 s/frame). 3 frames, 1920×1080 → 960×540 with the same operations: ~3 s.
  Resize alone is fast; denoise on thousands of frames will take a long time.
- **Not tested on real CCTV footage and not evaluated for effect on detection.** The before/after image shows what
  changed, not that it helps.

## Known limitations

- Downscaling reduces face size. Keep the limit large if faces are small or far away.
- Denoise and contrast changes can remove or distort detail (the example visibly softens an edge). They are off by
  default; enable them only if Module 3 testing shows a benefit.
- Brightness/contrast is a single global linear change; it can clip highlights and does not adapt per region.
- Processed images are re-encoded when any operation or format change applies (JPEG → JPEG loses a little
  quality; use `--image-format png` to avoid further loss).
- Images are read as 3-channel colour; alpha channels and EXIF orientation are ignored (frame sizes stay as stored).
- If the output root is on a different Windows drive from the run dir, the manifest records an absolute path for the source.
- Single-threaded; no resume of an interrupted run beyond the `skip` policy.
