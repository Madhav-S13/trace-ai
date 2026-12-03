# TRACE-AI — Module 3: Face Detection and Cropping

Reads Module 2's `preprocessing_manifest.json`, detects faces in each processed image with a pretrained
detector (**YuNet** through OpenCV), saves one crop per retained detection, and writes
`metadata/detection_manifest.json` for Module 4.

It answers one question: *where are the detectable faces in each frame?* A detection is **not a person**: the same
individual can appear in many detections and many individuals in one frame. No embeddings, clustering,
identification, tracking or re-identification happens here. This module imports nothing from Modules 1, 2 or 4.

**Python:** same environment as Modules 1 and 2 (3.10 verified on Windows for Module 1; 3.12.3 in the sandbox).
**Dependencies:** OpenCV and NumPy only (pytest for tests). No TensorFlow/PyTorch.

## Detector choice (verified against current documentation)

| | **YuNet (used)** | RetinaFace (`retina-face` package) |
|---|---|---|
| Install | nothing new: `cv2.FaceDetectorYN` ships in OpenCV >= 4.5.4 (the OpenCV Zoo demo asserts >= 4.8) | needs TensorFlow |
| Weights | one small `.onnx` file you place yourself; never auto-downloaded | downloaded from Google Drive on first use (the package documents failures like "too many users…") |
| Licence | MIT (OpenCV Zoo `face_detection_yunet` README) | MIT wrapper |
| Documented range | faces from about 10x10 to 300x300 px | not evaluated |
| Hardware | CPU by default; CUDA only if your OpenCV build supports it | CPU/GPU via TensorFlow |

API used (from OpenCV's documentation): `cv2.FaceDetectorYN.create(model, config, input_size, score_threshold,
nms_threshold, top_k, backend_id, target_id)` and `detect(image) -> (retval, faces)`, where `faces` is `None` or an
array `[num_faces, 15]`: columns 0-3 = `x, y, w, h`, 4-13 = five landmarks (right eye, left eye, nose tip, right/left
mouth corner), 14 = score. The detector sits behind a small `FaceDetector` interface (`detect`, `describe`,
`version`) so another model can be registered in `DETECTOR_REGISTRY` without touching the pipeline.

Batching is not supported by this API (one image per call), so there is no batch option.

## Setup

```bash
cd module3_face_detection
# reuse the same virtual environment as Modules 1 and 2
pip install -r requirements-dev.txt
```

### Get the model (one time)

The model is not a pip package: download one file and put it in `models/`. Use `face_detection_yunet_2023mar.onnx`
(not the `int8bq` variant) from the Hugging Face repository `opencv/face_detection_yunet` (also in the OpenCV Zoo,
`github.com/opencv/opencv_zoo`, folder `models/face_detection_yunet`; MIT per the Zoo, re-check on the page).

- Browser: open `https://huggingface.co/opencv/face_detection_yunet`, **Files and versions**, click the file, download,
  save into `models/`.
- Command line (Windows 10/11): `curl.exe -L -o models\face_detection_yunet_2023mar.onnx https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx`
  (use `curl.exe` in PowerShell).

Alternatives to the default location: `--model <path>` or the `TRACE_AI_YUNET_MODEL` environment variable.
**Use OpenCV 4.x** (the requirements pin `<5`): this fixed-shape file does not load in OpenCV 5.x, which needs a
different YuNet variant. See `models/README.md`.

**Verify the model before the first run:**

```bash
python face_detection.py --check-model
python face_detection.py --check-model --check-image path/to/photo_with_a_face.jpg
```

The second command prints how many faces were found, their boxes and confidences, the model SHA-256 and the
OpenCV version. Do this first: it is the quickest test that your model and OpenCV work together.

## Usage

Run Modules 1 and 2 first. `--run-dir` is the directory that holds Module 2's `preprocessed/` and `metadata/`
(by default the same Module 1 run folder).

```bash
python face_detection.py --run-dir "path/to/outputs/case01" --preview
python face_detection.py --verify-run "path/to/outputs/case01"
```

```python
from face_detection import FaceDetectionConfig, detect_faces
result = detect_faces("outputs/case01", config=FaceDetectionConfig(confidence_threshold=0.7))
print(result.status, result.total_faces_detected, result.manifest_path)   # "complete" | "partial" | "failed"
```

`detect_faces(run_dir, preprocessing_manifest_path=None, output_dir=None, config=None, detector=None)` never raises
for expected failures. `detector` can inject any `FaceDetector` (used by the tests).

### Options

| Option | Default | Meaning |
|---|---|---|
| `--run-dir` | required | directory containing Module 2's output |
| `--manifest` | `<run-dir>/metadata/preprocessing_manifest.json` | input manifest |
| `--output-dir` | the run dir | where `faces/` and `metadata/` are written |
| `--model` | `$TRACE_AI_YUNET_MODEL`, else `models/face_detection_yunet_2023mar.onnx` | model file |
| `--confidence` | `0.7` | detections below this are rejected (and counted) |
| `--min-face-size` | `20` | px, shorter side of the clipped box; `0` disables |
| `--padding` | `0.15` | crop padding per side, as a fraction of box width/height (clipped to the image) |
| `--nms`, `--top-k` | `0.3`, `5000` | detector NMS threshold / candidate limit |
| `--device` | `cpu` | `cuda` only works with a CUDA-enabled OpenCV build; it errors instead of silently using CPU |
| `--image-format`, `--jpeg-quality` | `jpg`, `95` | crop format; `png` is lossless |
| `--existing` | `fail` | `fail` or `overwrite` (no `skip`: IDs are global, so partial reuse could renumber detections) |
| `--preview`, `--preview-frames` | off, `6` | also write `preview/detections_preview.jpg` (boxes, IDs, landmarks) |
| `--verify-run DIR`, `--make-preview DIR`, `--check-model [--check-image F]` | — | utilities, then exit |

The defaults (0.7 / 20 px / 0.15) are reasonable starting points, **not tuned values**. Use `--preview` and your
own footage to adjust them. **Exit codes:** `0` complete, `1` failed, `2` invalid arguments/config, `3` partial.

## Output

```
<output root>/
├── faces/DET_000000.jpg ...                # one crop per retained detection
├── metadata/detection_manifest.json
└── preview/detections_preview.jpg          # only with --preview
```

`examples/sample_run/` holds a complete example chain (see "Example" below).

### Coordinates

`bbox_xyxy = [x_min, y_min, x_max, y_max]` in **processed-image pixels**, origin top-left, `x_max`/`y_max`
**exclusive**: `crop = image[y_min:y_max, x_min:x_max]`, width = `x_max - x_min`. Float detector boxes are rounded
outward (floor/ceil) and clipped to the image. `bbox_xyxy_original_frame` maps the box back to the pre-resize
frame by uniform scaling (approximate, 1 decimal). The crop actually saved is the padded region `crop_bbox_xyxy`;
`crop_width`/`crop_height` describe the saved file.

### `detection_manifest.json` contract

Machine-readable schema: `detection_manifest.schema.json`.

Top level (required): `schema_version` ("1.0"), `run_id`, `source_preprocessing_manifest`, `detector_name`,
`detector_version`, `detector_config` (parameters, model file name and SHA-256, thresholds), `processing_status`,
`input_frame_count`, `frames_processed`, `total_faces_detected`, `frames`.

Each `frames` entry (required): `frame_id`, `source_frame_index`, `timestamp_ms`, `processed_image_path`, `status`,
`detections`. Each detection (required): `detection_id`, `face_crop_path`, `bbox_xyxy`, `confidence`, `crop_width`,
`crop_height`.

```json
{
  "frame_id": "FRAME_000002", "source_frame_index": 4, "timestamp_ms": 2000,
  "processed_image_path": "preprocessed/frame_000004.jpg", "status": "success",
  "detections": [
    {"detection_id": "DET_000001", "face_crop_path": "faces/DET_000001.jpg",
     "bbox_xyxy": [176, 66, 272, 162], "confidence": 0.96, "crop_width": 126, "crop_height": 126}
  ]
}
```

| Rule | Detail |
|---|---|
| Frame status | `success` = detection ran (zero faces is a normal success with `detections: []`); `failed` = image unreadable or detector error (`error` given); `skipped` = the frame failed in Module 2 (`error` given). **Every input frame has an entry.** |
| `processing_status` | `complete` = all frames succeeded · `partial` = some failed/skipped · `failed` = none succeeded (manifest still written). Module 4 must refuse `failed` |
| `frames_processed` | frames with status `success` (including zero-face frames) |
| IDs | `DET_000000`, `DET_000001`, ... global in this run, assigned in frame order then left-to-right. Failed frames consume no IDs. Do not assume the same IDs across runs with different settings |
| Rejections | per frame `rejected` counts: `invalid`, `below_confidence`, `below_min_size` (rejected detections are counted, not stored) |
| Paths | `face_crop_path` is relative to the output root. `processed_image_path` is Module 2's string, relative to `source_run_dir` |
| Additive fields | frame: `original_image_path`, `image_width/height`, `original_width/height`, `num_detections`, `rejected`, `error`; detection: `crop_bbox_xyxy`, `landmarks_xy` (5 points, processed-image pixels, may be null), `bbox_xyxy_original_frame`; top level: `source_video`, `source_video_id`, `frames_failed`, `frames_skipped`, `frames_with_faces`, `frames_without_faces`, `rejected_totals`, `bbox_convention`, `warnings`, ... |

### How Module 4 iterates

Detections are nested under frames, so Module 4 should flatten them and carry the frame identity (Module 4 must not
import this module; copy this pattern). It must not re-run detection or infer timestamps.

```python
import json
from pathlib import Path
root = Path("outputs/case01")
m = json.loads((root / "metadata" / "detection_manifest.json").read_text())
assert m["processing_status"] != "failed"
for frame in m["frames"]:
    if frame["status"] != "success":
        continue                      # failed / skipped frames have no detections
    for det in frame["detections"]:   # zero-face frames simply yield nothing
        record = {
            "detection_id": det["detection_id"], "frame_id": frame["frame_id"],
            "source_frame_index": frame["source_frame_index"], "timestamp_ms": frame["timestamp_ms"],
            "bbox_xyxy": det["bbox_xyxy"], "confidence": det["confidence"],
            "face_crop_path": det["face_crop_path"],
        }
        crop_file = root / det["face_crop_path"]
```

## Behaviour

- **Order per frame:** decode -> detect -> reject invalid numbers -> confidence threshold (compared at 6 decimals, `>=`
  keeps) -> clip to the image and drop zero-area boxes -> minimum size -> sort left-to-right -> pad and crop.
- **Failures:** an unreadable image or a detector exception fails only that frame; its crops are removed and no IDs are used.
- **Model problems** (missing file, LFS pointer, OpenCV cannot load it, CUDA requested but absent) stop the run
  before anything is deleted or written.
- **Existing output:** refused by default; `overwrite` removes this module's earlier crops and manifest first (after
  the model loaded and the input manifest validated), so a retry rebuilds everything and cannot duplicate records.
- **Inputs are never written.** The module refuses to run if an input image lies inside its own `faces/` folder.

## Tests

```bash
pytest -v          # from module3_face_detection/
```

41 tests (+1 skipped until you provide the model): manifest loading and invalid manifests, output schema, no-face
and multi-face frames, invalid/NaN/inverted/outside boxes, border clipping, float rounding, the exclusive-coordinate
convention (crop pixels equal the image slice), padding limits, confidence and size thresholds, missing/corrupt/empty
images, detector exceptions, upstream-failed frames, unsafe paths, config validation, timestamp/ID traceability,
mapping to original-frame coordinates, existing-output policy, deterministic repeat runs, verifier tamper detection,
the YuNet adapter against a fake `cv2.FaceDetectorYN` (documented 15-column layout, `None` result, size updates,
model errors, CUDA error), model-path resolution, `--check-model`, preview, schema consistency, logging, CLI, an
integration test through the **real Module 1 and Module 2 CLIs**, and a real-photo test (needs scikit-image).

`test_real_yunet_model_if_available` runs when the model file is present; set `TRACE_AI_SAMPLE_IMAGE` to a photo
with a visible face to also assert that YuNet finds it.

## Example (`examples/sample_run/`) — read this before showing it

Built by `examples/make_example_run.py` from bundled public-domain scikit-image photos (frame 0: one face, frame 1:
a cat, frame 2: two faces), through the real Module 1 and 2 CLIs. Because the YuNet model could not be downloaded in
the offline development sandbox, **detection used a test-only Haar-cascade stand-in** (`tests/standin_haar_detector.py`,
confidence fixed at 1.0 because Haar provides none). The example demonstrates the pipeline mechanics (zero-face frame,
two-face frame, crops, boxes, IDs, manifest) on real faces. It says **nothing about YuNet's accuracy or confidence values**.
Re-run with YuNet on your own footage to get real results.

## Measured results (honest scope)

- 41 tests passed (1 skipped) in the development sandbox via a minimal stand-in for pytest (pytest could not be
  installed there). **Please run the real `pytest -v`.** Modules 1 and 2 still pass (29 and 33).
- **YuNet itself has not been run by the author.** The adapter was checked against the documented API and output
  layout with a fake; whether the model loads and detects well on your OpenCV and footage must be confirmed with
  `--check-model --check-image` and a real run.
- No accuracy, recall or speed figures are claimed. Measure them on your footage with the preview image.

## Known limitations

- A detector finds faces, not people. Missed faces and false positives will occur. Small (the YuNet README gives
  about 10 px as the lower end), blurred, low-light, profile/turned, masked or otherwise occluded faces are the
  expected weak spots; none of this was measured here. Do not read "no detection" as "no person".
- Tiny faces (say under ~40 px) that pass detection may still be too poor for reliable embeddings in Module 4.
  `min_face_size` and the confidence threshold trade recall against crop quality; tune them on your footage.
- Module 2's downscale (default max 1280x720) shrinks faces before detection. For distant faces consider
  `--max-width 0 --max-height 0` in Module 2.
- Crops come from the processed image, which may already be JPEG-compressed twice; use `--image-format png` in both
  modules if crop quality matters more than size.
- Keep the model at an ASCII-only path on Windows (OpenCV can fail to open non-ASCII paths).
- Single image at a time, single thread; no resume (overwrite rebuilds the whole run).
