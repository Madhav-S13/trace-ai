# TRACE-AI — Module 4: Face Embedding and Unknown-Face Clustering

Takes Module 3's face crops, computes a pretrained face embedding for each (**SFace** through OpenCV), L2-normalises it,
and groups similar observations with **DBSCAN on cosine distance**. Groups receive provisional anonymous IDs
`U01`, `U02`, ...; faces that fit no group stay **unassigned** (`cluster_id: null`). It writes
`embeddings/*.npy`, `metadata/clustering_manifest.json` and a contact sheet for visual inspection.

**A cluster is a group of visually similar face observations. It is not a verified person.** IDs mean something only
inside one run (they change with parameters or new footage), say nothing about movement between cameras, and never
carry a name. This module does not re-detect faces, correlate events, use timestamps to merge anything, or identify
anyone. It imports nothing from Modules 1-3.

**Python / dependencies:** same environment as Modules 1-3, plus **scikit-learn** (`pip install -r requirements-dev.txt`).

## Model and method (verified against current documentation)

| | SFace (used) |
|---|---|
| What | MobileFaceNet trained with the SFace loss; ONNX file from the OpenCV Zoo |
| Install | nothing beyond OpenCV >= 4.5.4: `cv2.FaceRecognizerSF` (use OpenCV 4.x) |
| Weights | one file, `face_recognition_sface_2021dec.onnx`, about 38.7 MB, that you place yourself; never auto-downloaded |
| Licence | Apache 2.0 (OpenCV Zoo README) |
| Output | 128-dimension embedding of a 112x112 aligned face |
| Alignment | OpenCV's `alignCrop` uses the 5 YuNet landmarks. Module 3 stores them, so no re-detection is needed |
| Published accuracy | 0.994 on LFW (an easy, mostly frontal benchmark: **not** a CCTV figure) |

API used (from OpenCV's docs): `FaceRecognizerSF.create(model, config, backend_id, target_id)`, `alignCrop(image, face_row)`
with the 15-value detector row, `feature(aligned)`. OpenCV performs the model's input preprocessing inside `feature`; this
module adds none. Embeddings are then L2-normalised so cosine similarity is a dot product and distance is `1 - similarity`.

**Trade-off:** SFace is small and installs reliably, but a larger ArcFace-class model is likely to be more accurate on poor
CCTV faces. Other models were not evaluated here; the `FaceEmbedder` interface (`embed`, `describe`, `dimension`, `version`)
lets you register one in `EMBEDDER_REGISTRY` without changing the pipeline. Check any model's licence and weights source first.

**DBSCAN:** needs no preset cluster count, leaves outliers as noise, and is deterministic for a fixed input order.
Trade-offs: one global `eps` fits all faces badly, similar faces can chain into one cluster, and anyone seen only once stays
unassigned. OpenCV documents 0.363 as the same-identity cosine threshold for pair verification on its benchmark. That is
context only, **not** a clustering threshold: the default `eps = 0.5` (similarity >= 0.5) is an **uncalibrated** starting point.

## Setup

```bash
cd module4_embedding_clustering
# reuse the same virtual environment as Modules 1-3
pip install -r requirements-dev.txt        # adds scikit-learn
```

Get the model (one time, see `models/README.md`):

```bat
curl.exe -L -o models\face_recognition_sface_2021dec.onnx https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx
python face_embedding_clustering.py --check-model --check-image "path\to\faces\DET_000000.jpg" "path\to\faces\DET_000001.jpg"
```

The check prints the embedding size, SHA-256 and, for two crops, their cosine similarity. Two crops of one person should score
clearly higher than crops of two different people; that is a quick sanity test of your model and OpenCV, not an accuracy test.

## Usage

Run Modules 1-3 first. `--run-dir` is the directory holding Module 3's `faces/` and `metadata/` (by default the same run folder).

```bash
python face_embedding_clustering.py --run-dir "path/to/outputs/case01"
python face_embedding_clustering.py --verify-run "path/to/outputs/case01"
```

```python
from face_embedding_clustering import EmbeddingClusteringConfig, generate_embeddings_and_cluster
res = generate_embeddings_and_cluster("outputs/case01", config=EmbeddingClusteringConfig(eps=0.5, min_samples=2))
print(res.status, res.cluster_count, res.noise_observation_count)       # "complete" | "partial" | "failed"
```

`generate_embeddings_and_cluster(run_dir, detection_manifest_path=None, output_dir=None, config=None, embedder=None)`
never raises for expected failures.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--run-dir`, `--manifest`, `--output-dir` | required / default paths / run dir | input location and output root |
| `--model` | `$TRACE_AI_SFACE_MODEL`, else `models/face_recognition_sface_2021dec.onnx` | embedding model |
| `--device` | `cpu` | `cuda` only with a CUDA-enabled OpenCV build; errors instead of silently using CPU |
| `--min-crop-size` | `40` | crops with a shorter side below this are skipped (kept in the manifest) |
| `--eps` | `0.5` | DBSCAN radius as cosine distance. **Uncalibrated** |
| `--min-samples` | `2` | DBSCAN `min_samples` (counts the point itself) |
| `--min-cluster-size` | `2` | evidence rule: minimum members for a valid cluster |
| `--min-distinct-frames` | `2` | evidence rule: members must come from at least this many frames |
| `--existing` | `fail` | `fail` or `overwrite` |
| `--no-contact-sheet`, `--sheet-clusters`, `--sheet-per-cluster` | on, `40`, `10` | contact sheet controls |
| `--verify-run DIR [--no-recluster]` | — | check an output, including that re-clustering reproduces it |
| `--check-model [--check-image A [B]]`, `--make-contact-sheet DIR` | — | utilities |
| `--sweep DIR`, `--eps-values`, `--min-samples-values`, `--labels`, `--evaluate DIR`, `--export-labels-template DIR` | — | calibration tools (below) |

**Exit codes:** `0` complete, `1` failed, `2` invalid arguments/config, `3` partial.

## Output

```
<output root>/
├── embeddings/embeddings.npy            # L2-normalised float32 (n_valid, D); clustering runs on exactly this
├── embeddings/embeddings_raw.npy        # raw model output, same shape
├── clusters/contact_sheet.jpg           # one row of crops per cluster + an "unassigned" row
└── metadata/clustering_manifest.json
```

`examples/sample_run/` is a complete chain (see "Example" below). Schema: `clustering_manifest.schema.json`.

### `clustering_manifest.json`

Top level (required): `schema_version` ("1.0"), `run_id`, `source_detection_manifest`, `embedding_model`
(name, version, dimension, file, SHA-256, ...), `embedding_dimension`, `embedding_normalization`, `similarity_metric`,
`clustering_algorithm`, `clustering_parameters`, `processing_status`, `input_detection_count`, `valid_embedding_count`,
`failed_embedding_count`, `cluster_count`, `noise_observation_count`, `observations`, `clusters`.

Each observation (required): `detection_id`, `frame_id`, `source_frame_index`, `timestamp_ms`, `face_crop_path`,
`embedding_path`, `embedding_index` (row in the `.npy`), `embedding_status`, `cluster_id` (or null), `error` when not embedded.
Each cluster (required): `cluster_id`, `member_detection_ids`, `member_count`, `first_observed_timestamp_ms`,
`last_observed_timestamp_ms` (earliest/latest member timestamps; they do **not** prove continuous presence).

```json
{"cluster_id": "U01", "member_detection_ids": ["DET_000000", "DET_000001"], "member_count": 2,
 "first_observed_timestamp_ms": 0, "last_observed_timestamp_ms": 2000, "distinct_frame_count": 2,
 "same_frame_conflict_count": 0, "quality_flags": [], "representative_detection_id": "DET_000000"}
```

| Rule | Detail |
|---|---|
| Counts | `input_detection_count = valid + failed + skipped`; `valid = clustered + noise`. `failed_embedding_count` is crops that could not be embedded; too-small crops are `skipped_embedding_count` |
| `embedding_status` | `success`; `failed` (unreadable crop, model error, NaN/inf, wrong size, zero vector); `skipped` (shorter side < `min_crop_size`). Failed and skipped observations stay in the manifest with `cluster_id: null` |
| `processing_status` | `complete`; `partial` if any observation **failed** (skipped crops alone do not make it partial); `failed` if there are detections but none could be embedded. A manifest is still written when failed. Module 5 must refuse `failed` |
| Cluster IDs | clusters passing the evidence rules are sorted by (earliest member `timestamp_ms`, smallest detection number) and numbered `U01`, `U02`, ... (width grows past 99). The numbering never depends on DBSCAN's internal labels, so the same run always gives the same IDs. Not stable across runs |
| Evidence rules | a DBSCAN group is dissolved into unassigned if it has fewer than `min_cluster_size` members or spans fewer than `min_distinct_frames` frames (a "recurring" observation needs more than one frame). Dissolved groups are listed in `dissolved_clusters`; each affected observation gets a `noise_reason` |
| Quality flag | `same_frame_conflict`: two faces from one frame cannot be one person, so such a cluster may have merged different people. It is flagged and warned about, not silently split |
| Per observation (additive) | `processed_image_path`, `bbox_xyxy`, `detection_confidence`, `crop_width/height`, `alignment` (`landmarks_5pt` or `resize_only`), `cluster_similarity`, `noise_reason`, `warnings` |
| Top level (additive) | `source_video`, `source_video_id`, `alignment_counts`, `dissolved_clusters`, `embedding_files`, `contact_sheet`, `id_assignment_rule`, `provisional_notice`, `warnings`, library versions |

### How the next stage (evidence index) uses it

It combines this manifest with Module 3's detection manifest. It must not import this module; copy the pattern
(`join_observations` in this file shows it). **Unassigned observations are kept.**

```python
import json
from pathlib import Path
root = Path("outputs/case01")
cm = json.loads((root / "metadata" / "clustering_manifest.json").read_text())
dm = json.loads((root / "metadata" / "detection_manifest.json").read_text())
assert cm["processing_status"] != "failed"
det = {d["detection_id"]: d for f in dm["frames"] for d in f.get("detections", [])}
for o in cm["observations"]:
    record = {"cluster_id": o["cluster_id"],                       # None = unassigned
              "embedding_ref": (o["embedding_path"], o["embedding_index"]),
              "face_crop_path": o["face_crop_path"], "bbox_xyxy": det[o["detection_id"]]["bbox_xyxy"],
              "confidence": det[o["detection_id"]]["confidence"], "frame_id": o["frame_id"],
              "source_frame_index": o["source_frame_index"], "timestamp_ms": o["timestamp_ms"],
              "source_video_id": cm["source_video_id"]}
```

## Calibrating and evaluating on your footage (do this before trusting the clusters)

No threshold is universal; the defaults are guesses. A workable procedure:

1. Run the module, open `clusters/contact_sheet.jpg`, and note obvious merges (different people in one row) and splits.
2. `--export-labels-template <run>` writes `clusters/labels_template.csv`. Copy it to a new name (e.g. `labels.csv`) and fill the
   `identity_label` column for a sample of crops (your own labels such as `A`, `B`; leave unknown ones blank). Label a mix of
   people, including several crops per person across different frames, and ideally 50+ crops.
3. `--sweep <run> --eps-values 0.3,0.4,0.5,0.6 --min-samples-values 2,3 --labels labels.csv` re-clusters the **saved embeddings**
   (no model needed) and prints, per setting: clusters, noise, largest cluster, same-frame-conflict clusters and, with labels, ARI,
   V-measure and pairwise precision/recall. Pairwise precision falling means different people are merging; recall falling means one
   person is being split.
4. Re-run with your chosen values (`--eps ... --existing overwrite`), then `--evaluate <run> --labels labels.csv`.

Cautions: unassigned observations count as singletons (never as correct merges); tuning and reporting on the same small label
set overstates quality, so keep some labelled crops aside; a handful of labels gives noisy numbers and the tool warns below 30.
Cluster IDs can change between runs, so labels refer to `detection_id`, not to `U01`.

## Behaviour notes

- Observations are processed in detection-manifest order; failures are isolated per crop; nothing is silently dropped.
- Clustering runs on the saved float32 embeddings, so `--verify-run` can recompute DBSCAN and require the identical result.
  DBSCAN has no random component (`random_seed` is recorded only); border points depend on input order, which is fixed.
- Landmarks from Module 3 are shifted into crop coordinates for alignment. Without landmarks the crop is only resized, which is
  less accurate; mixed methods are warned about and recorded per observation.
- Overwrite removes only this module's files (`embeddings.npy`, `embeddings_raw.npy`, `contact_sheet.jpg`, the manifest), after the
  model loaded and the input manifest validated; your label files are never touched.

## Tests

```bash
pytest -v          # from module4_embedding_clustering/
```

46 tests (+1 skipped until the model file is present): manifest loading and all invalid-manifest cases, frames with no
detections, missing/corrupt/empty/unsafe crops, too-small crops, NaN/inf/zero/wrong-size embeddings, embedder exceptions,
normalisation and raw/normalised consistency, similarity helpers, clearly separable identities with outliers as noise,
deterministic ID assignment independent of DBSCAN's label numbering (including ties and 100+ clusters), evidence rules,
same-frame flags, metadata preservation, counts and timestamps, repeat-run identity, embeddings matching re-embedded crops,
landmark coordinate shifting, existing-output policy, config validation, contact sheets (including edge cases),
verifier tamper detection (including the re-clustering check), the SFace adapter against a fake `cv2.FaceRecognizerSF`
(documented call pattern, alignment vs resize, model errors, CUDA error), evaluation metrics against hand-computed
numbers, label CSV parsing, parameter sweeps, labels template, the next-stage join, schema consistency, logging, CLI,
and an integration test on **real face crops from Module 3's example output**.

Set nothing extra to run `test_real_sface_model_if_available`; it runs when the model file is in `models/`.

## Example (`examples/sample_run/`) — read this before showing it

Built by `examples/make_example_run.py` from the real face crops in Module 3's example run (one astronaut portrait, plus a
mirrored copy). Because the SFace model could not be downloaded in the offline development sandbox, the embeddings come from a
**test-only pixel stand-in** (`tests/standin_embedder.py`), not a face-recognition model. The example demonstrates the
mechanics (embeddings, DBSCAN, `U01`, an unassigned observation, manifest, contact sheet) on real crops and says nothing about
how SFace clusters faces. Run it with SFace on your own footage for real results.

## Measured results (honest scope)

- 46 tests passed (1 skipped) in the development sandbox through a minimal stand-in for pytest. **Please run the real
  `pytest -v`.** Modules 1-3 still pass (29, 33, 41).
- **SFace itself has not been run by the author** (no network for the 38.7 MB file). The adapter was verified against the
  documented API with a fake. Confirm your model with `--check-model --check-image`.
- DBSCAN timing (sandbox, 128-d synthetic vectors): about 6.5 s for 20,000 observations; model inference will dominate.
- **No recognition accuracy is claimed.** The labelled-evaluation tools exist so you can measure it on your own footage.

## Known limitations

- Embeddings are unreliable for low-resolution, blurred, occluded, masked, profile or poorly lit faces. Tiny crops are skipped
  at `min_crop_size`, but passing that limit does not guarantee a usable embedding.
- Similar-looking people can be merged; one person can be split across clusters (different pose, lighting, distance); chaining can
  join distant members through intermediates. Check `same_frame_conflict` flags and the contact sheet.
- One global `eps` is a compromise across faces of different quality; people seen once stay unassigned by design.
- IDs are provisional within a run only: not stable across runs, parameters or footage, and not proof of identity. Clustering
  does not establish a person's path across cameras. Do not merge identities by timestamp; this module does not.
- Resize-only embeddings (no landmarks) are less accurate than aligned ones.
- Single-threaded; no resume (overwrite rebuilds the whole run).
