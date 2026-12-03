# TRACE-AI — Module 5: Observation Metadata and Evidence Indexing

Joins the outputs of Modules 1–4 into one **validated, queryable evidence index**: one record per face detection,
carrying its provisional cluster, face crop, processed and original frame, timestamp, source video, bounding box,
confidence and embedding reference. An investigator can go from a cluster back to its crops, frames, times and video.

It **organises existing outputs only**. It does not re-detect faces, compute embeddings, change a cluster assignment, or
modify any source file. Cluster IDs (`U01`, `U02`, …) stay what Module 4 made them: **provisional anonymous groups of
visually similar faces, not identities**. Nothing here infers who someone is, where they went, or that they were present
anywhere beyond the recorded observations. **No model, LLM or GPU is involved**; this is plain data work.

**Dependencies:** none new. Building uses NumPy (reads `.npy` headers) and OpenCV (checks crop sizes), both already in your
environment. The query side (`EvidenceIndex`) uses only the Python standard library.

## Step 1 report — the real schemas and how they are integrated

Read from real outputs of a Module 1 → 4 chain (the example run shipped with Module 4):

| Source | What it holds | Path base |
|---|---|---|
| Module 1 `frame_manifest.json` | `frames[]`: `frame_id`, `source_frame_index`, `timestamp_ms`, `image_path`, size. Video: `source_video`, `source_video_id`, fps, size, frame count | own run root |
| Module 2 `preprocessing_manifest.json` | `frames[]`: `original_image_path`, `processed_image_path`, sizes, `status`. `source_run_dir`, `source_video(_id)` | own root; originals relative to `source_run_dir` |
| Module 3 `detection_manifest.json` | detections **nested** under `frames[]`: `detection_id`, `face_crop_path`, `bbox_xyxy`, `confidence`, crop size. Frame `status` success / failed / skipped | own root; images relative to `source_run_dir` |
| Module 4 `clustering_manifest.json` | **flat** `observations[]`: `embedding_path`, `embedding_index`, `embedding_status`, `cluster_id`, `error`; `clusters[]` | own root; crops relative to `source_run_dir` |

**Differences from the prompt's wording, and how they are handled (no change to Modules 1–4 was needed):**

| Prompt says | Real data | Adapter behaviour |
|---|---|---|
| `source_video_path` | `source_video` (the path exactly as given to Module 1) | renamed; recorded as supplied, not verified to exist |
| original frame path | Module 1 `image_path`; Module 2 `original_image_path` (different bases) | resolved through the `source_run_dir` chain; Module 1 preferred |
| path roots | each manifest's paths are relative to *its own* output root | roots are derived from the manifest locations; nothing depends on the working directory |
| detections per frame | nested in Module 3, flat in Module 4 | joined by `detection_id` |
| embedding path | one `embeddings.npy` + a row index per observation | recorded as `embedding_path` + `embedding_index`; array header checked (rows, columns) |
| cluster membership status | not stored | derived: `clustered` / `unassigned` (embedded, noise) / `not_embedded` (failed or skipped) / `unknown` / `invalid_cluster_reference` |
| statuses | success/partial (M1); complete/partial/failed (M2–4); per-frame and per-observation statuses | kept as recorded; upstream non-complete statuses raise a warning |
| duplicated fields (bbox, confidence, timestamps, crop path) | copied between modules | cross-checked; any disagreement is an error |

## Usage

Run Modules 1–4 into one shared output folder, then point Module 5 at the run folder:

```bat
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --verify
```

Queries read the existing index (nothing is rebuilt):

```bat
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --summary
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --list-clusters
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --cluster U01
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --observation DET_000003
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --trace DET_000003
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --time-range 0 5000
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --frame FRAME_000002
python module5_evidence_indexing\evidence_indexing.py --run-dir outputs\demo --unassigned [--embedded-only]
```

```python
from evidence_indexing import EvidenceIndexConfig, build_evidence_index, EvidenceIndex
res = build_evidence_index(EvidenceIndexConfig(run_dir="outputs/demo"))       # never raises for expected failures
print(res.status, res.record_count, res.error_count, res.warning_count)       # "complete" | "partial" | "failed"

idx = EvidenceIndex.load("outputs/demo")                                      # standard library only
idx.get_cluster_evidence("U01")            # members with crop, processed frame, original frame, bbox, time, video
idx.get_observation("DET_000003")          # one full record + its validation issues
idx.get_observations_in_time_range(0, 5000)    # inclusive, ordered by time then detection ID
idx.get_observations_by_frame("FRAME_000002")
idx.get_unassigned_observations()          # everything with no cluster (embedded_only=True: just the noise points)
idx.trace("DET_000003")                    # cluster -> crop -> processed frame -> original frame -> video, with timestamp
idx.resolve("faces/DET_000003.jpg")        # absolute path of a returned reference
```

Query results hold **references** (relative paths, IDs, times), never image data. Results are copies; changing one does not
alter the index.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--run-dir` | required for build | directory with `metadata/*.json` from Modules 1–4 |
| `--frame-manifest`, `--preprocessing-manifest`, `--detection-manifest`, `--clustering-manifest` | `<run-dir>/metadata/…` | override a manifest location |
| `--output-dir` | the run dir | index root (paths are then stored relative to it, e.g. `../../runA/faces/…`) |
| `--existing` | `fail` | `fail` or `overwrite` (only this module's three files are replaced) |
| `--no-csv`, `--no-crop-check` | off | skip the CSV export / skip decoding crops to compare sizes |
| `--index PATH` | — | query an index file directly |

**Exit codes:** build `0` complete, `3` partial, `1` failed, `2` invalid arguments; queries `0` found, `1` not found, `2` invalid
query (e.g. start after end).

## Output

```
<index root>/metadata/
├── evidence_index.json     # frames, clusters, evidence records, validation issues, source-manifest hashes
├── evidence_summary.json   # counts computed from the records
└── evidence_index.csv      # one row per record, for quick inspection (optional)
```

Schemas: `evidence_index.schema.json`, `evidence_summary.schema.json`. A complete sample (real chain output) is in
`examples/sample_run/`.

### The evidence record (one per detection)

`record_id` (unique even if a source repeats a detection ID), `run_id`, `source_video_id`, `source_video_path`, `frame_id`,
`source_frame_index`, `timestamp_ms`, `detection_id`, `cluster_id` (null = none), `face_crop_path`, `processed_image_path`,
`original_frame_path`, `bbox_xyxy` (`[x_min, y_min, x_max, y_max]`, processed-image pixels, max exclusive), `detection_confidence`,
`crop_width`, `crop_height`, `embedding_path`, `embedding_index`, `embedding_dimension`, `embedding_status`
(`success` / `failed` / `skipped` / `missing`), `cluster_membership_status`, `evidence_validation_status`
(`valid` / `warning` / `invalid`), `issue_codes`, `error` (Module 4's message for a failed embedding).
Additive, copied from the sources: `crop_bbox_xyxy`, `bbox_xyxy_original_frame`, `cluster_similarity`, `noise_reason`, `alignment`,
`detection_source`.

Missing values stay `null`; nothing is invented. **One record per detection**: several faces in one frame stay several records.
Detections that were not embedded, or have no cluster, are kept.

### Frames and clusters

`frames[]` has every frame (including ones with no faces) with its original and processed paths, per-stage statuses and the
IDs of its detections, so an investigator can open the frame. `clusters[]` is **computed from the records**: members,
`member_count`, first/last observed time, `distinct_frame_count`, `same_frame_conflict_count`, `quality_flags`. First/last are the
earliest and latest *observation* times; they do not prove continuous presence.

### Counts are computed, never copied

Every figure in `evidence_summary.json` is recounted from the records. The source manifests' own declared counts are shown
under `declared_vs_computed`, and any difference raises `DECLARED_COUNT_MISMATCH`.

## Validation

Every issue has a severity, a code and a message, and nothing is dropped. The index is **`complete`** when there are no errors
(warnings are allowed), **`partial`** when any error exists (a missing file, a bad reference, a mismatch), and **`failed`** — with
no index written — when the inputs cannot be trusted at all (a required manifest missing or unreadable, an unsupported schema,
or run IDs / video IDs that disagree). A record is `invalid` if it has any error, `warning` if only warnings, otherwise `valid`.

| Severity | Codes |
|---|---|
| **error** | `DUPLICATE_DETECTION_ID`, `DUPLICATE_FRAME_ID`, `DUPLICATE_CLUSTER_ID`, `FRAME_IDENTITY_MISMATCH`, `FRAME_NOT_IN_UPSTREAM`, `DETECTION_FIELD_MISMATCH`, `ORPHAN_OBSERVATION`, `MISSING_CLUSTERING_OBSERVATION`, `INVALID_BBOX`, `INVALID_CONFIDENCE`, `INVALID_EMBEDDING_STATUS`, `INVALID_CLUSTER_REFERENCE`, `CLUSTER_MEMBER_MISSING`, `CLUSTER_MEMBERSHIP_MISMATCH`, `CLUSTER_ID_ON_UNEMBEDDED`, `MISSING_CROP_FILE`, `UNREADABLE_CROP`, `MISSING_PROCESSED_IMAGE`, `MISSING_ORIGINAL_FRAME`, `MISSING_EMBEDDING_REFERENCE`, `MISSING_EMBEDDING_FILE`, `UNREADABLE_EMBEDDING_FILE`, `EMBEDDING_INDEX_OUT_OF_RANGE`, `EMBEDDING_INDEX_DUPLICATE`, `EMBEDDING_DIMENSION_MISMATCH` |
| **warning** | `NOT_EMBEDDED`, `SAME_FRAME_CONFLICT`, `CLUSTER_DECLARED_VALUE_MISMATCH`, `DECLARED_COUNT_MISMATCH`, `TIMESTAMP_FPS_MISMATCH`, `CROP_SIZE_MISMATCH`, `EMBEDDING_ARRAY_ROWS_MISMATCH`, `FRAME_MISSING_DOWNSTREAM`, `ORIGINAL_FRAME_UNRESOLVED`, `MISSING_OPTIONAL_MANIFEST`, `UPSTREAM_NOT_COMPLETE`, `NO_DETECTIONS`, `NO_CLUSTERS` |

Duplicates are **kept** as separate records (each with its own `record_id`) and flagged; an observation that Module 3 never
produced becomes an `invalid` orphan record; a detection that Module 4 never saw becomes a record with `embedding_status: missing`
and `cluster_membership_status: unknown`. The frame and preprocessing manifests are optional: if absent, a warning is raised and
the fields only they provide (original frame path, video fps) stay null.

`--verify` re-checks a built index: record counts, the summary recomputed from the records, cluster members and times, that the
**source manifests have not changed since the build** (SHA-256; a changed manifest means a stale index), and that referenced files
still exist.

## Tests

```bash
pytest -v          # from module5_evidence_indexing/
```

39 tests build complete Module 1–4 output sets in the real schemas (with image, crop and embedding files) and then break them
deliberately: valid set, summary counts from records, wrong declared counts, record content and one-record-per-detection,
empty detection lists, noise and un-embedded observations, missing crop / processed / original / embedding files, embedding index
problems, unreadable and wrong-size crops, invalid cluster references, missing members and membership mismatches, same-frame
conflicts, computed (not copied) cluster times, duplicate IDs, orphan and missing observations, cross-manifest mismatches (time,
bbox, confidence, crop path, fps), frame-set disagreements, invalid boxes, upstream statuses, absolute and relative paths, a
separate output directory, explicit manifest paths, absent optional manifests, every failed-run case, config validation, sources
never modified, deterministic rebuilds, the existing-output policy, CSV export, all query functions and edge cases,
cluster-to-crop-to-frame-to-time-to-video traceability, `--verify` tamper and staleness detection, schema consistency, logging, the
CLI, a check that the query side imports no OpenCV/NumPy and no other module, and an integration test on the **real chain output**
in Module 4's example folder.

## Measured results (honest scope)

- All 39 tests passed in the development sandbox through a minimal stand-in for pytest (pytest could not be installed there).
  **Please run the real `pytest -v`.** Modules 1–4 still pass unchanged (29, 33, 41 + 1 skipped, 46 + 1 skipped).
- Speed (sandbox, 3,000 synthetic records): build about 0.7 s, loading the 4 MB index about 0.03 s, a query a few milliseconds,
  `--verify` about 0.1 s. The index is plain JSON held in memory; this is comfortable into the tens of thousands of records.
- The only real chain output tested is the shipped example, whose detections and embeddings came from **test-only stand-ins**
  (Haar cascade and a pixel vector), so its confidence of 1.0 and its cluster say nothing about YuNet or SFace. **I have not run
  Module 5 on your own YuNet/SFace run**; try it with the commands above and send me the result if anything is flagged.

## Known limitations

- A record is only as good as its sources: Module 5 checks that referenced files exist, crops decode and sizes agree, but it does
  not judge image content or the quality of detections and clusters.
- `source_video_path` is recorded exactly as given to Module 1 and is not checked (the video may have moved).
- Original frames are checked for existence only, not decoded.
- Cluster IDs are provisional, per run, and not stable across runs; observation times are not proof of presence; `U`-numbers are
  not evidence of identity, and nothing here supports claims about movement.
- The whole index is loaded into memory; there is deliberately no database (use a different store if you outgrow JSON).
- Duplicate detection IDs make `get_observation` ambiguous: it returns the first record and lists the others.
