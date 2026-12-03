# TRACE-AI — Module 6: Event Correlation and Knowledge Graph

Builds an **explicit, documented graph of what the evidence supports** from the Module 5 evidence index, plus a deterministic
**event-correlation report**, a GraphML export, and a self-contained HTML timeline for inspection. Every relationship states
*how it is known* (observed / inferred / uncertain), which rule produced it, and which evidence supports it.

**What this is not.** A face observation is not an event. An `AnonymousPerson` is a *provisional cluster of visually similar
faces from one run*, never an identity. Timestamps alone never create movement, travel, causality or identity claims: those
edges do not exist. Camera, location and event information appears **only** if you supply it in separate, clearly identified
files; none is ever invented or generated. No model, LLM or GPU is used; building and querying use only the Python standard
library (numpy is needed only for the optional candidate matching). It reads the evidence index only (no imports from Modules 1–5).

## Step 1 — what the project actually contains

Inspected in the real evidence index (Module 5 output of a genuine Module 1 → 4 chain) and every upstream manifest:

| Available | Where |
|---|---|
| Source-video identifier and path, fps, size | `source_video` (`VID_…`; path exactly as given to Module 1) |
| Timestamps and frame references | `frames[]`: `timestamp_ms` (**nominal offset from video start, not wall-clock**), source frame index, original/processed paths |
| Face detections, confidence, boxes | `evidence_records[]` |
| Anonymous cluster IDs, membership, similarity to cluster centroid | `clusters[]`, `cluster_id`, `cluster_similarity` (Module 4, provisional) |
| Embedding references | `embedding_path` + `embedding_index` |

| **Not present anywhere** | Consequence |
|---|---|
| Camera identifiers, camera locations | no `Camera`/`Location` nodes unless you supply camera metadata |
| Scene or event annotations | no `Event` nodes unless you supply annotations |
| Wall-clock/capture time | cross-video or real-time correlation is not possible |

So the default graph is an **identity-and-time graph**: `Video`, `Frame`, `Observation`, `AnonymousPerson`.

## Graph model

Node IDs are stable and derived from source IDs. They include the run ID where the source ID is run-scoped, so `U01` of one run
can never be confused with `U01` of another (cluster IDs are not stable across runs).

| Node type | ID | Created |
|---|---|---|
| `Video` | `Video:<source_video_id>` | always |
| `Frame` | `Frame:<run_id>:<frame_id>` | always |
| `Observation` | `Observation:<run_id>:<detection_id>` | one per detection, including noise and not-embedded ones |
| `AnonymousPerson` | `AnonymousPerson:<run_id>:<cluster_id>` | one per declared provisional cluster |
| `Camera`, `Location` | `Camera:<camera_id>`, `Location:<location_id>` | **only** with camera metadata that maps this run's video |
| `Event` | `Event:<event_id>` | **only** with event annotations (the label is the annotator's own words) |

| Relation | Endpoints | Class | Created |
|---|---|---|---|
| `CONTAINS_FRAME` | Video → Frame | observed | always |
| `HAS_OBSERVATION` | Frame → Observation | observed | always; every observation links to its source frame and record |
| `OBSERVED_AS` | Observation → AnonymousPerson | **inferred** (provisional) | clustered observations only; unassigned/not-embedded ones get no edge |
| `PRECEDES` | Frame → Frame | inferred | adjacent frames in the video's extracted-frame order. **Timeline adjacency only: not movement, not between observations** |
| `OBSERVED_BY_CAMERA` | Observation → Camera | inferred | only with camera metadata (the observation's video is mapped to that camera) |
| `LOCATED_AT` | Camera → Location | observed | only with camera metadata |
| `ASSOCIATED_WITH_EVENT` | Frame → Event | inferred (`basis: time_overlap`) | frame time inside your annotated range; **does not imply anyone in the frame is involved** |
| | Observation → Event, AnonymousPerson → Event | observed (`basis: annotation_detection_ids / annotation_cluster_ids`) | only when your annotation names them explicitly |
| `POSSIBLY_SAME_PERSON_AS` | AnonymousPerson ↔ AnonymousPerson | **uncertain** | **opt-in, off by default** (see below) |

**Evidence classes:** `observed` = stated verbatim by an input file · `inferred` = produced by a deterministic rule from those
inputs · `uncertain` = a candidate that is not established. Every edge also carries: `evidence` references (record IDs, frame IDs,
cluster IDs, annotation or camera entries), `provenance` (source file, rule, a plain-language explanation), `attributes`, and an
`uncertainty` label where the claim is provisional (cluster membership) or uncertain (candidates).

**Deliberately not created** (and listed in every output under `not_supported`): movement/paths, cross-video or cross-camera
relationships (one evidence index describes one run and one video), any identity relation, wall-clock correlation, event labels
generated from timestamps, merging of clusters.

## Optional inputs (separate files, clearly identified)

Both are optional. The example files in `examples/` are **format illustrations with placeholder content** (`EXAMPLE_…`), not real
metadata; the shipped default graph does not use them.

**Camera metadata** (`--camera-metadata`): `locations[]` (`location_id`, `name`), `cameras[]` (`camera_id`, `name`, optional
`location_id`), `videos[]` (`source_video_id` or `source_video_path`, `camera_id`). Camera and location nodes are created only
for the camera mapped to this run's video; unmatched entries raise a warning. A file that refers to an unknown camera or location
is rejected.

**Event annotations** (`--events`): `events[]` with `event_id`, `label` (your own words), `start_ms`, `end_ms`; optional
`description`, `annotated_by`, `notes`, `source_video_id`, `detection_ids`, `cluster_ids`. Without `detection_ids`/`cluster_ids` an
event is linked to **frames by time range only**.

## Usage

Run Modules 1–5 first. `--run-dir` is the run folder holding `metadata\evidence_index.json` (outputs are written beside it).

```bat
python module6_knowledge_graph\knowledge_graph.py --run-dir <run folder>
python module6_knowledge_graph\knowledge_graph.py --run-dir <run folder> --verify
python module6_knowledge_graph\knowledge_graph.py --run-dir <run folder> --camera-metadata cam.json --events events.json
```

Queries read the existing graph (nothing is rebuilt) and return **evidence references**, not image data:

```bat
... --run-dir <run folder> --summary                 # counts, validation issues, and what is NOT supported
... --run-dir <run folder> --list-persons
... --run-dir <run folder> --person U01              # observations in time order, with crop/frame references and evidence
... --run-dir <run folder> --events-for U01          # explicit links (observed) vs time overlap (inferred)
... --run-dir <run folder> --time-range 0 5000
... --run-dir <run folder> --neighbors Observation:<run_id>:DET_000003 [--relation OBSERVED_AS]
... --run-dir <run folder> --edge EDGE_xxxxxxxxxxxx  # why a relationship exists: class, rule, explanation, evidence
```

```python
from knowledge_graph import KnowledgeGraphConfig, build_knowledge_graph, KnowledgeGraph
res = build_knowledge_graph(KnowledgeGraphConfig(run_dir="output/demo"))          # never raises for expected failures
kg = KnowledgeGraph.load("output/demo")                                          # standard library only
kg.get_person_observations("U01")        # ordered observations + evidence
kg.get_related_events("U01")             # events with link_bases, evidence_class, supporting observation/frame IDs
kg.get_observations_in_time_range(0, 5000)
kg.get_graph_neighbors(node_id, relation=None, direction="both")
kg.get_evidence_for_relationship(edge_id)
```

**Options:** `--output-dir`, `--existing {fail,overwrite}`, `--no-graphml`, `--no-html`, `--burst-gap-ms 3000`,
`--candidate-matching`, `--candidate-min-similarity 0.5`, `--candidate-min-members 2`, `--evidence-index PATH`.
**Exit codes:** build `0` complete · `3` partial · `1` failed · `2` invalid arguments; queries `0` found · `1` not found · `2` invalid query.

## Outputs

```
<run folder>/metadata/knowledge_graph.json     # nodes, edges, evidence classes, provenance, validation, not_supported
<run folder>/metadata/event_correlation.json   # candidate groups, supporting observation IDs, timestamps, rules
<run folder>/graph/knowledge_graph.graphml     # for Gephi / yEd / NetworkX (loads in NetworkX)
<run folder>/graph/knowledge_graph.html        # offline timeline viewer: double-click to open
```

Schemas: `knowledge_graph.schema.json`, `event_correlation.schema.json`. Samples built from **real chain output**:
`examples/sample_run/` (default graph) and `examples/with_example_inputs/` (same run plus the illustrative camera/event files).

**IDs are deterministic.** Edge IDs are `EDGE_` + the first 12 hex characters of SHA-1 of `relation|source|target`; nodes and edges are
sorted; a rebuild is identical apart from `built_utc`. Paths in nodes are relative to the output folder (they contain `..` if you
use a separate `--output-dir`).

**GraphML note.** Every edge is written as directed (a directed/undirected mix is rejected by NetworkX); the true meaning of the
only undirected relation, `POSSIBLY_SAME_PERSON_AS`, is in the `directed_semantics` data attribute.

**HTML timeline.** One row per provisional cluster, plus "unassigned" and "not embedded" rows. Dots are observations; click one for
its evidence and face-crop thumbnail (the crop appears when the HTML sits in its run folder). Faint bars are *observation bursts*;
shaded bands are events **you** annotated; a red ring marks an evidence problem. It is one self-contained file (no internet,
no libraries). The whole graph is embedded, so it grows with the run (about 6 MB at 3,000 observations; use `--no-html` for very
large runs).

## Event correlation (`event_correlation.json`)

Deterministic `candidate_groups`, each with `group_type`, `evidence_class`, `rule`, `supporting_observation_ids`, `timestamps_ms`:

| Group | Rule | Class |
|---|---|---|
| `provisional_person` | observations of one Module 4 cluster in time order; first/last observed; **bursts** split the sightings where the gap exceeds `--burst-gap-ms` | inferred |
| `co_observation` | members of two clusters appear in the same frame (does not establish any relationship between the people) | inferred |
| `event_association` | explicit links named in your annotation (observed) and observations inside the annotated range (inferred, no involvement implied) | observed / inferred |
| `possible_same_person` | opt-in candidate matching | uncertain |

First/last observed times are the earliest and latest *observations*; bursts group sightings by gap. Neither proves continuous presence.

## Candidate matching (opt-in, uncertain)

With `--candidate-matching`, two clusters become a `POSSIBLY_SAME_PERSON_AS` candidate when **all** hold: both have at least
`--candidate-min-members` embedded members; the cosine similarity of their mean embeddings is at least `--candidate-min-similarity`;
and **they never appear in the same frame** (two faces in one frame cannot be one person). It reads `embeddings.npy` read-only and
never changes a cluster. The edge carries the similarity, threshold, rule ID `centroid_cosine_similarity_without_cooccurrence_v1`
and an uncertainty label. DBSCAN already kept these clusters separate; a candidate may reflect two similar-looking people or one
person split by clustering. The default threshold is **uncalibrated**. Never read a candidate as evidence of identity.

## Validation

Every issue has a severity, a code and a message. **`complete`** = no errors (warnings allowed); **`partial`** = at least one error
(e.g. an observation whose frame is missing: kept, with no invented link); **`failed`** = unusable input (missing/invalid evidence
index, malformed camera or event file): nothing is written.

| Severity | Codes |
|---|---|
| error | `DUPLICATE_FRAME`, `DUPLICATE_CLUSTER`, `DUPLICATE_OBSERVATION_ID`, `OBSERVATION_FRAME_MISSING`, `OBSERVATION_FRAME_MISMATCH`, `OBSERVATION_WITHOUT_FRAME`, `MEMBERSHIP_MISMATCH`, `PERSON_MEMBER_MISSING` |
| warning | `INDEX_NOT_COMPLETE`, `EVIDENCE_RECORD_INVALID`, `SAME_FRAME_CONFLICT`, `NO_OBSERVATIONS`, `VIDEO_ID_MISSING`, `CAMERA_METADATA_UNUSED`, `VIDEO_NOT_MAPPED_TO_CAMERA`, `EVENT_NO_FRAMES`, `EVENT_REFERENCE_UNKNOWN`, `EVENT_VIDEO_MISMATCH`, `CANDIDATE_MATCHING_SKIPPED` |

`--verify` re-checks a built graph: unique node/edge IDs; every edge ID recomputed; endpoint types allowed per relation; the evidence
class of every edge matches the model; every edge has evidence, a rule and an explanation; uncertain and provisional edges carry their
labels; no camera/location/event node without the supplied input; every observation has exactly one source-frame edge; `PRECEDES` is
exactly the adjacent-frame chain; `OBSERVED_AS` edges equal the cluster membership in the evidence index; the correlation report agrees;
and the **evidence index has not changed since the build** (SHA-256; otherwise the graph is stale).

## Tests

```bash
pytest -v          # from module6_knowledge_graph/
```

45 tests build evidence indexes in the exact Module 5 schema (with designed embeddings) and test: the default graph, stable run-scoped
IDs and deterministic rebuilds, observation-to-frame/record links, membership matching the index, class/rule/evidence on every edge,
`PRECEDES` as frame adjacency only (even from shuffled input), the absence of unsupported edges and the `not_supported` statements,
camera metadata (mapping, mismatches, invalid files), event annotations (inclusive time ranges, explicit links, unknown references,
video mismatch, invalid files), explicit-vs-overlap separation in `get_related_events`, time ordering, bursts and co-observation groups,
candidate matching (off by default, uncertainty labels, same-frame veto, threshold, member minimum, never merges, graceful skip),
empty/minimal/partial/failed inputs, duplicates, exports (GraphML parse, NetworkX load when available, safe HTML embedding, execution of
the generated HTML script against a fake DOM when Node is available), every query function, `--verify` tamper and staleness detection,
sources never modified, separate output folder, the standard-library-only query side, schemas, logging, the CLI, and an integration test
on **real chain output**.

## Measured results (honest scope)

- All 45 tests passed in the development sandbox through a minimal stand-in for pytest (it could not be installed there).
  **Please run the real `pytest -v`.** Modules 1–5 still pass unchanged.
- The sample outputs come from Module 5's example run: **3 frames and 3 detections whose detector and embedder were test-only
  stand-ins**, so they illustrate the structure and say nothing about YuNet/SFace. **I have not run Module 6 on your own run.**
- The HTML timeline was **checked by a syntax check and by executing its script against a fake DOM (one dot per observation, details
  panel filled on click); it has not been opened in a real browser by me.** Please open `graph\knowledge_graph.html` and tell me
  anything that looks wrong.
- Speed (sandbox, 3,000 synthetic observations, 8 clusters): build about 0.7 s, load 0.06 s, a query about 2 ms, `--verify` 0.17 s;
  `knowledge_graph.json` 8.4 MB, GraphML 4.4 MB, HTML 6 MB.

## Known limitations

- Without camera/location metadata and annotations the graph can only express identity-and-time structure; this is by design.
- `OBSERVED_AS` is only as good as Module 4's clustering (provisional, uncalibrated). Check `SAME_FRAME_CONFLICT` flags.
- Timestamps are nominal video offsets; there is no wall-clock time, so nothing can be correlated across videos or with real-world time.
- One evidence index (one run, one video) per graph; cross-video relationships are not implemented or evaluated.
- Event labels are only what you wrote; time-range overlap says nothing about involvement.
- The graph is held in memory and the HTML embeds all of it; very large runs should use `--no-html`.
- Candidate matching is a coarse, uncalibrated second opinion, not a re-clustering.
