
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Project structure
IMPLEMENTATION_DIR = BASE_DIR
PROJECT_DIR = BASE_DIR.parent

SAMPLE_DIR = PROJECT_DIR / "sample"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"

M1 = IMPLEMENTATION_DIR / "module1_frame_extraction"
M2 = IMPLEMENTATION_DIR / "module2_preprocessing"
M3 = IMPLEMENTATION_DIR / "module3_face_detection"
M4 = IMPLEMENTATION_DIR / "module4_embedding_clustering"
M5 = IMPLEMENTATION_DIR / "module5_evidence_indexing"
M6 = IMPLEMENTATION_DIR / "module6_knowledge_graph"

M1_SCRIPT = M1 / "frame_extraction.py"
M2_SCRIPT = M2 / "preprocessing.py"
M3_SCRIPT = M3 / "face_detection.py"
M4_SCRIPT = M4 / "face_embedding_clustering.py"
M5_SCRIPT = M5 / "evidence_indexing.py"
M6_SCRIPT = M6 / "knowledge_graph.py"


# ============================================================
# EXECUTION HELPERS
# ============================================================

def get_python() -> str:
    """
    Prefer Module 1's virtual environment because it is expected
    to contain the project's shared computer-vision dependencies.
    """

    venv_python = M1 / ".venv" / "Scripts" / "python.exe"

    if venv_python.exists():
        return str(venv_python)

    return sys.executable


PYTHON = get_python()


def run_step(
    title: str,
    script_dir: Path,
    command: list[str],
) -> bool:
    """
    Run one module command.

    Exit code:
        0 = success
        3 = partial result; continue with a warning
        other = failure; stop the pipeline
    """

    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)

    print("Working directory:", script_dir)
    print("Command:", subprocess.list2cmdline(command))
    print()

    if not script_dir.exists():
        print(f"[ERROR] Module directory does not exist: {script_dir}")
        return False

    try:
        result = subprocess.run(
            command,
            cwd=script_dir,
            check=False,
        )

    except FileNotFoundError as exc:
        print(f"[ERROR] Could not start process: {exc}")
        return False

    except KeyboardInterrupt:
        print("\n[STOPPED] Pipeline interrupted by user.")
        raise

    if result.returncode == 0:
        print(f"\n[SUCCESS] {title}")
        return True

    if result.returncode == 3:
        print(f"\n[WARNING] {title} completed with partial results.")
        return True

    print(
        f"\n[FAILED] {title} "
        f"(exit code: {result.returncode})"
    )
    return False


def run_module(
    title: str,
    script: Path,
    script_dir: Path,
    arguments: list[str],
) -> bool:
    """Run a module using the selected Python interpreter."""

    if not script.exists():
        print(f"[ERROR] Script not found: {script}")
        return False

    command = [
        PYTHON,
        str(script),
        *arguments,
    ]

    return run_step(title, script_dir, command)


def verify_module(
    title: str,
    script: Path,
    script_dir: Path,
    arguments: list[str],
) -> bool:
    """Run a module's verification command."""

    return run_module(
        f"{title} - Verification",
        script,
        script_dir,
        arguments,
    )


def require_file(path: Path, description: str) -> bool:
    if path.is_file():
        return True

    print(f"\n[ERROR] Missing {description}:")
    print(path)
    return False


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="TRACE-AI automated pipeline (Modules 1–6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        help="Input video file. Required for a full pipeline run.",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        help="Run folder name. Required when resuming an existing run.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where run folders are stored.",
    )

    parser.add_argument(
        "--min-face-size",
        type=int,
        default=20,
        help="Module 3: ignore faces whose shorter box side is below this many pixels (0 = off).",
    )

    parser.add_argument(
        "--min-crop-size",
        type=int,
        default=40,
        help="Module 4: skip face crops whose shorter side is below this many pixels.",
    )

    # Execution modes
    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--from-module5",
        action="store_true",
        help="Skip Modules 1–4 and run Modules 5 and 6.",
    )

    modes.add_argument(
        "--from-module6",
        action="store_true",
        help="Skip Modules 1–5 and run Module 6 only.",
    )

    # Module 1
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Frame extraction interval in seconds.",
    )

    # Module 2
    parser.add_argument(
        "--full-res",
        action="store_true",
        help="Disable maximum image resizing in preprocessing.",
    )

    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Enable preprocessing denoising.",
    )

    # Overwrite
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow modules to replace their existing outputs.",
    )

    # Module 5
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip Module 5 CSV export.",
    )

    parser.add_argument(
        "--no-crop-check",
        action="store_true",
        help="Skip Module 5 crop decoding and size checks.",
    )

    # Module 6
    parser.add_argument(
        "--camera-metadata",
        type=Path,
        help="Optional camera metadata JSON file.",
    )

    parser.add_argument(
        "--events",
        type=Path,
        help="Optional event annotation JSON file.",
    )

    parser.add_argument(
        "--candidate-matching",
        action="store_true",
        help="Enable uncertain cross-cluster candidate matching.",
    )

    parser.add_argument(
        "--candidate-min-similarity",
        type=float,
        default=0.5,
        help="Cosine similarity threshold for candidate matching.",
    )

    parser.add_argument(
        "--candidate-min-members",
        type=int,
        default=2,
        help="Minimum embedded members per cluster for candidate matching.",
    )

    parser.add_argument(
        "--burst-gap-ms",
        type=int,
        default=3000,
        help="Maximum time gap between observations in an event burst.",
    )

    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip Module 6 HTML timeline export.",
    )

    parser.add_argument(
        "--no-graphml",
        action="store_true",
        help="Skip Module 6 GraphML export.",
    )

    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open generated output files.",
    )

    return parser.parse_args()


# ============================================================
# RUN ID AND PATH VALIDATION
# ============================================================

def create_run_id(video: Path) -> str:
    """
    Generate a run ID using the video filename and timestamp.
    """

    safe_stem = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        video.stem,
    ).strip("_")

    if not safe_stem:
        safe_stem = "video"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return f"{safe_stem}_{timestamp}"


def validate_run_id(run_id: str) -> bool:
    """
    Prevent directory traversal and invalid run folder names.
    """

    return bool(
        re.fullmatch(r"[A-Za-z0-9_-]+", run_id)
    )


# ============================================================
# MODULE 1 — FRAME EXTRACTION
# ============================================================

def run_module1(args, video: Path, run_dir: Path, run_id: str) -> bool:

    command = [
        "--video", str(video),
        "--interval", str(args.interval),
        "--output-dir", str(args.output_dir),
        "--run-id", run_id,
    ]

    if args.overwrite:
        command.append("--overwrite")

    if not run_module(
        "MODULE 1 - FRAME EXTRACTION",
        M1_SCRIPT,
        M1,
        command,
    ):
        return False

    return verify_module(
        "MODULE 1",
        M1_SCRIPT,
        M1,
        ["--verify-run", str(run_dir)],
    )


# ============================================================
# MODULE 2 — IMAGE PREPROCESSING
# ============================================================

def run_module2(args, run_dir: Path) -> bool:

    command = [
        "--run-dir", str(run_dir),
        "--compare",
    ]

    if args.full_res:
        command.extend([
            "--max-width", "0",
            "--max-height", "0",
        ])

    if args.denoise:
        command.append("--denoise")

    if args.overwrite:
        command.extend([
            "--existing", "overwrite",
        ])

    if not run_module(
        "MODULE 2 - IMAGE PREPROCESSING",
        M2_SCRIPT,
        M2,
        command,
    ):
        return False

    return verify_module(
        "MODULE 2",
        M2_SCRIPT,
        M2,
        ["--verify-run", str(run_dir)],
    )


# ============================================================
# MODULE 3 — FACE DETECTION
# ============================================================

def run_module3(args, run_dir: Path) -> bool:

    command = [
        "--run-dir", str(run_dir),
        "--preview",
    ]

    command.extend(["--min-face-size", str(args.min_face_size)])

    if args.overwrite:
        command.extend([
            "--existing", "overwrite",
        ])

    if not run_module(
        "MODULE 3 - FACE DETECTION",
        M3_SCRIPT,
        M3,
        command,
    ):
        return False

    return verify_module(
        "MODULE 3",
        M3_SCRIPT,
        M3,
        ["--verify-run", str(run_dir)],
    )


# ============================================================
# MODULE 4 — FACE EMBEDDING AND CLUSTERING
# ============================================================

def run_module4(args, run_dir: Path) -> bool:

    command = [
        "--run-dir", str(run_dir),
    ]

    command.extend(["--min-crop-size", str(args.min_crop_size)])

    if args.overwrite:
        command.extend([
            "--existing", "overwrite",
        ])

    if not run_module(
        "MODULE 4 - FACE EMBEDDING AND CLUSTERING",
        M4_SCRIPT,
        M4,
        command,
    ):
        return False

    # Retain the original Module 4 verification syntax.
    return verify_module(
        "MODULE 4",
        M4_SCRIPT,
        M4,
        ["--verify-run", str(run_dir)],
    )


# ============================================================
# MODULE 5 — EVIDENCE INDEXING
# ============================================================

def run_module5(args, run_dir: Path) -> bool:

    command = [
        "--run-dir", str(run_dir),
    ]

    if args.overwrite:
        command.extend([
            "--existing", "overwrite",
        ])

    if args.no_csv:
        command.append("--no-csv")

    if args.no_crop_check:
        command.append("--no-crop-check")

    if not run_module(
        "MODULE 5 - OBSERVATION METADATA AND EVIDENCE INDEXING",
        M5_SCRIPT,
        M5,
        command,
    ):
        return False

    return verify_module(
        "MODULE 5",
        M5_SCRIPT,
        M5,
        ["--run-dir", str(run_dir), "--verify"],
    )


# ============================================================
# MODULE 6 — EVENT CORRELATION AND KNOWLEDGE GRAPH
# ============================================================

def run_module6(args, run_dir: Path) -> bool:

    evidence_index = run_dir / "metadata" / "evidence_index.json"

    if not require_file(
        evidence_index,
        "Module 5 evidence index",
    ):
        print(
            "Module 6 cannot run without a valid "
            "Module 5 evidence index."
        )
        return False

    command = [
        "--run-dir", str(run_dir),
        "--burst-gap-ms", str(args.burst_gap_ms),
    ]

    if args.overwrite:
        command.extend([
            "--existing", "overwrite",
        ])

    if args.camera_metadata:
        camera_file = args.camera_metadata.resolve()

        if not require_file(camera_file, "camera metadata file"):
            return False

        command.extend([
            "--camera-metadata", str(camera_file),
        ])

    if args.events:
        events_file = args.events.resolve()

        if not require_file(events_file, "event annotation file"):
            return False

        command.extend([
            "--events", str(events_file),
        ])

    if args.candidate_matching:
        command.append("--candidate-matching")

        command.extend([
            "--candidate-min-similarity",
            str(args.candidate_min_similarity),
        ])

        command.extend([
            "--candidate-min-members",
            str(args.candidate_min_members),
        ])

    if args.no_html:
        command.append("--no-html")

    if args.no_graphml:
        command.append("--no-graphml")

    if not run_module(
        "MODULE 6 - EVENT CORRELATION AND KNOWLEDGE GRAPH",
        M6_SCRIPT,
        M6,
        command,
    ):
        return False

    return verify_module(
        "MODULE 6",
        M6_SCRIPT,
        M6,
        ["--run-dir", str(run_dir), "--verify"],
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

def print_outputs(run_dir: Path):

    outputs = {
        "Frame manifest":
            run_dir / "metadata" / "frame_manifest.json",

        "Preprocessing manifest":
            run_dir / "metadata" / "preprocessing_manifest.json",

        "Detection manifest":
            run_dir / "metadata" / "detection_manifest.json",

        "Clustering manifest":
            run_dir / "metadata" / "clustering_manifest.json",

        "Evidence index":
            run_dir / "metadata" / "evidence_index.json",

        "Evidence summary":
            run_dir / "metadata" / "evidence_summary.json",

        "Evidence CSV":
            run_dir / "metadata" / "evidence_index.csv",

        "Knowledge graph":
            run_dir / "metadata" / "knowledge_graph.json",

        "Event correlation":
            run_dir / "metadata" / "event_correlation.json",

        "GraphML":
            run_dir / "graph" / "knowledge_graph.graphml",

        "HTML timeline":
            run_dir / "graph" / "knowledge_graph.html",

        "Contact sheet":
            run_dir / "clusters" / "contact_sheet.jpg",
    }

    print("\n" + "=" * 68)
    print("  TRACE-AI PIPELINE OUTPUTS")
    print("=" * 68)

    for label, path in outputs.items():

        if path.exists():
            print(f"[OK]      {label}: {path}")
        else:
            print(f"[MISSING] {label}")

    print("\nRun directory:")
    print(run_dir)


def open_outputs(run_dir: Path):

    files_to_open = [
        run_dir / "clusters" / "contact_sheet.jpg",
        run_dir / "graph" / "knowledge_graph.html",
    ]

    for path in files_to_open:

        if not path.exists():
            continue

        try:
            os.startfile(str(path))

        except OSError as exc:
            print(f"[WARNING] Could not open {path}: {exc}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    args = parse_arguments()

    # Validate common options.
    if args.interval <= 0:
        print("[ERROR] Frame extraction interval must be greater than zero.")
        return 2

    if args.burst_gap_ms < 0:
        print("[ERROR] Burst gap cannot be negative.")
        return 2

    if args.candidate_min_members < 1:
        print("[ERROR] Candidate minimum members must be at least 1.")
        return 2

    if not 0.0 <= args.candidate_min_similarity <= 1.0:
        print("[ERROR] Candidate similarity must be between 0 and 1.")
        return 2

    if args.min_face_size < 0:
        print("[ERROR] Minimum face size cannot be negative.")
        return 2

    if args.min_crop_size < 0:
        print("[ERROR] Minimum crop size cannot be negative.")
        return 2

    # Existing-run modes require a run ID.
    if args.from_module5 or args.from_module6:

        if not args.run_id:
            print(
                "[ERROR] --run-id is required when resuming "
                "an existing run."
            )
            return 2

    # Full pipeline requires a video.
    else:

        if not args.video:
            print("[ERROR] Provide an input video for a full pipeline run.")
            print("Example: python run_pipeline.py sample/video.mp4")
            return 2

        video = args.video.resolve()

        if not video.is_file():
            print(f"[ERROR] Video file not found: {video}")
            return 2

        if not args.run_id:
            args.run_id = create_run_id(video)

    if not validate_run_id(args.run_id):
        print(
            "[ERROR] Invalid run ID. Use only letters, numbers, "
            "underscores and hyphens."
        )
        return 2

    output_dir = args.output_dir.resolve()
    run_dir = output_dir / args.run_id

    # Existing-run modes must point to an existing run directory.
    if args.from_module5 or args.from_module6:

        if not run_dir.is_dir():
            print(f"[ERROR] Run directory not found: {run_dir}")
            return 2

    else:

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if run_dir.exists() and not args.overwrite:
            print(f"[ERROR] Run directory already exists: {run_dir}")
            print("Choose another --run-id or use --overwrite.")
            return 2

    print("\n" + "=" * 68)
    print("  TRACE-AI AUTOMATED PIPELINE")
    print("=" * 68)

    print("Python:", PYTHON)
    print("Run ID:", args.run_id)
    print("Run directory:", run_dir)

    if args.from_module5:
        print("Execution mode: Resume from Module 5")

    elif args.from_module6:
        print("Execution mode: Resume from Module 6")

    else:
        print("Execution mode: Full pipeline (Modules 1–6)")
        print("Input video:", video)

    # --------------------------------------------------------
    # MODE 1: FULL PIPELINE
    # --------------------------------------------------------

    if not args.from_module5 and not args.from_module6:

        stages = [
            lambda: run_module1(args, video, run_dir, args.run_id),
            lambda: run_module2(args, run_dir),
            lambda: run_module3(args, run_dir),
            lambda: run_module4(args, run_dir),
            lambda: run_module5(args, run_dir),
            lambda: run_module6(args, run_dir),
        ]

        for stage in stages:
            if not stage():
                print("\n[STOPPED] Pipeline terminated due to a failed stage.")
                print(f"Inspect the run directory: {run_dir}")
                return 1

    # --------------------------------------------------------
    # MODE 2: RESUME FROM MODULE 5
    # --------------------------------------------------------

    elif args.from_module5:

        if not require_file(
            run_dir / "metadata" / "clustering_manifest.json",
            "Module 4 clustering manifest",
        ):
            return 1

        if not run_module5(args, run_dir):
            print("\n[STOPPED] Module 5 failed.")
            return 1

        if not run_module6(args, run_dir):
            print("\n[STOPPED] Module 6 failed.")
            return 1

    # --------------------------------------------------------
    # MODE 3: RESUME FROM MODULE 6
    # --------------------------------------------------------

    elif args.from_module6:

        if not run_module6(args, run_dir):
            print("\n[STOPPED] Module 6 failed.")
            return 1

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("  PIPELINE COMPLETED")
    print("=" * 68)

    print_outputs(run_dir)

    if not args.no_open:
        open_outputs(run_dir)

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except KeyboardInterrupt:
        print("\n[STOPPED] Pipeline interrupted.")
        sys.exit(130)
