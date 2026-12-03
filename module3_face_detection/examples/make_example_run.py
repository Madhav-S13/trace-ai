"""Build the example run in examples/sample_run/ (needs scikit-image for its bundled public-domain photos).

Chain: synthetic video from real photos -> Module 1 CLI -> Module 2 CLI -> Module 3 with the TEST-ONLY
Haar stand-in detector (the YuNet model cannot be downloaded in an offline sandbox). The result shows the
pipeline mechanics (crops, boxes, manifest) on real faces; it says nothing about YuNet's accuracy.

    python examples/make_example_run.py <output_dir>
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage import data

HERE = Path(__file__).resolve().parent
M3 = HERE.parent
sys.path[:0] = [str(M3), str(M3 / "tests")]
from face_detection import FaceDetectionConfig, detect_faces, make_preview, verify_run   # noqa: E402
from standin_haar_detector import HaarStandInDetector                                    # noqa: E402


def build_video(path: Path) -> None:
    w, h = 1024, 512
    face = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)          # 512x512, public-domain NASA portrait
    cat = cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR)             # no human face
    a = np.zeros((h, w, 3), np.uint8); a[:, :512] = face
    b = cv2.resize(cat, (w, h))
    c = np.zeros((h, w, 3), np.uint8); c[:, :512] = face; c[:, 512:] = face[:, ::-1]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (w, h))
    for img in (a, a, b, b, c, c):                                     # 6 frames at 2 fps -> samples at 0 s, 1 s, 2 s
        vw.write(img)
    vw.release()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    video = out / "sample_scene.avi"
    build_video(video)
    m1 = M3.parent / "module1_frame_extraction" / "frame_extraction.py"
    m2 = M3.parent / "module2_preprocessing" / "preprocessing.py"
    # relative paths + cwd=out, so the manifests contain no machine-specific absolute paths
    subprocess.run([sys.executable, str(m1), "--video", video.name, "--interval", "1", "--output-dir", ".",
                    "--run-id", "sample_run"], check=True, capture_output=True, cwd=out)
    subprocess.run([sys.executable, str(m2), "--run-dir", "sample_run"], check=True, capture_output=True, cwd=out)
    run = out / "sample_run"
    res = detect_faces(run, config=FaceDetectionConfig(image_format="jpg"), detector=HaarStandInDetector())
    print(res.status, res.total_faces_detected, "faces;", "verify:", verify_run(run) or "OK")
    print(make_preview(run))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("example_out"))
