"""TEST-ONLY stand-in detector (OpenCV's bundled Haar cascade).

Used only to exercise the pipeline on a real face photo where the YuNet model is not available
(e.g. offline CI). It is NOT the module's detector: Haar cascades are much weaker than YuNet and
provide no confidence, so the confidence below is a fixed 1.0 and must not be interpreted.
"""
from __future__ import annotations

import cv2

from face_detection import FaceDetector, RawDetection


class HaarStandInDetector(FaceDetector):
    name = "HaarCascade-STANDIN(test-only)"

    def __init__(self, *_ignored):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._clf = cv2.CascadeClassifier(path)
        if self._clf.empty():
            raise RuntimeError("bundled Haar cascade could not be loaded")

    @property
    def version(self) -> str:
        return f"haarcascade_frontalface_default; OpenCV {cv2.__version__}"

    def describe(self):
        return {"model_file": "haarcascade_frontalface_default.xml",
                "note": "test stand-in; confidence fixed at 1.0 (Haar provides none)",
                "scaleFactor": 1.1, "minNeighbors": 5, "minSize": [30, 30]}

    def detect(self, image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [RawDetection((float(x), float(y), float(x + w), float(y + h)), 1.0, None) for x, y, w, h in rects]
