"""TEST-ONLY stand-in embedder (tiny grayscale-pixel vector).

Used only to exercise the pipeline plumbing on real face crops where the SFace model is not available.
It is NOT a face-recognition model: it knows nothing about identity, so the clusters it produces say
nothing about people. Never use it to evaluate clustering quality.
"""
from __future__ import annotations

import cv2
import numpy as np

from face_embedding_clustering import EmbeddingOutput, FaceEmbedder


class PixelStandInEmbedder(FaceEmbedder):
    name = "PixelStandIn(test-only)"

    @property
    def version(self) -> str:
        return "pixel-16x16-gray"

    @property
    def dimension(self) -> int:
        return 256

    def describe(self):
        return {"note": "test-only stand-in; not a face-recognition model"}

    def embed(self, crop_bgr, landmarks_xy=None):
        g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        v = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        return EmbeddingOutput(v - v.mean() + 1e-3, "pixel_stand_in")
