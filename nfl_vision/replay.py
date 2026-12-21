"""Play back recorded detections (from dump_detections.py) as if YOLO were running."""
from __future__ import annotations

import gzip
import json

import numpy as np

from .types import Detection


class DumpDetector:
    def __init__(self, path: str):
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        self.frames = data["frames"]
        self.size = data["size"]
        self.i = 0

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        rows = self.frames[self.i] if self.i < len(self.frames) else []
        self.i += 1
        return [Detection(track_id=int(r[0]), cls=r[1], bbox=np.array(r[2:6], dtype=float), conf=float(r[6]))
                for r in rows]
