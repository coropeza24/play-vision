"""YOLO detection + multi-object tracking.

Works with two kinds of weights:
  * Stock COCO weights (e.g. yolo11n.pt): uses class "person" for players and
    "sports ball" for the football. Good enough to try the app, but the
    football is small and often missed.
  * A fine-tuned football model (see train.py) with classes such as
    "player", "referee", "football"/"ball". Much better, recommended.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .types import Detection

PLAYER_NAMES = {"player", "person", "offense", "defense", "qb", "quarterback"}
REF_NAMES = {"referee", "ref", "official"}
BALL_NAMES = {"football", "ball", "sports ball"}


def _map_class(name: str) -> str | None:
    n = name.lower().strip()
    if n in REF_NAMES:
        return "referee"
    if n in BALL_NAMES:
        return "ball"
    if n in PLAYER_NAMES:
        return "player"
    return None


def _best_device() -> str | None:
    """Apple Silicon GPU (mps) or CUDA when available, else CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


class YoloTracker:
    """Thin wrapper around ultralytics' YOLO .track() with ByteTrack."""

    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.25,
                 imgsz: int = 640, tracker: str = "bytetrack.yaml", device: str | None = None):
        from ultralytics import YOLO  # imported lazily so the rest works without it

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.tracker = tracker
        self.device = device or _best_device()
        names = self.model.names  # {id: name}
        self.class_map = {i: _map_class(n) for i, n in names.items()}
        self.keep_ids = [i for i, c in self.class_map.items() if c is not None]
        if not self.keep_ids:
            raise ValueError(f"Model classes {names} contain no player/ball classes.")
        self._next_ball_id = -1

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.track(
            frame, persist=True, conf=self.conf, imgsz=self.imgsz, tracker=self.tracker,
            classes=self.keep_ids, verbose=False, device=self.device,
        )[0]
        out: list[Detection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        boxes = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else None
        best_ball = None
        for k in range(len(boxes)):
            c = self.class_map.get(int(clss[k]))
            if c is None:
                continue
            if c == "ball":
                # keep only the most confident ball; give it a fixed id
                if best_ball is None or confs[k] > best_ball.conf:
                    best_ball = Detection(track_id=0, cls="ball", bbox=boxes[k], conf=float(confs[k]))
                continue
            if ids is None:
                continue  # tracker hasn't confirmed this one yet
            out.append(Detection(track_id=int(ids[k]), cls=c, bbox=boxes[k], conf=float(confs[k])))
        if best_ball is not None:
            out.append(best_ball)
        return out


def filter_sideline(dets: Iterable[Detection], frame_h: int, min_h_frac: float = 0.02,
                    max_h_frac: float = 0.6) -> list[Detection]:
    """Drop boxes that are clearly not on-field players (fans in crowd shots,
    close-up camera people, tiny noise)."""
    keep = []
    for d in dets:
        if d.cls == "ball":
            keep.append(d)
            continue
        h = d.bbox[3] - d.bbox[1]
        if min_h_frac * frame_h <= h <= max_h_frac * frame_h:
            keep.append(d)
    return keep
