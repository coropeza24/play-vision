"""Split detected players into two teams by jersey colour.

Approach: crop the torso of every player box, mask out green turf pixels,
take the median colour in Lab space, cluster all samples into 2 groups with
KMeans, then give each track a stable team via majority vote over time.
Referees (black/white stripes: low saturation, high contrast) can be
filtered out when the model has no dedicated referee class.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .types import Detection


def torso_color(frame: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Returns (median Lab colour, mean saturation, brightness std) of the torso."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 8:
        return None
    # torso: middle 50% width, 15%-50% height of the box
    tx1 = max(0, x1 + bw // 4)
    tx2 = min(w_img, x2 - bw // 4)
    ty1 = max(0, y1 + int(bh * 0.15))
    ty2 = min(h_img, y1 + int(bh * 0.50))
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # mask turf green
    green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    mask = green == 0
    if mask.sum() < 6:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[mask].astype(float)
    sat = float(hsv[..., 1][mask].mean())
    v_std = float(hsv[..., 2][mask].std())
    return np.median(lab, axis=0), sat, v_std


class TeamClassifier:
    def __init__(self, warmup_samples: int = 120, filter_refs: bool = True):
        self.warmup_samples = warmup_samples
        self.filter_refs = filter_refs
        self.samples: list[np.ndarray] = []
        self.kmeans: KMeans | None = None
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.team_colors_bgr: dict[str, tuple[int, int, int]] = {}

    @property
    def ready(self) -> bool:
        return self.kmeans is not None

    def _is_ref(self, sat: float, v_std: float) -> bool:
        return self.filter_refs and sat < 35 and v_std > 55

    def _fit(self):
        X = np.array(self.samples)
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        for i, name in enumerate(("A", "B")):
            lab = np.clip(self.kmeans.cluster_centers_[i], 0, 255).astype(np.uint8).reshape(1, 1, 3)
            bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0]
            self.team_colors_bgr[name] = tuple(int(v) for v in bgr)

    def assign(self, frame: np.ndarray, dets: list[Detection]) -> list[Detection]:
        """Sets .team on each player detection (and relabels refs). Returns dets."""
        for d in dets:
            if d.cls != "player":
                continue
            tc = torso_color(frame, d.bbox)
            if tc is None:
                continue
            lab, sat, v_std = tc
            if self._is_ref(sat, v_std):
                self.votes[d.track_id]["REF"] += 1
                continue
            if not self.ready:
                self.samples.append(lab)
                if len(self.samples) >= self.warmup_samples:
                    self._fit()
                continue
            team = "AB"[int(self.kmeans.predict(lab.reshape(1, -1))[0])]
            self.votes[d.track_id][team] += 1

        for d in dets:
            if d.cls != "player":
                continue
            v = self.votes.get(d.track_id)
            if not v:
                continue
            label, _ = v.most_common(1)[0]
            if label == "REF":
                d.cls = "referee"
            else:
                d.team = label
        return dets
