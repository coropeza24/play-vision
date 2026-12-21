"""Split detected players into two teams by jersey colour.

Approach: crop the torso of every player box, mask out green turf pixels,
take the median colour in Lab space, cluster all samples into 2 groups with
KMeans, then give each track a stable team via majority vote over time.
Referees (black/white stripes: low saturation, high contrast) can be
filtered out when the model has no dedicated referee class.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque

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


def jersey_features(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
    """A jersey signature that copes with numbers and stripes: how much of the
    upper body is white, how much is colourful, and the average colour of the
    colourful part (Lab a/b)."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 8:
        return None
    cx1, cx2 = max(0, x1 + int(bw * 0.15)), min(w_img, x2 - int(bw * 0.15))
    cy1, cy2 = max(0, y1 + int(bh * 0.12)), min(h_img, y1 + int(bh * 0.55))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    turf = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 92) & (hsv[:, 1] >= 35)
    hsv, lab = hsv[~turf], lab[~turf]
    if len(hsv) < 8:
        return None
    white = (hsv[:, 1] < 50) & (hsv[:, 2] > 150)
    colour = hsv[:, 1] >= 70
    if colour.sum() >= 3:
        a, b = lab[colour, 1].mean(), lab[colour, 2].mean()
    else:
        a, b = 128.0, 128.0
    return np.array([white.mean() * 120, colour.mean() * 60, a, b])


class TeamClassifier:
    """Learns the two jersey colours from wide shots only (close-ups and crowd
    shots would teach it the wrong colours), keeps re-learning as the film goes,
    and gives each track the team it has looked like recently."""

    def __init__(self, warmup_samples: int = 120, filter_refs: bool = False,
                 refit_every: int = 150, buffer: int = 900):
        self.warmup_samples = warmup_samples
        self.filter_refs = filter_refs
        self.refit_every = refit_every
        self.samples: deque = deque(maxlen=buffer)
        self._new = 0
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
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        if self.kmeans is not None:
            old = self.kmeans.cluster_centers_
            new = km.cluster_centers_
            same = np.linalg.norm(old[0] - new[0]) + np.linalg.norm(old[1] - new[1])
            swap = np.linalg.norm(old[0] - new[1]) + np.linalg.norm(old[1] - new[0])
            if swap < same:  # keep "A" meaning the same team after re-learning
                km.cluster_centers_ = new[::-1].copy()
        self.kmeans = km
        self._new = 0
        for i, name in enumerate(("A", "B")):
            c = self.kmeans.cluster_centers_[i]
            white = c[0] / 120 > 0.35
            L = 230 if white else 120
            lab = np.array([[[L, np.clip(c[2], 0, 255), np.clip(c[3], 0, 255)]]], dtype=np.uint8)
            bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0]
            self.team_colors_bgr[name] = tuple(int(v) for v in bgr)

    def assign(self, frame: np.ndarray, dets: list[Detection]) -> list[Detection]:
        """Sets .team on each player detection (and relabels refs). Returns dets."""
        H = frame.shape[0]
        people = [d for d in dets if d.cls == "player"]
        heights = [d.bbox[3] - d.bbox[1] for d in people]
        wide = len(people) >= 6 and float(np.median(heights)) < 0.2 * H
        for d in people:
            lab = jersey_features(frame, d.bbox)
            if lab is None:
                continue
            if self.filter_refs:
                tc = torso_color(frame, d.bbox)
                if tc is not None and self._is_ref(tc[1], tc[2]):
                    self.votes[d.track_id]["REF"] += 1
                    continue
            if wide:
                self.samples.append(lab)
                self._new += 1
                if (not self.ready and len(self.samples) >= self.warmup_samples) or \
                        (self.ready and self._new >= self.refit_every):
                    self._fit()
            if not self.ready:
                continue
            team = "AB"[int(self.kmeans.predict(lab.reshape(1, -1))[0])]
            v = self.votes[d.track_id]
            for k in list(v):
                v[k] *= 0.9          # recent looks count most
            v[team] += 1

        for d in people:
            v = self.votes.get(d.track_id)
            if not v:
                continue
            label, _ = v.most_common(1)[0]
            if label == "REF":
                d.cls = "referee"
            else:
                d.team = label
        return dets
