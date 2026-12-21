"""Keep only the people who are actually in the play.

Broadcast film also shows referees, coaches, players on the bench and camera
crews. They shouldn't get circles or arrows, and they shouldn't count in the
read (box count, coverage shell, open receivers...). Three checks:

1. Off the field: each frame we find the green playing surface column by
   column. Someone whose feet are clearly above its top edge or below its
   bottom edge is on the sideline (or in the crowd).
2. Referees: black-and-white striped shirt = colourless torso with both very
   dark and very bright pixels.
3. At most 11 per team: if more are left, the ones farthest from the
   formation are dropped.

1 and 2 are decided per track by majority vote over time, so one bad frame
doesn't flip anybody.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from .types import Detection

SMALL_W = 192


def field_edges(frame: np.ndarray, return_mask: bool = False):
    """Per column of a small copy of the frame: top and bottom row of the green
    playing surface (as fractions of the height) and whether the column has
    enough green to judge at all."""
    h, w = frame.shape[:2]
    sh = max(8, int(round(h * SMALL_W / w)))
    small = cv2.resize(frame, (SMALL_W, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 35, 30), (92, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    g = green > 0
    frac = g.mean(axis=0)
    rows = np.arange(sh)[:, None]
    big = sh + 1
    top = np.where(g, rows, big).min(axis=0).astype(float)
    bot = np.where(g, rows, -1).max(axis=0).astype(float)
    ok = frac >= 0.25
    # smooth across columns so a player's own body doesn't dent the edge
    k = 9
    pad_t = np.pad(np.where(ok, top, np.nan), k // 2, mode="edge")
    pad_b = np.pad(np.where(ok, bot, np.nan), k // 2, mode="edge")
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        top_s = np.array([np.nanmedian(pad_t[i:i + k]) for i in range(SMALL_W)])
        bot_s = np.array([np.nanmedian(pad_b[i:i + k]) for i in range(SMALL_W)])
    ok = ok & np.isfinite(top_s) & np.isfinite(bot_s)
    if return_mask:
        return top_s / sh, (bot_s + 1) / sh, ok, g
    return top_s / sh, (bot_s + 1) / sh, ok


def far_sideline(frame: np.ndarray):
    """The painted white sideline on the far side, as a function x -> y (pixels),
    or None. In broadcast wide shots it is a long, nearly flat white line near the
    top; coaches, players on the bench and crews stand beyond it, often on turf."""
    h, w = frame.shape[:2]
    sw, sh = 640, max(8, int(round(h * 640 / w)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 170), (180, 60, 255))
    lines = cv2.HoughLinesP(white, 1, np.pi / 360, 80, minLineLength=int(sw * 0.4), maxLineGap=25)
    if lines is None:
        return None
    best = None
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ang = min(ang, 180 - ang)
        ymid = (y1 + y2) / 2
        if ang > 12 or ymid > sh * 0.30:
            continue
        if best is None or ymid > best[0]:          # the lowest one = the edge of the field
            best = (ymid, x1, y1, x2, y2)
    if best is None:
        return None
    _, x1, y1, x2, y2 = best
    k = (y2 - y1) / (x2 - x1) if x2 != x1 else 0.0
    sx = w / sw
    return lambda x: (y1 + k * (x / sx - x1)) * sx


def ref_features(frame: np.ndarray, bbox: np.ndarray) -> tuple[float, float, float] | None:
    """(black share of the shirt, white share of the shirt, black share of the pants).
    Officials: striped shirt (both black and white) and black pants. Players' pants
    are white, coloured or navy, which is what tells them apart best."""
    x1, y1, x2, y2 = bbox.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bh < 30 or bw < 8:
        return None
    up = frame[max(0, y1 + int(bh * 0.18)):y1 + int(bh * 0.48), max(0, x1 + bw // 5):x2 - bw // 5]
    lo = frame[max(0, y1 + int(bh * 0.58)):y1 + int(bh * 0.88), max(0, x1 + bw // 4):x2 - bw // 4]
    out = []
    for c in (up, lo):
        if c.size == 0:
            return None
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
        turf = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 92) & (hsv[:, 1] >= 35)
        hsv = hsv[~turf]
        if len(hsv) < 5:
            return None
        out.append(((hsv[:, 2] < 90) & (hsv[:, 1] < 60)).mean())
        out.append(((hsv[:, 2] > 160) & (hsv[:, 1] < 60)).mean())
    return float(out[0]), float(out[1]), float(out[2])


class OnFieldFilter:
    def __init__(self, edge_tol: float = 0.015, max_per_team: int = 11):
        self.edge_tol = edge_tol
        self.max_per_team = max_per_team
        self.off_votes: dict[int, Counter] = defaultdict(Counter)
        self.ref_feats: dict[int, list] = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        self.forced_refs: set[int] = set()
        self.beyond_line: Counter = Counter()
        self.graphic: set[int] = set()
        self.dropped: Counter = Counter()
        self.close_up = False

    def reset(self):
        self.off_votes.clear()
        self.ref_feats.clear()
        self.forced_refs.clear()
        self.beyond_line.clear()
        self.graphic.clear()

    def _majority(self, votes: Counter, min_n: int = 2) -> bool:
        n = votes[True] + votes[False]
        return n >= min_n and votes[True] > votes[False]

    def mark(self, frame: np.ndarray, dets: list[Detection]) -> None:
        """Vote off-field / referee for every person box in this frame."""
        H, W = frame.shape[:2]
        top, bot, ok, g = field_edges(frame, return_mask=True)
        line = far_sideline(frame)
        sh = g.shape[0]
        people = [d for d in dets if d.cls != "ball"]
        if not people:
            self.close_up = False
            return
        close_up = float(np.median([d.bbox[3] - d.bbox[1] for d in people])) > 0.26 * H
        self.close_up = close_up
        for d in people:
            if d.cls == "referee":
                self.forced_refs.add(d.track_id)
            else:
                f = ref_features(frame, d.bbox)
                if f is not None:
                    acc = self.ref_feats[d.track_id]
                    acc[0] += f[0]; acc[1] += f[1]; acc[2] += f[2]; acc[3] += 1
            if close_up:
                continue                      # can't judge the field from a close-up
            fx, fy = d.foot_px
            col = int(np.clip(fx / W * SMALL_W, 0, SMALL_W - 1))
            y = fy / H
            # TV graphics (score bug, head shots) and people past the near sideline:
            # at the very top/bottom of the picture with no turf around the feet
            row = int(np.clip(y * sh, 0, sh - 1))
            around = g[max(0, row - 2):row + 3, max(0, col - 4):col + 5]
            no_turf = around.size > 0 and around.mean() < 0.15
            outside = bool(no_turf and (y > 0.88 or y < 0.10))
            # TV graphics (head shots in a stat box): a box at the very top or bottom of
            # the picture with almost no turf inside it
            x1, y1, x2, y2 = d.bbox
            if y1 > 0.72 * H and (y2 - y1) < 1.3 * (x2 - x1):
                self.off_votes[d.track_id][True] += 2   # head-and-shoulders shot in the score bar
                self.graphic.add(d.track_id)
                continue
            if y2 > 0.9 * H or y1 < 0.08 * H:
                bx = g[int(y1 / H * sh):int(np.ceil(y2 / H * sh)), int(x1 / W * SMALL_W):int(np.ceil(x2 / W * SMALL_W))]
                if bx.size and bx.mean() < 0.08:
                    self.off_votes[d.track_id][True] += 2
                    continue
            if ok[col]:
                # far sideline: feet above the top edge of the turf. (The bottom edge is
                # often the score bar, so the near side relies on the no-turf check.)
                outside = outside or y < top[col] - self.edge_tol
            if line is not None and fy < line(fx) - self.edge_tol * H:
                self.beyond_line[d.track_id] += 1          # beyond the painted sideline: decisive
                self.off_votes[d.track_id][True] += 1
                continue
            self.off_votes[d.track_id][outside] += 1

    def is_ref(self, track_id: int) -> bool:
        if track_id in self.forced_refs:
            return True
        acc = self.ref_feats.get(track_id)
        if not acc or acc[3] < 3:
            return False
        shirt_black, shirt_white, pants_black = acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3]
        return pants_black >= 0.25 and shirt_black >= 0.12 and shirt_white >= 0.12

    def keep(self, dets: list[Detection]) -> list[Detection]:
        """Drops refs and off-field people (call before team assignment). In a
        close-up nobody is marked: the play can't be read from it."""
        if self.close_up:
            return []
        out = []
        for d in dets:
            if d.cls == "ball":
                out.append(d)
                continue
            if d.cls == "referee" or self.is_ref(d.track_id):
                self.dropped["ref"] += 1
                continue
            if d.track_id in self.graphic or self.beyond_line[d.track_id] >= 2 or \
                    self._majority(self.off_votes.get(d.track_id, Counter()), min_n=2):
                self.dropped["sideline"] += 1
                continue
            out.append(d)
        return out

    def cap(self, dets: list[Detection]) -> list[Detection]:
        """After team assignment: drop late-found refs, keep at most 11 per team."""
        out = [d for d in dets if d.cls != "referee"]
        self.dropped["ref"] += len(dets) - len(out)
        people = [d for d in out if d.cls == "player"]
        if len(people) > 2 * self.max_per_team or any(
                sum(d.team == t for d in people) > self.max_per_team for t in ("A", "B")):
            feet = np.array([d.foot_px for d in people])
            centre = np.median(feet, axis=0)
            dist = {id(d): float(np.hypot(*(np.asarray(d.foot_px) - centre))) for d in people}
            kept_ids = set()
            for t in ("A", "B", None):
                group = sorted((d for d in people if d.team == t), key=lambda d: dist[id(d)])
                cap = self.max_per_team if t is not None else max(0, 2 * self.max_per_team - len(kept_ids))
                kept_ids.update(id(d) for d in group[:cap])
            self.dropped["extra"] += len(people) - len(kept_ids)
            out = [d for d in out if d.cls != "player" or id(d) in kept_ids]
        return out
