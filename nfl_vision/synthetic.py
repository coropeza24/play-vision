"""Synthetic play generator for demos and tests (no YOLO / GPU needed).

Renders a simple top-ish view of a pass play (offense in navy, defense in
red) and provides a fake detector that returns ground-truth boxes with
track ids, so the full pipeline - team colour split, analytics, overlays -
runs exactly as it would on real footage.

The scripted play: 2-high shell, the right-side safety bites on the outside
receiver, the slot runs a seam into the vacated middle and gets the ball;
the right WR's slant is undercut by a linebacker (INT window).
"""
from __future__ import annotations

import cv2
import numpy as np

from .types import Detection

W, H, FPS = 1280, 720, 30
YD_PX = 32.0              # px per yard along x   (40 yd visible)
VSTRETCH = 1.8            # field mapper vertical stretch used for this demo
SNAP_T, THROW_T, END_T = 1.0, 3.4, 5.0
NAVY, RED = (110, 40, 15), (35, 35, 205)


def _yd_to_px(p):
    return np.array([p[0] * YD_PX, p[1] * YD_PX / VSTRETCH])


def _route(start, waypoints, speed):
    """Piecewise-linear path: returns f(t_since_snap) -> position."""
    pts = [np.array(start, float)] + [np.array(w, float) for w in waypoints]
    seg_t = [np.linalg.norm(pts[i + 1] - pts[i]) / speed for i in range(len(pts) - 1)]

    def f(t):
        if t <= 0:
            return pts[0].copy()
        for i, st in enumerate(seg_t):
            if t <= st:
                return pts[i] + (pts[i + 1] - pts[i]) * (t / st)
            t -= st
        return pts[-1].copy()
    return f


def build_play():
    off, dfn = {}, {}
    # offense (attacks toward +x), LOS at x = 20
    for k, y in enumerate([18, 20, 22, 24, 26]):           # OL
        off[1 + k] = _route((19, y), [(18.2, y)], 1.5)
    off[6] = _route((15, 22), [(11, 22)], 4.0)              # QB drop
    off[7] = _route((13, 23.5), [(17, 27), (18, 33)], 5.0)  # RB checks then flat
    off[8] = _route((19, 4), [(45, 4)], 7.5)                # WR left: go
    off[9] = _route((19, 36), [(23, 36), (30, 26)], 7.0)    # WR right: slant
    off[10] = _route((18.5, 30), [(23, 30), (34, 24), (40, 22)], 7.4)  # slot: seam bending in
    off[11] = _route((19, 28), [(21, 30), (24, 34)], 5.0)   # TE: flat-ish
    # defense
    for k, y in enumerate([19, 21.5, 23.5, 26]):            # DL rush
        dfn[21 + k] = _route((21, y), [(19.6, y)], 2.0)
    dfn[25] = _route((25, 16), [(29, 12)], 4.0)             # LB left drops
    dfn[26] = _route((25, 22), [(26, 22)], 2.0)             # MLB sits
    dfn[27] = _route((25, 28), [(27.5, 31), (28.5, 30.5)], 5.0)  # LB undercuts slant
    dfn[28] = _route((26, 4), [(44, 5)], 7.3)               # CB left trails the go
    dfn[29] = _route((26, 37), [(31, 38)], 4.0)             # CB right sinks
    dfn[30] = _route((33, 12), [(39, 8)], 5.0)              # FS left bails wide
    dfn[31] = _route((33, 31), [(34, 38), (36, 40)], 5.5)   # SS right bites outside
    return off, dfn


def _ball_pos(t_since, off):
    if t_since < THROW_T - SNAP_T:
        return off[6](t_since) + [0.6, -0.4]
    tt = t_since - (THROW_T - SNAP_T)
    start = off[6](THROW_T - SNAP_T)
    target = off[10](THROW_T - SNAP_T + 1.1)
    if tt >= 1.1:
        return off[10](t_since) + [0.3, -0.3]
    return start + (target - start) * (tt / 1.1)


def _draw_field():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (45, 125, 50)
    for x in range(0, W, int(YD_PX * 5)):
        cv2.line(img, (x, 0), (x, H), (230, 230, 230), 2)
    for x in range(0, W, int(YD_PX)):
        for yy in (int(H * 0.38), int(H * 0.62)):
            cv2.line(img, (x, yy - 5), (x, yy + 5), (230, 230, 230), 1)
    return img


def _draw_player(img, foot_px, jersey):
    x, y = foot_px.astype(int)
    hgt, wid = 64, 26
    x1, y1 = x - wid // 2, y - hgt
    cv2.rectangle(img, (x1 + 4, y - 26), (x1 + wid - 4, y), (40, 40, 40), -1)            # legs
    cv2.rectangle(img, (x1, y1 + 12), (x1 + wid, y - 24), jersey, -1)                   # jersey
    cv2.circle(img, (x, y1 + 7), 8, tuple(int(c * 0.7) for c in jersey), -1)             # helmet
    return np.array([x1, y1, x1 + wid, y], float)


class SyntheticPlay:
    """Iterate frames; call .detector(frame) in lockstep to get detections."""

    def __init__(self, noise_px: float = 0.8, seed: int = 0):
        self.off, self.dfn = build_play()
        self.base = _draw_field()
        self.rng = np.random.default_rng(seed)
        self.noise = noise_px
        self.n_frames = int(END_T * FPS)
        self._i = 0
        self._dets: list[Detection] = []

    def render(self, i: int) -> np.ndarray:
        t = i / FPS
        ts = max(0.0, t - SNAP_T)
        img = self.base.copy()
        dets = []
        everyone = [(k, f, NAVY) for k, f in self.off.items()] + [(k, f, RED) for k, f in self.dfn.items()]
        everyone.sort(key=lambda e: e[1](ts)[1])   # draw back-to-front
        for k, f, col in everyone:
            px = _yd_to_px(f(ts)) + self.rng.normal(0, self.noise, 2)
            bb = _draw_player(img, px, col)
            dets.append(Detection(track_id=k, cls="player", bbox=bb, conf=0.9))
        bp = _yd_to_px(_ball_pos(ts, self.off))
        by = bp[1] - 30
        cv2.ellipse(img, (int(bp[0]), int(by)), (7, 4), 0, 0, 360, (30, 75, 120), -1)
        dets.append(Detection(track_id=0, cls="ball", bbox=np.array([bp[0] - 7, by - 4, bp[0] + 7, by + 4]), conf=0.8))
        self._dets = dets
        return img

    def detector(self, frame: np.ndarray) -> list[Detection]:
        return [Detection(d.track_id, d.cls, d.bbox.copy(), d.conf) for d in self._dets]

    def write_video(self, path: str):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for i in range(self.n_frames):
            vw.write(self.render(i))
        vw.release()


class ReplayDetector:
    """Detector for a pre-rendered synthetic video: re-renders in lockstep."""

    def __init__(self):
        self.play = SyntheticPlay()
        self.i = 0

    def __call__(self, frame):
        self.play.render(self.i)
        self.i += 1
        return self.play.detector(frame)
