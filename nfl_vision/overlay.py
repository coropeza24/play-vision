"""Draws the analysis on top of the footage.

Output frame = original video with highlights  +  a side panel holding a
top-down mini-map and the live insight feed.
"""
from __future__ import annotations

import textwrap

import cv2
import numpy as np

from .field import FieldMapper
from .types import Detection, FrameAnalysis

# BGR colours (match the app palette)
OFF_COLOR = (255, 108, 91)     # indigo  #5B6CFF
DEF_COLOR = (105, 99, 255)     # coral   #FF6369
REF_COLOR = (170, 170, 170)
OPEN_COLOR = (140, 214, 61)    # green   #3DD68C
INT_COLOR = (40, 40, 255)      # red
SOFT_COLOR = (68, 181, 245)    # amber   #F5B544
LANE_COLOR = (140, 214, 61)
BALL_COLOR = (40, 110, 160)
SEV_COLOR = {"opportunity": (140, 214, 61), "warning": (105, 99, 255), "info": (200, 200, 200)}
PANEL_BG = (27, 20, 18)        # #12141B
TEAM_A_COLOR = (235, 235, 235)
TEAM_B_COLOR = (150, 150, 160)

PANEL_W = 380
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ellipse(img, center, axes, color, thick=2):
    cv2.ellipse(img, (int(center[0]), int(center[1])), (int(axes[0]), int(axes[1])), 0, 0, 360,
                color, thick, cv2.LINE_AA)


def _alpha_fill(img, draw_fn, alpha=0.3):
    layer = img.copy()
    draw_fn(layer)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def draw_frame(frame: np.ndarray, dets: list[Detection], fa: FrameAnalysis, fm: FieldMapper,
               fps: float, show_vectors: bool = True, labels: dict | None = None,
               topdown: bool = False) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    by_id = {d.track_id: d for d in dets if d.cls != "ball"}

    # --- line of scrimmage
    if fa.los_x is not None:
        ys = np.array([0, 53.3]) if fm.calibrated else np.array([0, h * fm.scale * fm.vstretch])
        p = fm.to_image(np.stack([[fa.los_x, ys[0]], [fa.los_x, ys[1]]]))
        cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "LOS", (int(p[0][0]) + 4, 22), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    # --- soft spot (coverage hole)
    if fa.soft_spot is not None:
        cx, cy, r = fa.soft_spot
        c = fm.to_image([cx, cy])[0]
        ax = fm.yards_to_px_radius(np.array([cx, cy]), min(r * 0.6, 5.0))
        _alpha_fill(img, lambda L: cv2.ellipse(L, tuple(c.astype(int)), ax, 0, 0, 360, SOFT_COLOR, -1), 0.22)
        _ellipse(img, c, ax, SOFT_COLOR, 2)
        lx = int(np.clip(c[0] - 45, 4, w - 110))
        ly = int(np.clip(c[1], 20, h - 40))
        cv2.putText(img, "SOFT SPOT", (lx, ly), FONT, 0.55, SOFT_COLOR, 2, cv2.LINE_AA)

    # --- run lane
    if fa.run_lane is not None and fa.los_x is not None:
        yc, width = fa.run_lane
        d = fa.direction
        quad = np.array([[fa.los_x - d * 1, yc - width / 2], [fa.los_x + d * 5, yc - width / 2],
                         [fa.los_x + d * 5, yc + width / 2], [fa.los_x - d * 1, yc + width / 2]])
        pq = fm.to_image(quad).astype(np.int32)
        _alpha_fill(img, lambda L: cv2.fillPoly(L, [pq], LANE_COLOR), 0.3)
        cv2.polylines(img, [pq], True, LANE_COLOR, 2, cv2.LINE_AA)
        cv2.putText(img, "RUN LANE", tuple(pq[1] + [4, 0]), FONT, 0.55, LANE_COLOR, 2, cv2.LINE_AA)

    # --- players
    for tid, d in by_id.items():
        role = fa.roles.get(tid)
        if role is None and d.team in ("A", "B"):
            color = TEAM_A_COLOR if d.team == "A" else TEAM_B_COLOR     # sides not worked out yet
        else:
            color = OFF_COLOR if role == "offense" else DEF_COLOR if role == "defense" else REF_COLOR
        foot = d.foot_px
        bw = (d.bbox[2] - d.bbox[0])
        if not topdown:
            _ellipse(img, foot, (bw * 0.55, bw * 0.2), color, 2)
        txt = str(tid) if labels is None else labels.get(tid, str(tid))
        if txt:
            cv2.putText(img, txt, (int(foot[0]) - 8, int(d.bbox[1]) - 4), FONT, 0.45, color, 1, cv2.LINE_AA)
        if show_vectors and tid in fa.velocities and tid in fa.positions and role != "ref":
            p0 = fa.positions[tid]
            p1 = p0 + fa.velocities[tid] * 0.8
            a, b = fm.to_image(np.stack([p0, p1]))
            if np.linalg.norm(b - a) > 6:
                cv2.arrowedLine(img, tuple(a.astype(int)), tuple(b.astype(int)), color, 2, cv2.LINE_AA, tipLength=0.25)

    # --- open receivers
    for tid, sep in fa.open_receivers.items():
        if tid in by_id:
            d = by_id[tid]
            foot = d.foot_px
            bw = (d.bbox[2] - d.bbox[0])
            _ellipse(img, foot, (bw * 0.75, bw * 0.75) if topdown else (bw * 0.9, bw * 0.35), OPEN_COLOR, 3)
            cv2.putText(img, f"OPEN {sep:.1f}yd", (int(d.bbox[0]) - 10, int(d.bbox[1]) - 18),
                        FONT, 0.5, OPEN_COLOR, 2, cv2.LINE_AA)

    # --- INT threats: line from defender to receiver
    for di, ri in fa.int_threats:
        if di in by_id and ri in by_id:
            a, b = by_id[di].foot_px, by_id[ri].foot_px
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), INT_COLOR, 2, cv2.LINE_AA)
            cv2.putText(img, "INT RISK", tuple(((a + b) / 2).astype(int)), FONT, 0.5, INT_COLOR, 2, cv2.LINE_AA)

    # --- ball + projected landing
    ball = next((d for d in dets if d.cls == "ball"), None)
    if ball is not None:
        c = ball.center_px
        cv2.circle(img, tuple(c.astype(int)), 7, BALL_COLOR, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(c.astype(int)), 9, (255, 255, 255), 1, cv2.LINE_AA)
    if fa.ball_landing is not None:
        c = fm.to_image(fa.ball_landing)[0]
        cv2.drawMarker(img, tuple(c.astype(int)), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 2)

    # --- header
    phase = "PRE-SNAP" if fa.phase == "presnap" else "LIVE"
    hdr = f"PLAY {fa.stats.get('play', 1)}   {phase}   t={fa.frame / fps:5.2f}s"
    if "deep_safeties" in fa.stats:
        hdr += f"   deep S: {fa.stats['deep_safeties']}"
    if "box_count" in fa.stats:
        hdr += f"   box: {fa.stats['box_count']}"
    if fa.stats.get("skipped"):
        hdr += "   close-up: read paused"
    cv2.rectangle(img, (0, h - 30), (w, h), PANEL_BG, -1)
    cv2.putText(img, hdr, (10, h - 9), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    panel = draw_panel(h, fa, fps)
    return np.hstack([img, panel])


def draw_minimap(fa: FrameAnalysis, size=(PANEL_W - 20, 200)) -> np.ndarray:
    W, H = size
    mm = np.zeros((H, W, 3), np.uint8)
    mm[:] = (38, 82, 36)
    if not fa.positions:
        return mm
    pts = np.array(list(fa.positions.values()))
    cx = fa.los_x if fa.los_x is not None else float(np.median(pts[:, 0]))
    cy = float(np.median(pts[:, 1]))
    span_x, span_y = 40.0, 40.0 * H / W
    sx, sy = W / span_x, H / span_y

    def to_mm(p):
        return int((p[0] - cx) * sx + W / 2), int((p[1] - cy) * sy + H / 2)

    for k in range(-20, 21, 5):  # yard lines every 5
        x = int(W / 2 + k * sx - ((cx % 5) * sx))
        cv2.line(mm, (x, 0), (x, H), (70, 150, 70), 1)
    if fa.los_x is not None:
        cv2.line(mm, (W // 2, 0), (W // 2, H), (0, 255, 255), 1)
    if fa.soft_spot is not None:
        cv2.circle(mm, to_mm(fa.soft_spot[:2]), int(min(fa.soft_spot[2] * 0.6, 5.0) * sx), SOFT_COLOR, 1, cv2.LINE_AA)
    for tid, p in fa.positions.items():
        role = fa.roles.get(tid)
        col = OFF_COLOR if role == "offense" else DEF_COLOR if role == "defense" else REF_COLOR
        cv2.circle(mm, to_mm(p), 4, col, -1, cv2.LINE_AA)
        if tid in fa.open_receivers:
            cv2.circle(mm, to_mm(p), 8, OPEN_COLOR, 2, cv2.LINE_AA)
    for di, ri in fa.int_threats:
        if di in fa.positions and ri in fa.positions:
            cv2.line(mm, to_mm(fa.positions[di]), to_mm(fa.positions[ri]), INT_COLOR, 1, cv2.LINE_AA)
    if fa.ball_pos is not None:
        cv2.circle(mm, to_mm(fa.ball_pos), 3, (255, 255, 255), -1)
    cv2.rectangle(mm, (0, 0), (W - 1, H - 1), (200, 200, 200), 1)
    return mm


def draw_panel(h: int, fa: FrameAnalysis, fps: float) -> np.ndarray:
    panel = np.empty((h, PANEL_W, 3), np.uint8)
    panel[:] = PANEL_BG
    cv2.putText(panel, "PLAY READ", (10, 26), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    y = 40
    mm = draw_minimap(fa)
    if y + mm.shape[0] < h:
        panel[y:y + mm.shape[0], 10:10 + mm.shape[1]] = mm
        y += mm.shape[0] + 14
    legend = [("Offense", OFF_COLOR), ("Defense", DEF_COLOR), ("Open", OPEN_COLOR),
              ("INT risk", INT_COLOR), ("Soft spot", SOFT_COLOR)]
    x = 10
    for name, col in legend:
        cv2.circle(panel, (x + 5, y), 5, col, -1)
        cv2.putText(panel, name, (x + 13, y + 4), FONT, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        x += 72
    y += 22
    cv2.putText(panel, "LIVE INSIGHTS", (10, y), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y += 8
    for ins in reversed(fa.active_insights):
        col = SEV_COLOR.get(ins.severity, (220, 220, 220))
        lines = textwrap.wrap(f"[{ins.time_s:4.1f}s] {ins.message}", 48)
        if y + 18 * len(lines) + 6 > h:
            break
        y += 10
        cv2.rectangle(panel, (8, y), (11, y + 16 * len(lines)), col, -1)
        for ln in lines:
            y += 16
            cv2.putText(panel, ln, (16, y - 3), FONT, 0.4, col, 1, cv2.LINE_AA)
    return panel
