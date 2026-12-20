"""Pixel <-> field-yard mapping.

Two modes:
  * Calibrated: give 4+ pixel points and their real field coordinates in
    yards (e.g. where yard lines meet the hash marks). A homography then maps
    every player's feet onto a true top-down field. Most accurate; best with
    All-22 / end-zone / high sideline footage where the camera is fixed.
  * Approximate (default): a uniform scale from the number of yards visible
    across the frame, with a vertical stretch to undo broadcast foreshortening.
    Fine for relative reads (who is open, where the gaps are) but distances
    are only rough.

Field coordinates: x runs along the field (yards, 0-120 incl. end zones),
y runs across the field (0-53.3 yards).
"""
from __future__ import annotations

import cv2
import numpy as np


class FieldMapper:
    def __init__(self, frame_w: int, frame_h: int, visible_yards: float = 40.0,
                 vertical_stretch: float = 1.8,
                 image_pts: list[list[float]] | None = None,
                 field_pts: list[list[float]] | None = None):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.H = None
        self.H_inv = None
        if image_pts is not None and field_pts is not None and len(image_pts) >= 4:
            src = np.asarray(image_pts, dtype=np.float32)
            dst = np.asarray(field_pts, dtype=np.float32)
            self.H, _ = cv2.findHomography(src, dst)
            self.H_inv = np.linalg.inv(self.H)
        self.scale = visible_yards / float(frame_w)
        self.vstretch = vertical_stretch

    @property
    def calibrated(self) -> bool:
        return self.H is not None

    def to_field(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_px, dtype=float))
        if self.H is not None:
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self.H).reshape(-1, 2)
        x = pts[:, 0] * self.scale
        y = pts[:, 1] * self.scale * self.vstretch
        return np.stack([x, y], axis=1)

    def to_image(self, pts_yd: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_yd, dtype=float))
        if self.H_inv is not None:
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self.H_inv).reshape(-1, 2)
        x = pts[:, 0] / self.scale
        y = pts[:, 1] / (self.scale * self.vstretch)
        return np.stack([x, y], axis=1)

    def yards_to_px_radius(self, at_yd: np.ndarray, radius_yd: float) -> tuple[int, int]:
        """Ellipse radii in pixels for a circle of radius_yd at a field point."""
        c = self.to_image(at_yd)[0]
        rx = self.to_image(np.asarray(at_yd) + [radius_yd, 0])[0]
        ry = self.to_image(np.asarray(at_yd) + [0, radius_yd])[0]
        return max(2, int(np.linalg.norm(rx - c))), max(2, int(np.linalg.norm(ry - c)))


def parse_points(text: str) -> list[list[float]] | None:
    """Parse "x1,y1; x2,y2; ..." into a list of points."""
    text = (text or "").strip()
    if not text:
        return None
    pts = []
    for chunk in text.replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        a, b = chunk.split(",")
        pts.append([float(a), float(b)])
    return pts
