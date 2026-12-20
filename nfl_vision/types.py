"""Shared data types used across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Detection:
    """One tracked object in one frame, as produced by the detector."""
    track_id: int
    cls: str                      # "player", "referee" or "ball"
    bbox: np.ndarray              # [x1, y1, x2, y2] in pixels
    conf: float = 1.0
    team: Optional[str] = None    # "A" / "B" once the team classifier has run

    @property
    def foot_px(self) -> np.ndarray:
        """Bottom-centre of the box: where the player touches the field."""
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, y2], dtype=float)

    @property
    def center_px(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=float)


@dataclass
class Insight:
    """A single coaching insight surfaced while the footage plays."""
    frame: int
    time_s: float
    kind: str          # e.g. "open_receiver", "int_window", "soft_spot", "run_lane"
    severity: str      # "info", "opportunity", "warning"
    side: str          # "offense" or "defense": who should act on it
    message: str
    track_ids: list[int] = field(default_factory=list)
    field_pos: Optional[tuple[float, float]] = None   # yards (x along field, y across)

    def as_row(self) -> dict:
        return {
            "frame": self.frame,
            "time_s": round(self.time_s, 2),
            "kind": self.kind,
            "severity": self.severity,
            "side": self.side,
            "message": self.message,
            "track_ids": ",".join(map(str, self.track_ids)),
            "x_yd": None if self.field_pos is None else round(self.field_pos[0], 1),
            "y_yd": None if self.field_pos is None else round(self.field_pos[1], 1),
        }


@dataclass
class FrameAnalysis:
    """Everything the overlay needs to draw one frame."""
    frame: int
    phase: str = "presnap"                 # "presnap" or "live"
    offense_team: Optional[str] = None
    direction: int = 1                      # +1: offense attacks toward +x
    los_x: Optional[float] = None           # line of scrimmage, yards
    positions: dict[int, np.ndarray] = field(default_factory=dict)    # field yards
    velocities: dict[int, np.ndarray] = field(default_factory=dict)   # yards/s
    roles: dict[int, str] = field(default_factory=dict)               # "offense"/"defense"/"ref"
    open_receivers: dict[int, float] = field(default_factory=dict)    # id -> separation yd
    int_threats: list[tuple[int, int]] = field(default_factory=list)  # (defender, receiver)
    soft_spot: Optional[tuple[float, float, float]] = None            # x, y, radius yd
    run_lane: Optional[tuple[float, float]] = None                    # y_center, width yd
    ball_pos: Optional[np.ndarray] = None
    ball_landing: Optional[np.ndarray] = None
    new_insights: list[Insight] = field(default_factory=list)
    active_insights: list[Insight] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
