"""End-to-end video processing: detect -> track -> team split -> map -> analyze -> draw."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator, Optional

import cv2
import numpy as np
import pandas as pd

from .analytics import AnalyzerConfig, PlayAnalyzer
from .detection import filter_sideline
from .field import FieldMapper
from .overlay import draw_frame
from .teams import TeamClassifier
from .onfield import OnFieldFilter
from .types import Detection, FrameAnalysis


def open_writer(path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 ('avc1') plays in browsers; OpenCV on macOS/Windows can usually write it.
    Falls back to 'mp4v' (plays in desktop players; the app converts it if ffmpeg exists)."""
    for code in ("avc1", "H264", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise IOError(f"Could not open a video writer for {path}")


@dataclass
class PipelineConfig:
    weights: str = "yolo11n.pt"
    conf: float = 0.25
    imgsz: int = 640
    frame_stride: int = 1                # process every Nth frame (when not real time)
    realtime: bool = True                # play at normal speed, skipping frames the model can't keep up with
    cut_threshold: float = 38.0          # mean grey-level change (0-255) that counts as a camera cut
    max_width: int = 1280                # downscale big videos for speed
    visible_yards: float = 40.0
    vertical_stretch: float = 1.8
    image_pts: Optional[list] = None     # homography calibration
    field_pts: Optional[list] = None
    onfield_filter: bool = True          # drop refs, sideline people and extras beyond 11 per team
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)


@dataclass
class StepResult:
    frame_idx: int
    annotated: np.ndarray
    analysis: FrameAnalysis
    detections: list[Detection]
    interpolated: bool = False      # True when the overlay was carried over, not re-read


class PlayVisionPipeline:
    def __init__(self, cfg: PipelineConfig, detector: Optional[Callable[[np.ndarray], list[Detection]]] = None,
                 team_classifier: Optional[TeamClassifier] = None):
        self.cfg = cfg
        if detector is None:
            from .detection import YoloTracker
            detector = YoloTracker(cfg.weights, conf=cfg.conf, imgsz=cfg.imgsz)
        self.detector = detector
        self.teams = team_classifier or TeamClassifier()
        self.onfield = OnFieldFilter() if cfg.onfield_filter else None

    def run(self, video_path: str, out_path: Optional[str] = None) -> Iterator[StepResult]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, self.cfg.max_width / max(W, 1))
        W2, H2 = int(W * scale), int(H * scale)
        if self.cfg.image_pts and scale != 1.0:
            img_pts = (np.asarray(self.cfg.image_pts) * scale).tolist()
        else:
            img_pts = self.cfg.image_pts
        fm = FieldMapper(W2, H2, self.cfg.visible_yards, self.cfg.vertical_stretch, img_pts, self.cfg.field_pts)
        analyzer = PlayAnalyzer(fps, self.cfg.analyzer)
        self.analyzer, self.field_mapper, self.fps = analyzer, fm, fps

        writer = None
        idx = -1
        last = None                     # (dets, fa) from the most recent model frame
        prev_small = None
        since_model = 0
        t_start = time.time()
        rt = self.cfg.realtime
        max_gap = max(1, int(fps / 3))  # in real time, still read the play at least ~3x per second
        out_fps = fps if rt else fps / self.cfg.frame_stride
        try:
            while True:
                idx += 1
                if not rt and idx % self.cfg.frame_stride != 0:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                if scale != 1.0:
                    frame = cv2.resize(frame, (W2, H2), interpolation=cv2.INTER_AREA)

                # camera cut (new play / replay angle in a highlight reel): start a fresh read
                small = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                if prev_small is not None and float(cv2.absdiff(small, prev_small).mean()) > self.cfg.cut_threshold:
                    analyzer.reset_play()
                    last = None
                prev_small = small

                behind = (time.time() - t_start) - idx / fps
                run_model = (not rt) or last is None or behind < 1.0 / fps or since_model + 1 >= max_gap
                if run_model:
                    dets = filter_sideline(self.detector(frame), H2)
                    if self.onfield is not None:
                        self.onfield.mark(frame, dets)
                        dets = self.onfield.keep(dets)
                    dets = self.teams.assign(frame, dets)
                    if self.onfield is not None:
                        dets = self.onfield.cap(dets)
                    fa = analyzer.update(idx, dets, fm.to_field)
                    last = (dets, fa)
                    since_model = 0
                    interpolated = False
                else:
                    # smooth playback: real frame, overlay carried over from the latest read
                    dets, prev = last
                    fa = replace(prev, frame=idx, new_insights=[])
                    since_model += 1
                    interpolated = True
                annotated = draw_frame(frame, dets, fa, fm, fps)
                if out_path is not None:
                    if writer is None:
                        ah, aw = annotated.shape[:2]
                        writer = open_writer(str(out_path), out_fps, (aw, ah))
                    writer.write(annotated)
                if rt:
                    ahead = idx / fps - (time.time() - t_start)
                    if ahead > 0:
                        time.sleep(min(ahead, 0.5))   # never play faster than real time
                yield StepResult(idx, annotated, fa, dets, interpolated)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

    def insights_frame(self) -> pd.DataFrame:
        rows = [i.as_row() for i in self.analyzer.log]
        return pd.DataFrame(rows, columns=["frame", "time_s", "kind", "severity", "side", "message",
                                           "track_ids", "x_yd", "y_yd"])

    def save_report(self, out_dir: str | Path) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = self.insights_frame()
        df.to_csv(out_dir / "insights.csv", index=False)
        summary = self.analyzer.summary()
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary


def process_video(video_path: str, out_dir: str, cfg: Optional[PipelineConfig] = None,
                  detector=None, progress: Optional[Callable[[StepResult], None]] = None) -> dict:
    """Convenience: process a whole clip, write annotated.mp4 + insights.csv + summary.json."""
    cfg = cfg or PipelineConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipe = PlayVisionPipeline(cfg, detector=detector)
    for step in pipe.run(video_path, str(out / "annotated.mp4")):
        if progress:
            progress(step)
    return pipe.save_report(out)
