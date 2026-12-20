"""Command-line analysis of one clip.

    python analyze.py path/to/play.mp4 --out output/play1 [--weights best.pt] [--offense A]
"""
import argparse

from nfl_vision.analytics import AnalyzerConfig
from nfl_vision.pipeline import PipelineConfig, process_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="output/run")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offense", choices=["A", "B"], default=None)
    ap.add_argument("--direction", type=int, choices=[1, -1], default=None)
    ap.add_argument("--visible-yards", type=float, default=40.0)
    a = ap.parse_args()

    cfg = PipelineConfig(weights=a.weights, conf=a.conf, frame_stride=a.stride, visible_yards=a.visible_yards,
                         analyzer=AnalyzerConfig(offense_team=a.offense, direction=a.direction))

    def progress(step):
        for ins in step.analysis.new_insights:
            print(f"[{ins.time_s:6.2f}s] {ins.severity.upper():11s} {ins.message}")

    summary = process_video(a.video, a.out, cfg, progress=progress)
    print("\nSummary:", summary)
    print(f"Annotated video + insights.csv written to {a.out}/")


if __name__ == "__main__":
    main()
