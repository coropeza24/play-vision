"""Run the full pipeline on a generated play - no YOLO weights or GPU needed.

    python demo_synthetic.py            # writes output/demo/annotated.mp4, insights.csv
"""
from pathlib import Path

from nfl_vision.analytics import AnalyzerConfig
from nfl_vision.pipeline import PipelineConfig, process_video
from nfl_vision.synthetic import VSTRETCH, ReplayDetector, SyntheticPlay


def main():
    out = Path("output/demo")
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "synthetic_play.mp4"
    SyntheticPlay().write_video(str(raw))
    cfg = PipelineConfig(visible_yards=40.0, vertical_stretch=VSTRETCH, realtime=False, analyzer=AnalyzerConfig())
    summary = process_video(str(raw), str(out), cfg, detector=ReplayDetector())
    print("Summary:", summary)
    print((out / "insights.csv").read_text())


if __name__ == "__main__":
    main()
