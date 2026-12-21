"""Turn clips into pre-analyzed sample plays for the app's "Sample plays" tab.

Run on your Mac (it has YOLO and is faster than the server), then push the
samples/ folder to GitHub and redeploy:

    # a clip you have the right to share (your own film, a licensed or free-to-use clip)
    python make_samples.py clip --video ~/Movies/my_play.mp4 \
        --title "Trips Right, 3rd and 6" --desc "Two-high shell, slot beats the nickel" --start 0:05 --end 0:14

    # the built-in samples (generated demo play + sample tracking play)
    python make_samples.py builtin

    # list or remove samples
    python make_samples.py list
    python make_samples.py remove trips-right-3rd-and-6
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from nfl_vision.analytics import AnalyzerConfig
from nfl_vision.pipeline import PipelineConfig, PlayVisionPipeline
from nfl_vision.samples import SAMPLES_DIR, load_manifest, save_sample
from nfl_vision.sources import parse_time, trim_video
from nfl_vision.synthetic import VSTRETCH, ReplayDetector, SyntheticPlay


def run_video(video: Path, out: Path, detector=None, vstretch=1.8):
    if isinstance(detector, str):
        from nfl_vision.replay import DumpDetector
        detector = DumpDetector(detector)
    cfg = PipelineConfig(realtime=False, vertical_stretch=vstretch, analyzer=AnalyzerConfig())
    pipe = PlayVisionPipeline(cfg, detector=detector)
    import time
    t0 = time.time()
    for i, _ in enumerate(pipe.run(str(video), str(out)), 1):
        if i % 300 == 0:
            print(f"   {i} frames analyzed ({time.time() - t0:.0f}s)", flush=True)
    return pipe.insights_frame(), pipe.analyzer.summary()


def builtin():
    tmp = Path(tempfile.mkdtemp())
    raw = tmp / "demo.mp4"
    SyntheticPlay().write_video(str(raw))
    ins, summ = run_video(raw, tmp / "demo_annotated.mp4", ReplayDetector(), VSTRETCH)
    save_sample("Demo pass play", "Generated play: two-high shell, a safety bites outside and the slot runs into the "
                "hole. Shows open receivers, INT windows and the coverage hole.", "Video read",
                tmp / "demo_annotated.mp4", ins, summ, sample_id="demo-pass-play")
    print("saved demo-pass-play")

    from nfl_vision import tracking as trk
    folder = Path("data/sample_tracking")
    if (folder / "tracking_week_1.csv").exists():
        tdf = trk.load_tracking(folder / "tracking_week_1.csv", cache_dir=tmp)
        plays = pd.read_csv(folder / "plays.csv")
        row = plays.iloc[0]
        play = trk.get_play(tdf, int(row.gameId), int(row.playId), plays)
        tp = trk.TrackingPipeline()
        for _ in tp.run(play, str(tmp / "trk.mp4")):
            pass
        save_sample("Tracking-data play (top-down)", "The same reads from player-tracking data, the format the NFL "
                    "publishes for real games. Generated sample, not a real play.", "Tracking data",
                    tmp / "trk.mp4", tp.insights_frame(), tp.summary(), sample_id="tracking-sample-play")
        print("saved tracking-sample-play")


def clip(a):
    tmp = Path(tempfile.mkdtemp())
    src = Path(a.video).expanduser()
    if a.start or a.end:
        src = trim_video(src, parse_time(a.start), parse_time(a.end))
    ins, summ = run_video(src, tmp / "annotated.mp4", a.dump)
    sid = save_sample(a.title, a.desc, a.tag, tmp / "annotated.mp4", ins, summ)
    print(f"saved {sid}: {len(ins)} insights")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("builtin")
    c = sub.add_parser("clip")
    c.add_argument("--video", required=True)
    c.add_argument("--title", required=True)
    c.add_argument("--desc", default="")
    c.add_argument("--tag", default="Game film")
    c.add_argument("--start", default="")
    c.add_argument("--end", default="")
    c.add_argument("--dump", default=None, help="recorded detections (dump_detections.py) instead of running YOLO")
    sub.add_parser("list")
    r = sub.add_parser("remove")
    r.add_argument("id")
    a = ap.parse_args()
    if a.cmd == "builtin":
        builtin()
    elif a.cmd == "clip":
        clip(a)
    elif a.cmd == "list":
        for it in load_manifest():
            print(f"{it['id']:40s} {it['title']}")
    elif a.cmd == "remove":
        items = json.loads((SAMPLES_DIR / "manifest.json").read_text())
        (SAMPLES_DIR / "manifest.json").write_text(json.dumps([i for i in items if i["id"] != a.id], indent=1))
        shutil.rmtree(SAMPLES_DIR / a.id, ignore_errors=True)
        print("removed", a.id)


if __name__ == "__main__":
    main()
