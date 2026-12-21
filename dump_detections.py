"""Record what YOLO sees in a clip (boxes + track ids per frame), so the play reading
can be tuned and re-run without the model.

    python dump_detections.py data/uploads/clip.mp4 data/dumps/clip.json.gz
"""
import gzip
import json
import sys
import time

import cv2

from nfl_vision.detection import YoloTracker
from nfl_vision.pipeline import PipelineConfig


def main(video, out):
    cfg = PipelineConfig()
    det = YoloTracker(cfg.weights, conf=cfg.conf, imgsz=cfg.imgsz)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, cfg.max_width / max(W, 1))
    W2, H2 = int(W * scale), int(H * scale)
    frames, t0 = [], time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (W2, H2), interpolation=cv2.INTER_AREA)
        frames.append([[d.track_id, d.cls, *[round(float(v), 1) for v in d.bbox], round(d.conf, 3)]
                       for d in det(frame)])
        if len(frames) % 300 == 0:
            print(f"   {len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    with gzip.open(out, "wt") as f:
        json.dump({"fps": fps, "size": [W2, H2], "frames": frames}, f)
    print("saved", out, len(frames), "frames")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
