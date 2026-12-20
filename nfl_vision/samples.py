"""Pre-analyzed sample plays that visitors can watch instantly.

Layout:
    samples/
      manifest.json                 [{"id", "title", "description", "tag"}, ...]
      <id>/annotated.mp4            browser-playable (H.264) replay with overlays
      <id>/insights.csv             the play read
      <id>/summary.json             coverage shell, box count, ...

Create samples with make_samples.py (runs the full analysis once, offline).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

SAMPLES_DIR = Path("samples")


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:48] or "sample"


def load_manifest(root: Path = SAMPLES_DIR) -> list[dict]:
    try:
        items = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError):
        return []
    return [it for it in items if (root / it["id"] / "annotated.mp4").exists()]


def load_sample(sample_id: str, root: Path = SAMPLES_DIR) -> dict:
    d = root / sample_id
    try:
        summary = json.loads((d / "summary.json").read_text())
    except (OSError, ValueError):
        summary = {}
    try:
        insights = pd.read_csv(d / "insights.csv")
    except (OSError, ValueError):
        insights = pd.DataFrame(columns=["frame", "time_s", "kind", "severity", "side", "message",
                                         "track_ids", "x_yd", "y_yd"])
    return {"summary": summary, "insights": insights, "annotated": str(d / "annotated.mp4")}


def to_h264(src: Path, dst: Path) -> Path:
    """Re-encode for browsers when ffmpeg exists; otherwise copy as-is."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            "-an", str(dst)])
        if r.returncode == 0 and dst.exists():
            return dst
    shutil.copy(src, dst)
    return dst


def save_sample(title: str, description: str, tag: str, annotated: Path, insights: pd.DataFrame,
                summary: dict, root: Path = SAMPLES_DIR, sample_id: str | None = None) -> str:
    sid = sample_id or slug(title)
    d = root / sid
    d.mkdir(parents=True, exist_ok=True)
    to_h264(Path(annotated), d / "annotated.mp4")
    insights.to_csv(d / "insights.csv", index=False)
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    try:
        items = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError):
        items = []
    items = [it for it in items if it["id"] != sid]
    items.append({"id": sid, "title": title, "description": description, "tag": tag})
    (root / "manifest.json").write_text(json.dumps(items, indent=1))
    return sid
