"""Real NFL plays from player-tracking data (NFL Big Data Bowl on Kaggle).

Tracking files give every player's position 10 times a second, in the same
field coordinates the play-reading engine already uses (x: 0-120 yards along
the field incl. end zones, y: 0-53.3 across). So instead of YOLO guessing
where players are from video, we feed exact positions into the same
PlayAnalyzer and draw the reads on a top-down field.

Expected files (names vary by year; columns are what matter):
  tracking_week_*.csv  gameId, playId, nflId, displayName, frameId, club (or team),
                       x, y, playDirection, event, jerseyNumber
  plays.csv            gameId, playId, possessionTeam, defensiveTeam, playDescription,
                       quarter, down, yardsToGo (optional but recommended)
  games.csv            gameId, homeTeamAbbr, visitorTeamAbbr, week, gameDate (optional)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import pandas as pd

from .analytics import AnalyzerConfig, PlayAnalyzer
from .field import FieldMapper
from .overlay import draw_frame
from .pipeline import StepResult, open_writer
from .types import Detection

PX_PER_YD = 12
MARGIN = 20
FIELD_W = int(120 * PX_PER_YD + 2 * MARGIN)
FIELD_H = int(53.3 * PX_PER_YD + 2 * MARGIN)
TEAM_FILL = {"A": (255, 108, 91), "B": (105, 99, 255)}

TRACK_COLS = ["gameId", "playId", "nflId", "displayName", "frameId", "club", "team", "x", "y",
              "playDirection", "event", "jerseyNumber"]


# ------------------------------------------------------------------ loading
def _read_csv(path: Path, usecols=None) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in (usecols or head) if c in head]
    return pd.read_csv(path, usecols=cols, low_memory=False)


def load_tracking(path: str | Path, cache_dir: str | Path = "data/cache") -> pd.DataFrame:
    """Load one tracking CSV (or a cached parquet copy of it, much faster the second time)."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"No file at {path}")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    pq = cache / f"{path.stem}_{int(path.stat().st_mtime)}.parquet"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            pass
    df = _read_csv(path, TRACK_COLS)
    if "club" not in df.columns and "team" in df.columns:
        df = df.rename(columns={"team": "club"})
    need = {"gameId", "playId", "frameId", "club", "x", "y"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} doesn't look like a tracking file (missing {sorted(missing)}).")
    try:
        df.to_parquet(pq, index=False)
    except Exception:
        pass
    return df


def find_files(folder: str | Path) -> dict:
    """Locate tracking / plays / games CSVs inside a Big Data Bowl folder."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"No folder at {folder}")
    csvs = sorted(folder.rglob("*.csv"))
    tracking = [p for p in csvs if "tracking" in p.name.lower() or p.name.lower().startswith("week")]
    plays = next((p for p in csvs if p.name.lower() == "plays.csv"), None)
    games = next((p for p in csvs if p.name.lower() == "games.csv"), None)
    return {"tracking": tracking, "plays": plays, "games": games}


def discover_folders(extra: tuple = ()) -> list[Path]:
    """Find Big Data Bowl folders automatically (Downloads and project data/ only, so macOS
    doesn't ask for Desktop/Documents permission)."""
    home = Path.home()
    roots = [home / "Downloads", Path("data")] + [Path(e) for e in extra]
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for depth_glob in ("tracking_week_*.csv", "*/tracking_week_*.csv", "*/*/tracking_week_*.csv"):
            try:
                for f in root.glob(depth_glob):
                    if f.parent not in found:
                        found.append(f.parent)
            except (PermissionError, OSError):
                continue
    # real data first, the bundled sample last
    return sorted(found, key=lambda p: ("sample_tracking" in str(p), str(p)))


def play_index(tracking: pd.DataFrame, plays: Optional[pd.DataFrame] = None,
               games: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per play in this tracking file, with readable labels."""
    idx = tracking[["gameId", "playId"]].drop_duplicates().reset_index(drop=True)
    if plays is not None:
        keep = [c for c in ["gameId", "playId", "possessionTeam", "defensiveTeam", "quarter", "down",
                            "yardsToGo", "playDescription", "gameClock"] if c in plays.columns]
        idx = idx.merge(plays[keep], on=["gameId", "playId"], how="left")
    if games is not None:
        keep = [c for c in ["gameId", "week", "gameDate", "homeTeamAbbr", "visitorTeamAbbr"] if c in games.columns]
        idx = idx.merge(games[keep], on="gameId", how="left")

    def label(r):
        parts = []
        if "visitorTeamAbbr" in r and pd.notna(r.get("visitorTeamAbbr")):
            parts.append(f"{r['visitorTeamAbbr']} at {r['homeTeamAbbr']}")
        else:
            parts.append(f"Game {r['gameId']}")
        if pd.notna(r.get("quarter")) and pd.notna(r.get("down")):
            parts.append(f"Q{int(r['quarter'])} {int(r['down'])}&{int(r['yardsToGo'])}")
        desc = str(r.get("playDescription") or "")
        parts.append(desc[:90] if desc and desc != "nan" else f"Play {r['playId']}")
        return " · ".join(parts)

    idx["label"] = idx.apply(label, axis=1)
    return idx


# ------------------------------------------------------------------ rendering
def _field_to_px(x, y):
    return MARGIN + x * PX_PER_YD, MARGIN + (53.3 - y) * PX_PER_YD


def field_mapper() -> FieldMapper:
    img = [list(_field_to_px(0, 0)), list(_field_to_px(120, 0)), list(_field_to_px(120, 53.3)), list(_field_to_px(0, 53.3))]
    fld = [[0, 0], [120, 0], [120, 53.3], [0, 53.3]]
    return FieldMapper(FIELD_W, FIELD_H, image_pts=img, field_pts=fld)


def draw_field() -> np.ndarray:
    img = np.zeros((FIELD_H, FIELD_W, 3), np.uint8)
    img[:] = (36, 78, 34)
    p = lambda x, y: tuple(int(v) for v in _field_to_px(x, y))  # noqa: E731
    for ez in (0, 110):  # end zones
        cv2.rectangle(img, p(ez, 53.3), p(ez + 10, 0), (32, 66, 30), -1)
    cv2.rectangle(img, p(0, 53.3), p(120, 0), (220, 220, 220), 2)
    for yd in range(10, 111, 5):
        cv2.line(img, p(yd, 0), p(yd, 53.3), (210, 210, 210), 2 if yd % 10 == 0 else 1, cv2.LINE_AA)
    for yd in range(11, 110):
        for hy in (23.36, 29.96):
            a, b = p(yd, hy - 0.35), p(yd, hy + 0.35)
            cv2.line(img, a, b, (200, 200, 200), 1)
    for yd in range(20, 101, 10):
        num = str(yd - 10 if yd <= 60 else 110 - yd)
        for yy in (12, 41.3):
            x, y = p(yd, yy)
            cv2.putText(img, num, (x - 13, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
    return img


@dataclass
class TrackingPlay:
    frames: pd.DataFrame
    offense: Optional[str]
    defense: Optional[str]
    direction: int
    label: str = ""


def get_play(tracking: pd.DataFrame, game_id: int, play_id: int, plays: Optional[pd.DataFrame] = None) -> TrackingPlay:
    f = tracking[(tracking.gameId == game_id) & (tracking.playId == play_id)].copy()
    if f.empty:
        raise ValueError(f"No tracking rows for game {game_id}, play {play_id}.")
    f["is_ball"] = f["club"].astype(str).str.lower().eq("football") | f.get("nflId", pd.Series(index=f.index)).isna()
    offense = defense = None
    if plays is not None and "possessionTeam" in plays.columns:
        row = plays[(plays.gameId == game_id) & (plays.playId == play_id)]
        if len(row):
            offense = str(row.iloc[0]["possessionTeam"])
            defense = str(row.iloc[0].get("defensiveTeam", "")) or None
    direction = 1
    if "playDirection" in f.columns and f["playDirection"].notna().any():
        direction = 1 if str(f["playDirection"].dropna().iloc[0]).lower() == "right" else -1
    return TrackingPlay(f.sort_values(["frameId"]), offense, defense, direction)


class TrackingPipeline:
    """Same output as PlayVisionPipeline (StepResult per frame), driven by tracking data."""

    def __init__(self, analyzer_cfg: Optional[AnalyzerConfig] = None, fps: float = 10.0):
        self.cfg = analyzer_cfg or AnalyzerConfig()
        self.fps = fps

    def run(self, play: TrackingPlay, out_path: Optional[str] = None) -> Iterator[StepResult]:
        clubs = [c for c in play.frames.loc[~play.frames.is_ball, "club"].dropna().unique()]
        if play.offense in clubs:
            order = [play.offense] + [c for c in clubs if c != play.offense]
        else:
            order = sorted(clubs)
        team_letter = {c: "AB"[i] for i, c in enumerate(order[:2])}
        self.team_names = {v: k for k, v in team_letter.items()}
        cfg = AnalyzerConfig(**{**self.cfg.__dict__})
        if play.offense in team_letter:
            cfg.offense_team = "A"
        cfg.direction = play.direction
        self.analyzer = PlayAnalyzer(self.fps, cfg)
        people = play.frames.loc[~play.frames.is_ball].drop_duplicates("nflId")
        for r in people.itertuples():
            last = str(getattr(r, "displayName", "") or "").split(" ")[-1]
            num = getattr(r, "jerseyNumber", None)
            num_txt = f"#{int(num)}" if num is not None and pd.notna(num) else ""
            self.analyzer.labels[int(r.nflId)] = " ".join(x for x in (num_txt, last) if x and x != "nan") or f"#{int(r.nflId)}"
        self.no_labels = {int(i): "" for i in people.nflId}
        if "event" in play.frames.columns:
            ev = play.frames.loc[play.frames.event.astype(str).str.contains("snap", case=False, na=False), "frameId"]
            if len(ev):
                frame_ids = sorted(play.frames.frameId.unique())
                self.analyzer.snap_hint_frame = frame_ids.index(ev.min())
        fm = field_mapper()
        base = draw_field()
        writer = None
        ident = lambda pts: np.atleast_2d(np.asarray(pts, float))  # noqa: E731  # positions already in yards
        try:
            for i, (fid, fr) in enumerate(play.frames.groupby("frameId", sort=True)):
                img = base.copy()
                dets_field, dets_px = [], []
                for r in fr.itertuples():
                    px, py = _field_to_px(r.x, r.y)
                    if r.is_ball:
                        cv2.circle(img, (int(px), int(py)), 5, (40, 110, 160), -1, cv2.LINE_AA)
                        dets_field.append(Detection(0, "ball", np.array([r.x - .2, r.y - .2, r.x + .2, r.y + .2])))
                        dets_px.append(Detection(0, "ball", np.array([px - 5, py - 5, px + 5, py + 5])))
                        continue
                    team = team_letter.get(r.club)
                    if team is None:
                        continue
                    tid = int(r.nflId)
                    cv2.circle(img, (int(px), int(py)), 10, TEAM_FILL[team], -1, cv2.LINE_AA)
                    cv2.circle(img, (int(px), int(py)), 10, (20, 20, 20), 1, cv2.LINE_AA)
                    num = getattr(r, "jerseyNumber", None)
                    if num is not None and pd.notna(num):
                        t = str(int(num))
                        cv2.putText(img, t, (int(px) - 4 * len(t), int(py) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                    # field-yard box whose bottom-centre is the player's spot (for the analyzer)
                    dets_field.append(Detection(tid, "player", np.array([r.x - .3, r.y - .6, r.x + .3, r.y]), team=team))
                    # pixel box whose bottom-centre is the dot (for the overlay)
                    dets_px.append(Detection(tid, "player", np.array([px - 15, py - 20, px + 15, py]), team=team))
                fa = self.analyzer.update(i, dets_field, ident)
                annotated = draw_frame(img, dets_px, fa, fm, self.fps, labels=self.no_labels, topdown=True)
                if out_path is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = open_writer(str(out_path), self.fps, (w, h))
                    writer.write(annotated)
                yield StepResult(i, annotated, fa, dets_px)
        finally:
            if writer is not None:
                writer.release()

    def insights_frame(self) -> pd.DataFrame:
        rows = [i.as_row() for i in self.analyzer.log]
        return pd.DataFrame(rows, columns=["frame", "time_s", "kind", "severity", "side", "message",
                                           "track_ids", "x_yd", "y_yd"])

    def summary(self) -> dict:
        s = self.analyzer.summary()
        s["teams"] = self.team_names
        return s
