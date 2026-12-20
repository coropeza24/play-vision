"""Play-reading engine.

Consumes tracked players in field coordinates (yards) frame by frame and
produces coaching insights:

  Pre-snap
    * coverage shell   - number of deep safeties (Cover 0 / 1-high / 2-high)
    * box count        - light box (run it) vs loaded box (throw it)
    * blitz look       - defenders walked up to the line
  Post-snap
    * blitz / pressure - number of rushers crossing the line
    * run lanes        - biggest gap in the defensive front ("drive" opportunity)
    * open receivers   - current + projected separation (pass opportunity)
    * INT windows      - defenders positioned to undercut / jump a route
    * soft spots       - biggest hole in the coverage (defensive vulnerability)
    * ball in flight   - projected catch point, who gets there first

All thresholds live in AnalyzerConfig so coaches can tune them.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from .types import Detection, FrameAnalysis, Insight


@dataclass
class AnalyzerConfig:
    offense_team: Optional[str] = None   # "A", "B" or None for auto
    direction: Optional[int] = None      # +1 / -1 or None for auto
    snap_speed: float = 2.2              # yd/s median speed that marks the snap
    deep_safety_depth: float = 9.0       # yd beyond LOS to count as a deep safety
    box_depth: float = 7.0
    box_half_width: float = 7.0
    min_route_depth: float = 3.0         # yd past LOS before a receiver is graded
    route_read_delay_s: float = 0.8      # let routes develop before grading separation
    open_sep: float = 3.0                # yd separation = open
    wide_open_sep: float = 5.0
    lookahead_s: float = 0.8             # projection horizon for routes
    int_close_dist: float = 1.6          # yd: defender this close to projected catch point
    soft_spot_min: float = 5.0           # yd radius of empty space to flag
    run_lane_min: float = 3.0            # yd gap in front to flag
    max_speed: float = 8.5               # yd/s, used for time-to-reach
    insight_cooldown_s: float = 2.0
    history_len: int = 12
    min_players: int = 10                # need this many players in view to read the play


class TrackState:
    def __init__(self, maxlen: int):
        self.t: deque = deque(maxlen=maxlen)
        self.p: deque = deque(maxlen=maxlen)

    def add(self, t: float, p: np.ndarray):
        self.t.append(t)
        self.p.append(np.asarray(p, dtype=float))

    @property
    def pos(self) -> np.ndarray:
        return self.p[-1]

    def velocity(self, window: int = 6) -> np.ndarray:
        n = min(window, len(self.p))
        if n < 2:
            return np.zeros(2)
        t = np.array(list(self.t)[-n:])
        p = np.array(list(self.p)[-n:])
        t = t - t.mean()
        denom = (t ** 2).sum()
        if denom <= 1e-9:
            return np.zeros(2)
        return (t[:, None] * (p - p.mean(axis=0))).sum(axis=0) / denom


class PlayAnalyzer:
    def __init__(self, fps: float, cfg: AnalyzerConfig | None = None):
        self.fps = fps
        self.cfg = cfg or AnalyzerConfig()
        self.tracks: dict[int, TrackState] = defaultdict(lambda: TrackState(self.cfg.history_len))
        self.team_of: dict[int, str] = {}
        self.ball = TrackState(self.cfg.history_len)
        self.phase = "presnap"
        self.snap_frame: Optional[int] = None
        self.snap_start_d: dict[int, float] = {}
        self.offense_team: Optional[str] = self.cfg.offense_team
        self.direction: Optional[int] = self.cfg.direction
        self.los_x: Optional[float] = None
        self._moving_frames = 0
        self._frames_seen = 0
        self._last_emit: dict[tuple, float] = {}
        self.log: list[Insight] = []
        self._active: list[Insight] = []
        self.presnap_summary: dict = {}
        self.labels: dict[int, str] = {}
        self.snap_hint_frame: Optional[int] = None   # exact snap frame when the source knows it
        self.play_no = 1
        self.play_summaries: list[dict] = []
        self._still_frames = 0

    # ------------------------------------------------------------------ plays
    def reset_play(self):
        """Start reading a new play (camera cut or players reset after the whistle). Keeps the log."""
        self.tracks.clear()
        self.ball = TrackState(self.cfg.history_len)
        self.phase = "presnap"
        self.snap_frame = None
        self.snap_start_d = {}
        self.offense_team = self.cfg.offense_team
        self.direction = self.cfg.direction
        self.los_x = None
        self._moving_frames = 0
        self._frames_seen = 0
        self._last_emit.clear()
        if self.presnap_summary:
            self.play_summaries.append({**self.presnap_summary, "offense_team": self.offense_team,
                                        "direction": self.direction})
        self.presnap_summary = {}
        self._still_frames = 0
        self.play_no += 1

    # ------------------------------------------------------------------ helpers
    def _n(self, track_id) -> str:
        """How a player is named in messages (jersey/name when known, else #track id)."""
        return self.labels.get(track_id, f"#{track_id}")

    def _emit(self, out: list[Insight], ins: Insight, key: tuple):
        last = self._last_emit.get(key)
        if last is not None and ins.time_s - last < self.cfg.insight_cooldown_s:
            return
        self._last_emit[key] = ins.time_s
        out.append(ins)
        self.log.append(ins)

    def _down(self, x: float) -> float:
        """Signed yards downfield of the LOS (positive = defense's side)."""
        return (x - self.los_x) * self.direction

    def _ball_y(self, P, off_ids):
        """Lateral position of the ball at the snap: middle of the offensive line."""
        line = [P[i][1] for i in off_ids if abs(self._down(P[i][0])) <= 2.0]
        if len(line) >= 3:
            return float(np.median(line))
        return float(np.median([P[i][1] for i in off_ids])) if off_ids else None

    # ------------------------------------------------------- team orientation
    def _resolve_orientation(self, pos: dict[int, np.ndarray], ball: Optional[np.ndarray]):
        teams = {"A": [], "B": []}
        for tid, p in pos.items():
            t = self.team_of.get(tid)
            if t in teams:
                teams[t].append(p)
        if len(teams["A"]) < 3 or len(teams["B"]) < 3:
            return
        A, B = np.array(teams["A"]), np.array(teams["B"])
        if self.offense_team is None:
            if ball is not None:
                da = np.linalg.norm(A - ball, axis=1).min()
                db = np.linalg.norm(B - ball, axis=1).min()
                self.offense_team = "A" if da < db else "B"
            else:
                # defense is usually more spread in depth (safeties) and the
                # offense is more bunched around the ball
                self.offense_team = "A" if A[:, 0].std() < B[:, 0].std() else "B"
        off = A if self.offense_team == "A" else B
        dfn = B if self.offense_team == "A" else A
        if self.direction is None:
            self.direction = 1 if dfn[:, 0].mean() > off[:, 0].mean() else -1
        # LOS: between the offense's front edge and the defense's front edge
        d = self.direction
        off_front = np.percentile(off[:, 0] * d, 90) * d
        def_front = np.percentile(dfn[:, 0] * d, 10) * d
        self.los_x = float((off_front + def_front) / 2.0)

    # ------------------------------------------------------------- main step
    def update(self, frame_idx: int, dets: list[Detection], to_field) -> FrameAnalysis:
        t = frame_idx / self.fps
        self._frames_seen += 1
        fa = FrameAnalysis(frame=frame_idx)
        new: list[Insight] = []

        players = [d for d in dets if d.cls == "player" and d.team in ("A", "B")]
        refs = [d for d in dets if d.cls == "referee"]
        ball_det = next((d for d in dets if d.cls == "ball"), None)

        for d in players:
            p = to_field(d.foot_px)[0]
            self.tracks[d.track_id].add(t, p)
            self.team_of[d.track_id] = d.team
            fa.positions[d.track_id] = p
        for d in refs:
            fa.positions[d.track_id] = to_field(d.foot_px)[0]
            fa.roles[d.track_id] = "ref"

        ball_pos = None
        if ball_det is not None:
            ball_pos = to_field(ball_det.center_px)[0]
            self.ball.add(t, ball_pos)
            fa.ball_pos = ball_pos

        for tid in fa.positions:
            if tid in self.tracks:
                fa.velocities[tid] = self.tracks[tid].velocity()

        # --- orientation / LOS: refined every pre-snap frame, frozen at snap
        if self.phase == "presnap":
            self._resolve_orientation({k: v for k, v in fa.positions.items() if k in self.team_of}, ball_pos)

        if self.offense_team is None or self.los_x is None:
            fa.phase = self.phase
            return fa
        if len(players) < self.cfg.min_players:
            # close-up, replay or crowd shot: not enough of the field visible for a sound read
            fa.phase = self.phase
            fa.stats["skipped"] = "close-up"
            self._active = [i for i in self._active if t - i.time_s < 3.0]
            fa.active_insights = self._active[-8:]
            return fa

        off_ids = [i for i in fa.positions if self.team_of.get(i) == self.offense_team]
        def_ids = [i for i in fa.positions if i in self.team_of and self.team_of[i] != self.offense_team]
        for i in off_ids:
            fa.roles[i] = "offense"
        for i in def_ids:
            fa.roles[i] = "defense"

        # --- snap detection
        if self.phase == "presnap":
            speeds = [np.linalg.norm(fa.velocities.get(i, 0)) for i in off_ids + def_ids]
            med = float(np.median(speeds)) if speeds else 0.0
            moving = len(speeds) > 6 and med > self.cfg.snap_speed
            self._moving_frames = self._moving_frames + 1 if moving else 0
            hinted = self.snap_hint_frame is not None and frame_idx >= self.snap_hint_frame
            settled = med < self.cfg.snap_speed * 0.6   # don't read the box while players are already moving
            if self._frames_seen > max(2, int(round(self.fps * 0.3))) and settled and not hinted:
                self._presnap_reads(t, frame_idx, fa, off_ids, def_ids, new)
            if hinted or (self.snap_hint_frame is None and self._moving_frames >= 3):
                self.phase = "live"
                self.snap_frame = frame_idx
                self.presnap_summary["snap_frame"] = frame_idx
                self.snap_start_d = {i: self._down(fa.positions[i][0]) for i in def_ids}
                self._emit(new, Insight(frame_idx, t, "snap", "info", "both",
                                        "Snap detected. Post-snap reads running."),
                           ("snap",))

        if self.phase == "live":
            self._live_reads(t, frame_idx, fa, off_ids, def_ids, new)
            speeds = [np.linalg.norm(fa.velocities.get(i, 0)) for i in off_ids + def_ids]
            slow = bool(speeds) and float(np.percentile(speeds, 85)) < 1.0   # nearly everyone stopped
            self._still_frames = self._still_frames + 1 if slow else 0
            since = (frame_idx - (self.snap_frame or frame_idx)) / self.fps
            if since > 3.0 and self._still_frames > 2.0 * self.fps:   # whistle: everyone stopped for ~2 s
                self.reset_play()

        fa.phase = self.phase
        fa.stats["play"] = self.play_no
        fa.offense_team = self.offense_team
        fa.direction = self.direction
        fa.los_x = self.los_x
        fa.new_insights = new
        # insights stay "active" on screen for 3 s
        self._active = [i for i in self._active if t - i.time_s < 3.0] + new
        fa.active_insights = self._active[-8:]
        return fa

    # --------------------------------------------------------- pre-snap reads
    def _presnap_reads(self, t, f, fa, off_ids, def_ids, new):
        cfg = self.cfg
        P = fa.positions
        if len(def_ids) < 5:
            return
        depth = {i: self._down(P[i][0]) for i in def_ids}
        ball_y = self._ball_y(P, off_ids)

        deep = [i for i in def_ids if depth[i] >= cfg.deep_safety_depth]
        n_deep = len(deep)
        if n_deep == 0:
            shell, msg = "cover0", ("Cover-0 look: no deep safety. Blitz likely, man coverage. "
                                    "Offense: hot routes / quick slants; a win on the outside is a TD.")
        elif n_deep == 1:
            shell, msg = "1high", ("Single-high shell (Cover 1/3). Attack the seams and the "
                                   "deep outside thirds; middle of field is closed.")
        else:
            shell, msg = "2high", ("Two-high shell (Cover 2/4). Middle of the field is open; "
                                   "run lanes and the sideline hole between corner and safety (15-20 yd).")
        self.presnap_summary["shell"] = shell
        self._emit(new, Insight(f, t, "coverage_shell", "info", "offense", msg, deep), ("shell", shell))

        if ball_y is not None:
            box = [i for i in def_ids if 0 <= depth[i] <= cfg.box_depth and abs(P[i][1] - ball_y) <= cfg.box_half_width]
            n_box = len(box)
            self.presnap_summary["box"] = n_box
            fa.stats["box_count"] = n_box
            if n_box <= 6:
                self._emit(new, Insight(f, t, "light_box", "opportunity", "offense",
                                        f"Light box ({n_box} defenders). Favourable run look: give it to the back.",
                                        box), ("box", n_box))
            elif n_box >= 8:
                self._emit(new, Insight(f, t, "loaded_box", "opportunity", "offense",
                                        f"Loaded box ({n_box}). Run is outnumbered: play-action / throw it.",
                                        box), ("box", n_box))

            walked_up = [i for i in def_ids if 0 <= depth[i] <= 2.0]
            if len(walked_up) >= 6:
                self._emit(new, Insight(f, t, "blitz_look", "warning", "offense",
                                        f"{len(walked_up)} defenders on the line: pressure look. Set protection, identify the hot read.",
                                        walked_up), ("blitzlook",))
        fa.stats["deep_safeties"] = n_deep

    # ----------------------------------------------------------- live reads
    def _live_reads(self, t, f, fa, off_ids, def_ids, new):
        cfg = self.cfg
        P, V = fa.positions, fa.velocities
        if not off_ids or not def_ids:
            return
        since_snap = (f - self.snap_frame) / self.fps
        D = np.array([P[i] for i in def_ids])
        Dv = np.array([V.get(i, np.zeros(2)) for i in def_ids])
        dtree = cKDTree(D)

        # passer: offense player deepest behind the LOS
        passer = min(off_ids, key=lambda i: self._down(P[i][0]))
        eligible = [i for i in off_ids if i != passer and self._down(P[i][0]) > -6.0
                    and np.linalg.norm(V.get(i, np.zeros(2))) > 1.0]
        receivers = [i for i in eligible if self._down(P[i][0]) > cfg.min_route_depth]

        # --- pressure / blitz (evaluated ~1 s after snap)
        if 0.8 <= since_snap <= 1.2 and "rushers" not in self.presnap_summary:
            rushers = [i for i in def_ids if i in self.snap_start_d
                       and self.snap_start_d[i] - self._down(P[i][0]) > 1.5 and self._down(P[i][0]) < 2.0]
            self.presnap_summary["rushers"] = len(rushers)
            if len(rushers) >= 5:
                self._emit(new, Insight(f, t, "blitz", "warning", "offense",
                                        f"{len(rushers)} rushers: blitz. Ball out fast; vacated zone behind the blitzers.",
                                        rushers), ("blitz",))

        # --- run lanes in the first 2.5 s
        if since_snap <= 2.5:
            ball_y = self._ball_y(P, off_ids) or P[passer][1]
            front = sorted(P[i][1] for i in def_ids
                           if -1.5 <= self._down(P[i][0]) <= 4.0 and abs(P[i][1] - ball_y) <= 10)
            if len(front) >= 2:
                gaps = np.diff(front)
                k = int(np.argmax(gaps))
                if gaps[k] >= cfg.run_lane_min:
                    yc = (front[k] + front[k + 1]) / 2
                    fa.run_lane = (yc, float(gaps[k]))
                    side = "left" if (yc - ball_y) * self.direction > 0 else "right"
                    self._emit(new, Insight(f, t, "run_lane", "opportunity", "offense",
                                            f"Run lane: {gaps[k]:.1f} yd gap in the front, {abs(yc - ball_y):.0f} yd {side} of the ball.",
                                            [], (self.los_x, yc)), ("runlane", round(yc / 3)))

        # --- open receivers + INT windows
        h = cfg.lookahead_s
        Dp = D + Dv * h
        for r in (receivers if since_snap >= cfg.route_read_delay_s else []):
            rp = P[r]
            rv = V.get(r, np.zeros(2))
            sep_now, _ = dtree.query(rp)
            r_future = rp + rv * h
            sep_future = float(np.min(np.linalg.norm(Dp - r_future, axis=1)))
            sep = min(sep_now, sep_future) if sep_future < sep_now else (sep_now + sep_future) / 2
            if sep >= cfg.open_sep:
                fa.open_receivers[r] = float(sep)
                label = "WIDE OPEN" if sep >= cfg.wide_open_sep else "open"
                depth = self._down(rp[0])
                self._emit(new, Insight(f, t, "open_receiver", "opportunity", "offense",
                                        f"{self._n(r)} {label}: {sep:.1f} yd separation at {depth:.0f} yd depth. Pass window.",
                                        [r], tuple(r_future)), ("open", r))
            # undercut: defender projected onto receiver's path AND between passer and receiver
            pr = P[passer]
            to_r = r_future - pr
            L = np.linalg.norm(to_r)
            if L < 3:
                continue
            u = to_r / L
            for j, di in enumerate(def_ids):
                dfut = Dp[j]
                along = float(np.dot(dfut - pr, u))
                perp = float(np.linalg.norm((dfut - pr) - along * u))
                if 0.55 * L <= along <= L - 0.3 and perp <= cfg.int_close_dist:
                    fa.int_threats.append((di, r))
                    self._emit(new, Insight(f, t, "int_window", "warning", "both",
                                            f"INT window: {self._n(di)} sitting in the throwing lane to {self._n(r)}. "
                                            f"Offense: don't force it. Defense: {self._n(di)} can jump this route.",
                                            [di, r], tuple(dfut)), ("int", di, r))
                    break

        # --- soft spot in coverage (defensive vulnerability)
        self._soft_spot(t, f, fa, D, dtree, new, receivers)

        # --- ball in flight
        self._ball_flight(t, f, fa, eligible, def_ids, new)

    def _soft_spot(self, t, f, fa, D, dtree, new, receivers):
        cfg = self.cfg
        d = self.direction
        y_lo, y_hi = D[:, 1].min() - 2, D[:, 1].max() + 2
        deepest = float(np.max((D[:, 0] - self.los_x) * d))
        xs = self.los_x + d * np.arange(3, max(4.0, min(25.0, deepest + 2)), 1.0)
        ys = np.arange(y_lo, y_hi + 0.01, 1.0)
        if len(ys) < 2:
            return
        gx, gy = np.meshgrid(xs, ys)
        grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        dist, _ = dtree.query(grid)
        k = int(np.argmax(dist))
        if dist[k] >= cfg.soft_spot_min:
            cx, cy = grid[k]
            fa.soft_spot = (float(cx), float(cy), float(dist[k]))
            near = ""
            if receivers:
                R = np.array([fa.positions[r] for r in receivers])
                j = int(np.argmin(np.linalg.norm(R - grid[k], axis=1)))
                near = f" {self._n(receivers[j])} is closest to attack it."
            self._emit(new, Insight(f, t, "soft_spot", "warning", "defense",
                                    f"Coverage hole: {dist[k]:.0f} yd of empty space {self._down(cx):.0f} yd downfield.{near}",
                                    [], (float(cx), float(cy))), ("soft", round(cx / 5), round(cy / 5)))

    def _ball_flight(self, t, f, fa, off_ids, def_ids, new):
        if len(self.ball.p) < 4 or fa.ball_pos is None:
            return
        bv = self.ball.velocity(window=4)
        speed = float(np.linalg.norm(bv))
        P = fa.positions
        all_ids = off_ids + def_ids
        nearest = min(np.linalg.norm(P[i] - fa.ball_pos) for i in all_ids)
        if speed < 10.0 or nearest < 2.5:
            self._flight_frames = 0
            return
        self._flight_frames = getattr(self, "_flight_frames", 0) + 1
        if self._flight_frames < 3:
            return
        # closest approach of the ball path to each offensive receiver
        best = None
        for r in off_ids:  # eligible receivers
            rel = P[r] - fa.ball_pos
            tt = max(0.0, float(np.dot(rel, bv) / (speed ** 2)))
            if tt > 3.0:
                continue
            miss = float(np.linalg.norm(fa.ball_pos + bv * tt - (P[r] + fa.velocities.get(r, 0) * tt)))
            if best is None or miss < best[0]:
                best = (miss, r, tt)
        if best is None:
            return
        _, target, tt = best
        catch = fa.ball_pos + bv * tt
        fa.ball_landing = catch
        def_t = {i: np.linalg.norm(P[i] - catch) / self.cfg.max_speed for i in def_ids}
        rec_t = np.linalg.norm(P[target] - catch) / self.cfg.max_speed
        di = min(def_t, key=def_t.get)
        if def_t[di] <= tt + 0.1 and def_t[di] < rec_t:
            self._emit(new, Insight(f, t, "int_opportunity", "warning", "both",
                                    f"Ball in the air to {self._n(target)}: {self._n(di)} can beat him to the catch point. Interception chance.",
                                    [di, target], tuple(catch)), ("intopp", target))
        else:
            self._emit(new, Insight(f, t, "catch_window", "opportunity", "offense",
                                    f"Ball in the air to {self._n(target)}: receiver wins the race to the catch point.",
                                    [target], tuple(catch)), ("catch", target))

    # --------------------------------------------------------------- summary
    def summary(self) -> dict:
        kinds = defaultdict(int)
        for i in self.log:
            kinds[i.kind] += 1
        cur = self.presnap_summary if self.presnap_summary.get("snap_frame") is not None or not self.play_summaries \
            else self.play_summaries[-1]
        return {
            "offense_team": cur.get("offense_team", self.offense_team),
            "direction": cur.get("direction", self.direction),
            "snap_frame": cur.get("snap_frame", self.snap_frame),
            **{k: v for k, v in cur.items() if k not in ("snap_frame", "offense_team", "direction")},
            "insight_counts": dict(kinds),
            "plays": self.play_no,
        }
