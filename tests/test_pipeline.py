"""Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nfl_vision.analytics import AnalyzerConfig, PlayAnalyzer  # noqa: E402
from nfl_vision.field import FieldMapper  # noqa: E402
from nfl_vision.library import FilmLibrary  # noqa: E402
from nfl_vision.pipeline import PipelineConfig, process_video  # noqa: E402
from nfl_vision.synthetic import VSTRETCH, ReplayDetector, SyntheticPlay  # noqa: E402
from nfl_vision.teams import TeamClassifier  # noqa: E402


def test_field_mapper_roundtrip():
    fm = FieldMapper(1280, 720, image_pts=[[100, 600], [1100, 600], [1000, 200], [200, 200]],
                     field_pts=[[20, 0], [50, 0], [50, 53.3], [20, 53.3]])
    pts = np.array([[640, 400], [300, 550]])
    back = fm.to_image(fm.to_field(pts))
    assert np.allclose(back, pts, atol=0.5)


def test_team_split_on_synthetic():
    play = SyntheticPlay()
    tc = TeamClassifier(warmup_samples=60)
    for i in range(15):
        frame = play.render(i)
        dets = tc.assign(frame, play.detector(frame))
    teams = {d.track_id: d.team for d in dets if d.cls == "player"}
    off = {teams[i] for i in range(1, 12)}
    dfn = {teams[i] for i in range(21, 32)}
    assert len(off) == 1 and len(dfn) == 1 and off != dfn


def test_full_play_reads(tmp_path):
    raw = tmp_path / "play.mp4"
    SyntheticPlay().write_video(str(raw))
    cfg = PipelineConfig(vertical_stretch=VSTRETCH, realtime=False, analyzer=AnalyzerConfig())
    summary = process_video(str(raw), str(tmp_path / "out"), cfg, detector=ReplayDetector())
    kinds = summary["insight_counts"]
    assert summary["direction"] == 1
    assert summary["shell"] == "2high"
    assert summary["snap_frame"] is not None and 30 <= summary["snap_frame"] <= 40
    for k in ("open_receiver", "soft_spot", "int_window", "catch_window"):
        assert kinds.get(k, 0) > 0, k
    assert (tmp_path / "out" / "annotated.mp4").stat().st_size > 10_000


def test_library_roundtrip(tmp_path):
    import pandas as pd
    lib = FilmLibrary(tmp_path / "f.db")
    tid = lib.add_team("Bears")
    pid = lib.add_player(tid, "Test WR", "10", "WR")
    gid = lib.add_game(tid, "Packers", "2026-12-01")
    ins = pd.DataFrame([{"frame": 1, "time_s": 0.1, "kind": "open_receiver", "severity": "opportunity",
                         "side": "offense", "message": "x", "track_ids": "10", "x_yd": 1.0, "y_yd": 2.0}])
    cid = lib.add_clip(tid, gid, "play", "Game film", "a.mp4", "b.mp4", "offense",
                       {"shell": "2high", "box": 6, "rushers": 4}, ins)
    lib.tag_track(cid, 10, pid)
    rep = lib.team_report(tid)
    assert rep["n_clips"] == 1
    assert rep["player_mentions"]["name"].iloc[0] == "Test WR"


def test_cover0_and_light_box():
    """Hand-built frame: no deep safeties -> Cover 0; 5 in the box -> light box."""
    from nfl_vision.types import Detection
    an = PlayAnalyzer(30, AnalyzerConfig(offense_team="A", direction=1))
    off = [(19, y) for y in (18, 20, 22, 24, 26)] + [(15, 22), (19, 4), (19, 40), (13, 22), (19, 30), (19, 34)]
    dfn = [(21, y) for y in (19, 22, 25)] + [(24, 20), (24, 24), (26, 4), (26, 40), (27, 12), (27, 32),
                                              (25, 0), (25, 45)]
    ident = lambda p: np.atleast_2d(p)  # noqa: E731  (positions already in yards)
    for f in range(15):
        dets = []
        for k, (x, y) in enumerate(off):
            dets.append(Detection(k + 1, "player", np.array([x - .5, y - 2, x + .5, y]), team="A"))
        for k, (x, y) in enumerate(dfn):
            dets.append(Detection(k + 50, "player", np.array([x - .5, y - 2, x + .5, y]), team="B"))
        an.update(f, dets, ident)
    kinds = {i.kind for i in an.log}
    assert an.presnap_summary["shell"] == "cover0"
    assert "light_box" in kinds


def test_link_fetch(tmp_path):
    import http.server
    import threading
    import pytest
    from nfl_vision.sources import SourceError, fetch_video, normalize_url

    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    SyntheticPlay().write_video(str(srv_dir / "play.mp4"))
    (srv_dir / "page.html").write_text("<html>not a video</html>")
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)  # noqa: E731
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        out = fetch_video(f"{base}/play.mp4", tmp_path / "dl")
        assert out.exists() and out.stat().st_size > 10_000
        with pytest.raises(SourceError, match="web page"):
            fetch_video(f"{base}/page.html", tmp_path / "dl")
        with pytest.raises(SourceError, match="error"):
            fetch_video(f"{base}/missing.mp4", tmp_path / "dl")
        from nfl_vision.sources import is_platform, parse_time, trim_video
        assert is_platform("https://www.youtube.com/watch?v=abc") and is_platform("https://youtu.be/abc")
        assert not is_platform(f"{base}/play.mp4")
        assert parse_time("1:23") == 83 and parse_time("") is None and parse_time("1:00:05") == 3605
        clip = trim_video(out, 1.0, 2.5)
        import cv2
        cap = cv2.VideoCapture(str(clip)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        assert 40 <= n <= 50, n
        with pytest.raises(SourceError):
            trim_video(out, 3.0, 2.0)
        assert "dl=1" in normalize_url("https://www.dropbox.com/s/xyz/play.mp4?dl=0")
        assert "id=1AbCdEfGhIjK" in normalize_url("https://drive.google.com/file/d/1AbCdEfGhIjK/view?usp=sharing")
    finally:
        httpd.shutdown()


def _fake_bdb(folder):
    """Write a tiny Big Data Bowl-style tracking_week_1.csv + plays.csv from the scripted play."""
    import pandas as pd
    from nfl_vision.synthetic import SNAP_T, _ball_pos, build_play
    off, dfn = build_play()
    rows = []
    for k in range(50):                       # 5 s at 10 fps
        ts = max(0.0, k / 10 - SNAP_T)
        for team, grp, base in (("CHI", off, 1000), ("BUF", dfn, 2000)):
            for pid, f in grp.items():
                x, y = f(ts)
                rows.append(dict(gameId=2026122000, playId=55, nflId=base + pid, displayName=f"Player {pid}",
                                 frameId=k + 1, club=team, x=x + 20, y=y + 6, playDirection="right",
                                 jerseyNumber=pid, event="ball_snap" if k == 10 else None))
        bx, by = _ball_pos(ts, off)
        rows.append(dict(gameId=2026122000, playId=55, nflId=None, displayName="football", frameId=k + 1,
                         club="football", x=bx + 20, y=by + 6, playDirection="right", jerseyNumber=None, event=None))
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "tracking_week_1.csv", index=False)
    pd.DataFrame([dict(gameId=2026122000, playId=55, possessionTeam="CHI", defensiveTeam="BUF", quarter=2, down=3,
                       yardsToGo=6, playDescription="(9:12) C.Williams pass deep middle to #10")]).to_csv(
        folder / "plays.csv", index=False)
    pd.DataFrame([dict(gameId=2026122000, week=16, homeTeamAbbr="CHI", visitorTeamAbbr="BUF")]).to_csv(
        folder / "games.csv", index=False)


def test_tracking_data_play(tmp_path):
    import pandas as pd
    from nfl_vision import tracking as T
    _fake_bdb(tmp_path / "bdb")
    files = T.find_files(tmp_path / "bdb")
    assert files["plays"] and files["games"] and len(files["tracking"]) == 1
    trk = T.load_tracking(files["tracking"][0], cache_dir=tmp_path / "cache")
    idx = T.play_index(trk, pd.read_csv(files["plays"]), pd.read_csv(files["games"]))
    assert "BUF at CHI" in idx.label.iloc[0] and "Q2 3&6" in idx.label.iloc[0]
    play = T.get_play(trk, 2026122000, 55, pd.read_csv(files["plays"]))
    assert play.offense == "CHI" and play.direction == 1
    pipe = T.TrackingPipeline()
    steps = list(pipe.run(play, str(tmp_path / "trk.mp4")))
    s = pipe.summary()
    assert len(steps) == 50 and s["offense_team"] == "A" and s["teams"]["A"] == "CHI"
    assert s["shell"] == "2high"
    kinds = s["insight_counts"]
    assert kinds.get("open_receiver", 0) > 0 and kinds.get("soft_spot", 0) > 0
    assert any("#10 10" in i.message or "#10" in i.message for i in pipe.analyzer.log)


def test_realtime_skips_slow_frames(tmp_path):
    """A slow detector in real-time mode skips frames and the saved video keeps full length."""
    import time as _t
    import cv2
    raw = tmp_path / "play.mp4"
    SyntheticPlay().write_video(str(raw))
    det = ReplayDetector()

    def slow(frame):
        _t.sleep(0.07)          # ~2x slower than 30 fps
        return det(frame)
    from nfl_vision.pipeline import PlayVisionPipeline
    pipe = PlayVisionPipeline(PipelineConfig(vertical_stretch=VSTRETCH, realtime=True), detector=slow)
    steps = list(pipe.run(str(raw), str(tmp_path / "out.mp4")))
    assert len(steps) >= 148                                   # every frame shown: smooth playback
    assert sum(not s.interpolated for s in steps) < 150 * 0.7  # but the model skipped some
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    assert n >= 140, n


def test_link_cache(tmp_path):
    from nfl_vision.sources import cached_download, link_key, remember_download
    assert link_key("https://www.youtube.com/watch?v=bHn7tDEpYPk&t=5") == link_key("https://youtu.be/bHn7tDEpYPk")
    f = tmp_path / "abc_clip.mp4"
    f.write_bytes(b"x" * 10)
    assert cached_download("https://youtu.be/bHn7tDEpYPk", tmp_path) is None
    remember_download("https://www.youtube.com/watch?v=bHn7tDEpYPk", f)
    assert cached_download("https://youtu.be/bHn7tDEpYPk", tmp_path) == f


def test_team_detection_and_seed(tmp_path):
    from nfl_vision.nfl_teams import detect_teams
    assert detect_teams("Buffalo Bills QB Josh Allen vs. the Chicago Bears") == ["Buffalo Bills", "Chicago Bears"]
    assert detect_teams("Josh_Allen_s_best_plays_vs_Bears") == ["Chicago Bears"]
    assert detect_teams("Allen highlights vs Bears. Buffalo Bills at Chicago Bears") == ["Buffalo Bills", "Chicago Bears"]
    lib = FilmLibrary(tmp_path / "f.db")
    assert len(lib.teams()) == 32 and lib.team_id("Buffalo Bills")
    gid = lib.find_or_add_game(lib.team_id("Buffalo Bills"), "Chicago Bears")
    assert gid == lib.find_or_add_game(lib.team_id("Buffalo Bills"), "Chicago Bears")


def test_highlight_reel_reads_every_play(tmp_path):
    """Two plays separated by a camera cut: each play gets its own fresh read."""
    import cv2
    import numpy as np
    play = SyntheticPlay()
    n = play.n_frames
    vw = cv2.VideoWriter(str(tmp_path / "reel.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for i in range(n):
        vw.write(play.render(i))
    for _ in range(5):
        vw.write(np.zeros((720, 1280, 3), np.uint8))          # cut to a black/replay shot
    for i in range(n):
        vw.write(play.render(i))
    vw.release()

    class ReelDetector:
        def __init__(self):
            self.p, self.k = SyntheticPlay(), 0

        def __call__(self, frame):
            k, self.k = self.k, self.k + 1
            if n <= k < n + 5:
                return []
            self.p.render(k if k < n else k - n - 5)
            return self.p.detector(frame)

    from nfl_vision.pipeline import PlayVisionPipeline
    pipe = PlayVisionPipeline(PipelineConfig(vertical_stretch=VSTRETCH, realtime=False), detector=ReelDetector())
    steps = list(pipe.run(str(tmp_path / "reel.mp4")))
    an = pipe.analyzer
    assert an.play_no >= 2
    second = [i for i in an.log if i.frame > n + 5]
    kinds = {i.kind for i in second}
    assert {"coverage_shell", "open_receiver"} <= kinds, kinds
    # arrows drawn from the start: velocities exist for players in early frames
    assert len(steps[8].analysis.velocities) >= 20


def test_samples_roundtrip(tmp_path):
    import pandas as pd
    from nfl_vision.samples import load_manifest, load_sample, save_sample
    vid = tmp_path / "v.mp4"
    SyntheticPlay().write_video(str(vid))
    ins = pd.DataFrame([{"frame": 1, "time_s": 0.1, "kind": "open_receiver", "severity": "opportunity",
                         "side": "offense", "message": "x", "track_ids": "1", "x_yd": 1, "y_yd": 2}])
    sid = save_sample("My Play!", "desc", "Game film", vid, ins, {"shell": "2high"}, root=tmp_path / "s")
    assert sid == "my-play"
    assert [m["id"] for m in load_manifest(tmp_path / "s")] == ["my-play"]
    got = load_sample("my-play", tmp_path / "s")
    assert got["summary"]["shell"] == "2high" and len(got["insights"]) == 1


def test_onfield_filter_drops_sideline_and_refs():
    import cv2
    from nfl_vision.onfield import OnFieldFilter
    from nfl_vision.types import Detection
    H, W = 720, 1280
    frame = np.zeros((H, W, 3), np.uint8)
    frame[100:] = (40, 140, 40)                       # turf below y=100, dark stands above

    def person(x, y, shirt, pants):
        frame[y - 60:y - 32, x - 10:x + 10] = shirt
        frame[y - 30:y, x - 8:x + 8] = pants
        return np.array([x - 12, y - 66, x + 12, y], float)

    on = person(400, 400, (40, 40, 220), (255, 255, 255))      # red shirt, white pants
    side = person(700, 80, (40, 40, 220), (255, 255, 255))     # standing in the stands strip
    ref_box = person(900, 450, (255, 255, 255), (10, 10, 10))  # shirt first, then stripes
    for x in range(890, 910, 4):
        frame[450 - 60:450 - 32, x:x + 2] = (10, 10, 10)
    extras = [person(150 + 60 * i, 600, (40, 40, 220), (255, 255, 255)) for i in range(6)]
    f = OnFieldFilter()
    for _ in range(4):
        dets = [Detection(track_id=1, cls="player", bbox=on, conf=.9),
                Detection(track_id=2, cls="player", bbox=side, conf=.9),
                Detection(track_id=3, cls="player", bbox=ref_box, conf=.9)] + \
               [Detection(track_id=10 + i, cls="player", bbox=b, conf=.9) for i, b in enumerate(extras)]
        f.mark(frame, dets)
        kept = f.keep(dets)
    ids = {d.track_id for d in kept}
    assert 1 in ids and 2 not in ids and 3 not in ids
