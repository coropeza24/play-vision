"""Play Vision - Streamlit app.

    streamlit run app.py

Upload a clip or paste a link. YOLO tracks every player, the play-reading
engine calls out what it sees while the film plays (coverage, box count, run
lanes, open receivers, interception windows, coverage holes), and every clip
is saved to a film library for team reports.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from nfl_vision import ui
from nfl_vision.analytics import AnalyzerConfig
from nfl_vision.field import parse_points
from nfl_vision.library import FilmLibrary
from nfl_vision.pipeline import PipelineConfig, PlayVisionPipeline
from nfl_vision.sources import SourceError, fetch_video, parse_time, trim_video, video_meta_text
from nfl_vision.nfl_teams import BY_ABBR, detect_teams
from nfl_vision.synthetic import VSTRETCH, ReplayDetector, SyntheticPlay
from nfl_vision import tracking as trk
from nfl_vision.samples import load_manifest, load_sample

st.set_page_config(page_title="Play Vision", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)

# Hosted mode (set PV_HOSTED=1 on the server): every visitor gets a private workspace with its own
# film library, kept in the page link (?ws=...). Locally everything stays in one library under data/.
HOSTED = os.environ.get("PV_HOSTED") == "1"
MAX_CLIP_MIN = float(os.environ.get("PV_MAX_CLIP_MINUTES", "10" if HOSTED else "0"))   # 0 = no limit
if HOSTED:
    ws = st.query_params.get("ws", "")
    if not re.fullmatch(r"[a-z0-9]{10}", ws or ""):
        ws = uuid.uuid4().hex[:10]
        st.query_params["ws"] = ws
    DATA = Path("data") / "workspaces" / ws
else:
    ws = None
    DATA = Path("data")
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for p in (UPLOADS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner=False)
def _cleanup_old_workspaces(days: int = 7):
    """Hosted only: free disk by removing workspaces nobody has opened for a week."""
    root = Path("data") / "workspaces"
    cutoff = time.time() - days * 86400
    for d in root.glob("*") if root.exists() else []:
        try:
            if d.is_dir() and max((f.stat().st_mtime for f in d.rglob("*")), default=0) < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
    return True


if HOSTED:
    _cleanup_old_workspaces()

SHELL_NAME = {"cover0": "Cover 0", "1high": "1-high", "2high": "2-high"}


@st.cache_resource(show_spinner=False, max_entries=200)
def get_library(path: str, version: int) -> FilmLibrary:
    return FilmLibrary(path)


LIB_VERSION = 3          # bump when FilmLibrary changes so a running app picks up the new code
lib = get_library(str(DATA / "film.db"), LIB_VERSION)


@st.cache_resource(show_spinner=False)
def load_tracking_cached(path: str, mtime: float):
    return trk.load_tracking(path, cache_dir=DATA / "cache")


@st.cache_resource(show_spinner=False)
def load_csv_cached(path: str, mtime: float):
    return pd.read_csv(path, low_memory=False)


def _mt(p):
    return Path(p).stat().st_mtime if p else 0.0


# ------------------------------------------------------------------ helpers
def html(s: str, target=st):
    target.markdown(s, unsafe_allow_html=True)


def show_image(ph, img, max_w: int = 1100):
    """Send a light JPEG to the browser so the live view keeps up."""
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    try:
        ph.image(img, width="stretch", output_format="JPEG")
    except Exception:
        ph.image(img, use_container_width=True, output_format="JPEG")


def show_df(df, target=st, **kw):
    try:
        target.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        target.dataframe(df, use_container_width=True, hide_index=True, **kw)


def chart(c):
    try:
        st.altair_chart(c, width="stretch")
    except Exception:
        st.altair_chart(c, use_container_width=True)


def fps_of(path) -> float:
    cap = cv2.VideoCapture(str(path))
    f = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return f


def to_browser_mp4(src: Path) -> Path:
    """Re-encode to H.264 so the browser can play it (needs ffmpeg on PATH)."""
    if shutil.which("ffmpeg") is None:
        return src
    dst = src.with_name(src.stem + "_h264.mp4")
    if not dst.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)], check=False)
    return dst if dst.exists() else src


def team_picker(key: str, label: str = "Team"):
    teams = lib.teams()
    opts = ["None"] + teams["name"].tolist()
    name = st.selectbox(label, opts, key=key)
    return None if name == "None" else int(teams.loc[teams.name == name, "id"].iloc[0])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    html(ui.BRAND)
    if HOSTED:
        st.caption("This is your private workspace. Bookmark this page to come back to your film; "
                   "anyone with the link can open it.")
    html('<div class="nav-label">Workspace</div>')
    page = st.radio("Navigation", ["Overview", "Analyze", "Film library", "Team report", "Roster"],
                    index=1 if HOSTED else 0, label_visibility="collapsed", key="nav")

    html('<div class="nav-label">Settings</div>')
    with st.expander("Model"):
        weights = st.text_input("YOLO weights", "yolo11n.pt",
                                help="Stock weights work. A fine-tuned football model (train.py) is better.")
        conf = st.slider("Detection confidence", 0.05, 0.9, 0.25, 0.05)
        playback = st.radio("Playback", ["Real time", "Fast", "Every frame"], horizontal=True,
                            help="Real time: plays at normal speed, skipping frames the model can't keep up with. "
                                 "Fast: for long clips; reads every 2nd frame as fast as possible with a lighter "
                                 "live view. Every frame: reads each frame, slowest.")
        imgsz = st.select_slider("Inference size", [480, 640, 960, 1280], 640,
                                 help="Smaller is faster. Raise it for wide shots where players are tiny.")
        stride = 2 if playback == "Fast" else st.slider("Process every Nth frame", 1, 5, 1,
                                                        disabled=playback == "Real time")
        show_every = {"Real time": 1, "Fast": 8}.get(playback) or st.slider("Live view refresh (frames)", 1, 10, 2)
    with st.expander("Play reading"):
        off_team = st.selectbox("Offense jersey group", ["Auto", "A", "B"])
        direction = st.selectbox("Offense attacks toward", ["Auto", "Right", "Left"])
        open_sep = st.slider("Open receiver separation (yd)", 1.5, 6.0, 3.0, 0.5)
        soft_min = st.slider("Coverage hole size (yd)", 3.0, 10.0, 5.0, 0.5)
        lane_min = st.slider("Run lane width (yd)", 2.0, 6.0, 3.0, 0.5)
        lookahead = st.slider("Route projection (s)", 0.3, 1.5, 0.8, 0.1)
    with st.expander("Field calibration"):
        st.caption("Optional. Enter 4+ pixel points and their field spots in yards "
                   "(x along the field, y across, 0 to 53.3) for true distances.")
        visible_yards = st.number_input("Yards visible across frame", 10.0, 120.0, 40.0)
        vstretch = st.number_input("Vertical stretch", 1.0, 4.0, 1.8, 0.1)
        img_pts_txt = st.text_area("Image points (px)", placeholder="312,540; 980,530; 1100,700; 200,710")
        fld_pts_txt = st.text_area("Field points (yd)", placeholder="30,23.6; 40,23.6; 40,29.7; 30,29.7")


def build_cfg(demo: bool) -> PipelineConfig:
    ac = AnalyzerConfig(
        offense_team=None if off_team == "Auto" else off_team,
        direction=None if direction == "Auto" else (1 if direction == "Right" else -1),
        open_sep=open_sep, soft_spot_min=soft_min, run_lane_min=lane_min, lookahead_s=lookahead,
    )
    return PipelineConfig(
        weights=weights, conf=conf, imgsz=imgsz, frame_stride=1 if demo else stride,
        realtime=(playback == "Real time") and not demo,
        visible_yards=40.0 if demo else visible_yards,
        vertical_stretch=VSTRETCH if demo else vstretch,
        image_pts=None if demo else parse_points(img_pts_txt),
        field_pts=None if demo else parse_points(fld_pts_txt),
        analyzer=ac,
    )


def render_results(res: dict):
    s = res["summary"]
    ins = res["insights"]
    k1, k2, k3, k4 = st.columns(4, gap="small")
    html(ui.kpi("Coverage", SHELL_NAME.get(s.get("shell"), "-"), "Shell at the snap"), k1)
    html(ui.kpi("Box count", s.get("box", "-"), "Defenders in the box"), k2)
    html(ui.kpi("Rushers", s.get("rushers", "-"), "Crossed the line by 1s"), k3)
    opps = int((ins["severity"] == "opportunity").sum()) if len(ins) else 0
    html(ui.kpi("Opportunities", opps, f"{len(ins)} insights in total"), k4)
    st.write("")

    left, right = st.columns([3, 2], gap="medium")
    items = ins.sort_values("time_s").to_dict("records") if len(ins) else []
    with left.container(key="card_replay"):
        html(ui.card_title("Annotated replay", res["label"]))
        _vid = Path(res["annotated"])
        st.video(str(_vid if _vid.parts[:1] == ("samples",) else to_browser_mp4(_vid)))
        components.html(ui.timeline_html(items), height=52)
        b1, b2 = st.columns(2)
        b1.download_button("Download video", Path(res["annotated"]).read_bytes(),
                           file_name=f"{res['run_id']}_annotated.mp4", key=f"dlv_{res['run_id']}", width="stretch")
        b2.download_button("Download CSV", ins.to_csv(index=False),
                           file_name=f"{res['run_id']}_insights.csv", key=f"dlc_{res['run_id']}", width="stretch")
    with right.container(key="card_timeline"):
        html(ui.card_title("Play read", "Follows the video · click to jump"))
        components.html(ui.synced_feed_html(items), height=560)


# ================================================================ OVERVIEW
if page == "Overview":
    html(ui.page_header("Overview", "Your film library at a glance."))
    clips = lib.clips()
    ins_all = lib.df("SELECT kind, severity FROM insights")
    k1, k2, k3, k4 = st.columns(4, gap="small")
    html(ui.kpi("Clips analyzed", len(clips), "All teams"), k1)
    html(ui.kpi("Teams", len(lib.teams()), f"{len(lib.players())} players on rosters"), k2)
    html(ui.kpi("Open receivers", int((ins_all.kind == "open_receiver").sum()), "Pass windows flagged"), k3)
    html(ui.kpi("INT windows", int(ins_all.kind.isin(["int_window", "int_opportunity"]).sum()),
                "Throws a defender could jump"), k4)
    st.write("")
    left, right = st.columns([3, 2], gap="medium")
    with left.container(key="card_kinds"):
        html(ui.card_title("What the film shows", "All clips"))
        if len(ins_all):
            counts = ins_all.kind.map(lambda k: ui.KIND_LABEL.get(k, k)).value_counts()
            chart(ui.bar_chart(counts, "#5B6CFF", 300, horizontal=True))
        else:
            html('<div class="empty">Analyze a clip to see what shows up most.</div>')
    with right.container(key="card_recent"):
        html(ui.card_title("Recent clips", f"{len(clips)} total"))
        html(ui.clip_rows(clips.head(8)))

# ================================================================= ANALYZE
elif page == "Analyze":
    html(ui.page_header("Analyze a play", "Upload a clip or paste a link. The read updates as the film plays."))

    with st.container(key="card_source"):
        html(ui.card_title("Source"))
        SAMPLES = load_manifest()
        tab_names = (["Sample plays"] if SAMPLES else []) + ["Upload file", "Paste link", "NFL tracking data", "Demo play"]
        _tabs = st.tabs(tab_names)
        if SAMPLES:
            t_samples, t_file, t_link, t_trk, t_demo = _tabs
        else:
            t_samples = None
            t_file, t_link, t_trk, t_demo = _tabs
        picked_sample = None
        if t_samples is not None:
            with t_samples:
                st.caption("Plays that are already analyzed: pick one to watch the read instantly. "
                           "Then try your own film with Upload file.")
                cols = st.columns(2, gap="small")
                for i, smp in enumerate(SAMPLES):
                    with cols[i % 2].container(key=f"card_sample_{i}"):
                        html(f'<span class="tag accent">{ui.esc(smp.get("tag", ""))}</span>'
                             f'<div style="font-weight:600;font-size:15px;margin:6px 0 4px">{ui.esc(smp["title"])}</div>'
                             f'<div class="row-meta" style="margin-bottom:10px">{ui.esc(smp.get("description", ""))}</div>')
                        if st.button("Watch", key=f"sample_{smp['id']}"):
                            picked_sample = smp
        with t_file:
            up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "m4v"],
                                  label_visibility="collapsed")
            go_file = st.button("Analyze clip", key="go_file", disabled=up is None)
        with t_link:
            url = st.text_input("Video link", label_visibility="collapsed",
                                placeholder=("https://drive.google.com/file/d/...  or a Dropbox / .mp4 link" if HOSTED else
                                             "https://www.youtube.com/watch?v=...  or a Dropbox / Drive / .mp4 link"))
            if HOSTED:
                st.caption("Works with Google Drive files shared with \"anyone with the link\", Dropbox links and direct "
                           ".mp4 links. YouTube links don't work on the online version (YouTube blocks downloads "
                           "to servers), so upload the file instead. Only analyze video you have the right to use.")
            else:
                st.caption("Most reliable: direct .mp4 links, Dropbox, and Google Drive files shared with \"anyone with "
                           "the link\". Video-site links (Vimeo, X, Instagram, YouTube) work only when the site allows the "
                           "download; YouTube often blocks it. Only analyze video you have the right to use.")
            go_link = st.button("Fetch and analyze", key="go_link", disabled=not url.strip())
        with t_trk:
            @st.cache_data(ttl=60, show_spinner=False)
            def _found(extra: str):
                return [str(p) for p in trk.discover_folders(extra=(extra,))]
            with st.popover("Upload tracking CSVs"):
                st.caption("A Big Data Bowl tracking_week_*.csv, plus plays.csv and games.csv if you have them.")
                tups = st.file_uploader("Tracking files", type=["csv"], accept_multiple_files=True,
                                        label_visibility="collapsed")
                if tups and st.button("Save files", key="save_trk"):
                    tdir = DATA / "tracking"
                    tdir.mkdir(parents=True, exist_ok=True)
                    for f in tups:
                        (tdir / Path(f.name).name).write_bytes(f.getbuffer())
                    _found.clear()
                    st.success(f"Saved {len(tups)} file(s).")
            found = _found(str(DATA / "tracking"))
            real = [f for f in found if "sample_tracking" not in f]
            if real:
                st.caption("Real NFL plays from official player-tracking data. Found your Big Data Bowl download.")
            else:
                st.caption("Real NFL plays from official player-tracking data (NFL Big Data Bowl on Kaggle). "
                           + ("Upload a tracking CSV, or try the sample play." if HOSTED else
                              "No download found yet, so the sample play is loaded. Unzip the Kaggle data into "
                              "Downloads and it shows up here automatically."))
            opts = found + ([] if HOSTED else ["Other folder..."])
            choice = st.selectbox("Data folder", opts, key="bdb_choice",
                                  format_func=lambda f: "Sample play (generated)" if "sample_tracking" in f else
                                  ("Your uploaded tracking files" if f == str(DATA / "tracking") else
                                   (f if f == "Other folder..." else Path(f).name)))
            if choice is None:
                bdb_folder = ""
            elif choice == "Other folder...":
                bdb_folder = st.text_input("Folder path", key="bdb_folder",
                                           placeholder="~/Downloads/nfl-big-data-bowl-2026")
            else:
                bdb_folder = choice
            go_trk, trk_choice = False, None
            if bdb_folder.strip():
                try:
                    files = trk.find_files(bdb_folder.strip())
                except FileNotFoundError as e:
                    files = None
                    st.error(str(e))
                if files is not None and not files["tracking"]:
                    st.warning("No tracking CSVs in that folder. Look for files named like tracking_week_1.csv.")
                elif files is not None:
                    tc1, tc2 = st.columns([1, 1])
                    week = tc1.selectbox("Tracking file", files["tracking"], format_func=lambda p: p.name)
                    try:
                        with st.spinner("Loading tracking data. The first load of a week can take a minute."):
                            tdf = load_tracking_cached(str(week), _mt(week))
                            plays_df = load_csv_cached(str(files["plays"]), _mt(files["plays"])) if files["plays"] else None
                            games_df = load_csv_cached(str(files["games"]), _mt(files["games"])) if files["games"] else None
                            pidx = trk.play_index(tdf, plays_df, games_df)
                    except Exception as e:
                        st.error(f"Couldn't read that tracking file: {e}")
                        pidx = None
                    if pidx is not None and len(pidx):
                        teams_avail = sorted(pidx["possessionTeam"].dropna().unique()) if "possessionTeam" in pidx else []
                        team_f = tc2.selectbox("Offense", ["All teams"] + list(teams_avail))
                        sub = pidx if team_f == "All teams" else pidx[pidx.possessionTeam == team_f]
                        pick = st.selectbox(f"Play ({len(sub)})", sub.index.tolist(),
                                            format_func=lambda i: sub.loc[i, "label"])
                        trk_choice = (week, files, sub.loc[pick])
                        go_trk = st.button("Analyze play", key="go_trk")
        with t_demo:
            st.caption("A generated pass play: two-high shell, a safety bites outside and the slot runs into the hole. "
                       "No model download needed.")
            go_demo = st.button("Run demo play", key="go_demo")

    with st.container(key="card_details"):
        html(ui.card_title("Clip details", "Optional"))
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            team_id = team_picker("an_team")
        with c2:
            games = lib.games(team_id) if team_id else pd.DataFrame()
            g_opts = ["None"] + ([f"{r.game_date} vs {r.opponent}" for r in games.itertuples()] if len(games) else [])
            g_sel = st.selectbox("Game", g_opts)
            game_id = None if g_sel == "None" else int(games.iloc[g_opts.index(g_sel) - 1]["id"])
        with c3:
            clip_kind = st.selectbox("Footage", ["Game film", "Player clip", "Practice", "Opponent scouting"])
        with c4:
            team_side = st.selectbox("Your team is on", ["Offense", "Defense", "Unknown"])
        l1, l2, l3 = st.columns([2, 1, 1])
        label = l1.text_input("Play label", placeholder="Q2, 3rd and 6, Trips Right")
        start_txt = l2.text_input("Start at", placeholder="Start of clip", help="Optional, m:ss. Leave both blank to "
                                  "analyze the whole clip; every play in it gets its own read.")
        end_txt = l3.text_input("End at", placeholder="End of clip")

    st.write("")
    run_id = uuid.uuid4().hex[:8]
    out_dir = OUTPUTS / run_id
    src, detector, demo = None, None, False

    if picked_sample is not None:
        _smp = load_sample(picked_sample["id"])
        st.session_state["last_run"] = {"run_id": picked_sample["id"], "summary": _smp["summary"],
                                        "insights": _smp["insights"], "annotated": _smp["annotated"],
                                        "label": picked_sample["title"]}

    if go_file and up is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        src = UPLOADS / f"{run_id}_{Path(up.name).name}"
        src.write_bytes(up.getbuffer())
        default_label = Path(up.name).stem
    elif go_link and HOSTED and re.search(r"(^|//|\.)(youtube\.com|youtu\.be)/", url.strip(), re.I):
        st.error("YouTube links don't work on the online version of Play Vision: YouTube blocks downloads to "
                 "servers. Download the clip yourself and use Upload file, or put it in Google Drive (shared with "
                 "\"anyone with the link\") and paste that link.")
        st.stop()
    elif go_link:
        out_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0, text="Downloading")

        def _p(done, total):
            frac = min(1.0, done / total) if total else 0.0
            bar.progress(frac, text=f"Downloading {done / 1e6:.1f} MB" + (f" of {total / 1e6:.1f} MB" if total else ""))
        try:
            src = fetch_video(url, UPLOADS, progress=_p,
                              max_mb=int(os.environ.get("STREAMLIT_SERVER_MAX_UPLOAD_SIZE", "1000")))
        except SourceError as e:
            bar.empty()
            st.error(str(e))
            st.stop()
        bar.empty()
        default_label = src.name.split("_", 1)[-1].rsplit(".", 1)[0]
    elif go_demo:
        out_dir.mkdir(parents=True, exist_ok=True)
        src = out_dir / "demo_play.mp4"
        SyntheticPlay().write_video(str(src))
        detector, demo = ReplayDetector(), True
        default_label = "Demo play"

    if go_trk and trk_choice is not None:
        week, files, prow = trk_choice
        out_dir.mkdir(parents=True, exist_ok=True)
        tdf = load_tracking_cached(str(week), _mt(week))
        plays_df = load_csv_cached(str(files["plays"]), _mt(files["plays"])) if files["plays"] else None
        play = trk.get_play(tdf, int(prow.gameId), int(prow.playId), plays_df)
        if team_id is None and play.offense in BY_ABBR:
            team_id = lib.team_id(BY_ABBR[play.offense])
            if team_id and play.defense in BY_ABBR:
                gdate = str(prow.get("gameDate", "") or "")
                game_id = lib.find_or_add_game(team_id, BY_ABBR[play.defense], "" if gdate == "nan" else gdate)
        tpipe = trk.TrackingPipeline(build_cfg(False).analyzer)
        # tracking already knows offense/direction; don't let sidebar overrides fight it
        tpipe.cfg.offense_team, tpipe.cfg.direction = None, None
        total = play.frames.frameId.nunique()

        vid, side = st.columns([3, 2], gap="medium")
        with vid.container(key="card_live_trk"):
            html(ui.card_title("Live play", "Tracking data, 10 frames per second"))
            frame_ph = st.empty()
            prog = st.progress(0.0)
        with side.container(key="card_feed_trk"):
            html(ui.card_title("Live read"))
            feed_ph = st.empty()
            html(ui.feed([]), feed_ph)
        feed_items: list[dict] = []
        annotated = out_dir / "annotated.mp4"
        t0 = time.time()
        for step in tpipe.run(play, str(annotated)):
            for ins in step.analysis.new_insights:
                feed_items.insert(0, ins.as_row())
            show_image(frame_ph, step.annotated[:, :, ::-1])
            html(ui.feed(feed_items[:14]), feed_ph)
            prog.progress(min(1.0, (step.frame_idx + 1) / total), text=f"Frame {step.frame_idx + 1} of {total}")
            time.sleep(0.05)   # roughly real time so the read can be followed
        prog.progress(1.0, text=f"Finished in {time.time() - t0:.1f}s")
        summary = tpipe.summary()
        insights = tpipe.insights_frame()
        insights.to_csv(out_dir / "insights.csv", index=False)
        final_label = label or str(prow["label"])[:120]
        clip_id = lib.add_clip(team_id, game_id, final_label, "NFL tracking",
                               f"{week}#{int(prow.gameId)}-{int(prow.playId)}", str(annotated),
                               team_side.lower(), summary, insights)
        st.session_state["last_clip"] = clip_id
        st.session_state["last_run"] = {"run_id": run_id, "summary": summary, "insights": insights,
                                        "annotated": str(annotated), "label": final_label}
        st.toast(f"Saved to the film library as clip {clip_id}")
        st.write("")

    if src is not None and not demo and team_id is None:
        found_teams = detect_teams(video_meta_text(src) + " " + (up.name if (go_file and up is not None) else ""))
        if found_teams:
            team_id = lib.team_id(found_teams[0])
            if len(found_teams) > 1 and team_id:
                game_id = lib.find_or_add_game(team_id, found_teams[1])
            st.caption("Tagged automatically: " + " vs ".join(found_teams[:2]) + ". Change it in Clip details if that's wrong.")

    if src is not None and not demo:
        try:
            t_start, t_end = parse_time(start_txt), parse_time(end_txt)
            if t_start is not None or t_end is not None:
                with st.spinner("Trimming to the play"):
                    src = trim_video(src, t_start, t_end)
        except SourceError as e:
            st.error(str(e))
            st.stop()

    if src is not None and not demo and MAX_CLIP_MIN > 0:
        _c = cv2.VideoCapture(str(src))
        _dur = (_c.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (_c.get(cv2.CAP_PROP_FPS) or 30.0)
        _c.release()
        if _dur > MAX_CLIP_MIN * 60:
            st.error(f"This clip is {_dur / 60:.1f} minutes. The limit here is {MAX_CLIP_MIN:g} minutes: "
                     "use Start at / End at to pick the part you want.")
            st.stop()

    if src is not None:
        try:
            pipe = PlayVisionPipeline(build_cfg(demo), detector=detector)
        except ImportError:
            st.error("The YOLO package isn't installed. Run setup_and_run.command again, or try the demo play.")
            st.stop()

        cap = cv2.VideoCapture(str(src))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        _fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        vid, side = st.columns([3, 2], gap="medium")
        with vid.container(key="card_live"):
            html(ui.card_title("Live film", "Processing"))
            frame_ph = st.empty()
            prog = st.progress(0.0)
        with side.container(key="card_feed"):
            html(ui.card_title("Live read"))
            feed_ph = st.empty()
            html(ui.feed([]), feed_ph)

        feed_items: list[dict] = []
        annotated = out_dir / "annotated.mp4"
        t0 = time.time()
        last_show = 0.0
        realtime = pipe.cfg.realtime
        for n, step in enumerate(pipe.run(str(src), str(annotated))):
            new = step.analysis.new_insights
            for ins in new:
                feed_items.insert(0, ins.as_row())
            if new:
                html(ui.feed(feed_items[:14]), feed_ph)
            now = time.time()
            due = (now - last_show >= 1 / 15) if realtime else (n % show_every == 0)
            if due:
                last_show = now
                show_image(frame_ph, step.annotated[:, :, ::-1])
                prog.progress(min(1.0, step.frame_idx / total), text=f"Analyzing {step.frame_idx / _fps:.0f}s of {total / _fps:.0f}s. "
                              "The replay with a clickable timeline appears below when it's done.")
        prog.progress(1.0, text=f"Done in {time.time() - t0:.0f}s. Scroll down for the replay.")

        summary = pipe.save_report(out_dir)
        insights = pipe.insights_frame()
        final_label = label or default_label
        clip_id = lib.add_clip(team_id, game_id, final_label, clip_kind, str(src), str(annotated),
                               team_side.lower(), summary, insights)
        st.session_state["last_clip"] = clip_id
        st.session_state["last_run"] = {"run_id": run_id, "summary": summary, "insights": insights,
                                        "annotated": str(annotated), "label": final_label}
        st.toast(f"Saved to the film library as clip {clip_id}")
        st.write("")

    if st.session_state.get("last_run"):
        render_results(st.session_state["last_run"])

# ============================================================ FILM LIBRARY
elif page == "Film library":
    html(ui.page_header("Film library", "Every clip you've analyzed. Tag track numbers with players to credit them."))
    with st.container(key="card_filter"):
        team_id = team_picker("lib_team", "Filter by team")
    clips = lib.clips(team_id)
    if clips.empty:
        html('<div class="empty">No clips yet. Analyze some footage first.</div>')
    else:
        st.write("")
        with st.container(key="card_cliptable"):
            html(ui.card_title("Clips", f"{len(clips)}"))
            view = clips[["id", "label", "kind", "team", "opponent", "game_date", "team_side", "shell", "box",
                          "rushers", "created_at"]].copy()
            view["shell"] = view["shell"].map(SHELL_NAME).fillna("")
            show_df(view)
        ids = clips["id"].tolist()
        last = st.session_state.get("last_clip")
        cid = st.selectbox("Open clip", ids, index=ids.index(last) if last in ids else 0,
                           format_func=lambda i: f"{i} · {clips.loc[clips.id == i, 'label'].iloc[0]}")
        row = clips[clips.id == cid].iloc[0]
        ins = lib.insights(int(cid))
        st.write("")
        left, right = st.columns([3, 2], gap="medium")
        with left.container(key="card_libvideo"):
            html(ui.card_title("Replay", row["label"]))
            ap = Path(row["annotated_path"])
            lib_items = ins.sort_values("time_s").to_dict("records") if len(ins) else []
            if ap.exists():
                st.video(str(to_browser_mp4(ap)))
                components.html(ui.timeline_html(lib_items), height=52)
            else:
                html('<div class="empty">The video file for this clip was moved or deleted.</div>')
        with right.container(key="card_libfeed"):
            html(ui.card_title("Play read", "Follows the video · click to jump"))
            components.html(ui.synced_feed_html(lib_items), height=560)

        st.write("")
        with st.container(key="card_tags"):
            html(ui.card_title("Tag players", "Match track numbers on the video to your roster"))
            tids = sorted({int(t) for s in ins["track_ids"].dropna() for t in str(s).split(",") if t.strip()})
            roster = lib.players(int(row["team_id"])) if pd.notna(row["team_id"]) else lib.players()
            if roster.empty:
                html('<div class="empty">Add players on the Roster page first.</div>')
            elif not tids:
                html('<div class="empty">No players were called out in this clip.</div>')
            else:
                names = ["Untagged"] + [f"#{r.number} {r.name}" for r in roster.itertuples()]
                cols = st.columns(4)
                for k, tid in enumerate(tids):
                    choice = cols[k % 4].selectbox(f"Track {tid}", names, key=f"tag_{cid}_{tid}")
                    if choice != "Untagged":
                        lib.tag_track(int(cid), tid, int(roster.iloc[names.index(choice) - 1]["id"]))

# ============================================================= TEAM REPORT
elif page == "Team report":
    html(ui.page_header("Team report", "Tendencies across every clip for one team."))
    with st.container(key="card_teampick"):
        team_id = team_picker("rep_team")
    if team_id is None:
        st.write("")
        html('<div class="empty">Pick a team to see its report. Add teams on the Roster page.</div>')
    else:
        rep = lib.team_report(team_id)
        st.write("")
        k1, k2, k3, k4 = st.columns(4, gap="small")
        top_shell = max(rep["shell_mix"], key=rep["shell_mix"].get) if rep["shell_mix"] else None
        html(ui.kpi("Clips", rep["n_clips"], "Analyzed for this team"), k1)
        html(ui.kpi("Most common shell", SHELL_NAME.get(top_shell, "-"),
                    f"{rep['shell_mix'].get(top_shell, 0):.0%} of clips" if top_shell else ""), k2)
        html(ui.kpi("Average box", f"{rep['avg_box']:.1f}" if rep["avg_box"] is not None else "-", "Defenders"), k3)
        per = rep["insights_per_clip"]
        html(ui.kpi("Open receivers / clip", per.get("open_receiver", 0), "Pass windows"), k4)
        if rep["n_clips"]:
            st.write("")
            a, b = st.columns(2, gap="medium")
            with a.container(key="card_shells"):
                html(ui.card_title("Coverage shells faced"))
                if rep["shell_mix"]:
                    chart(ui.bar_chart(pd.Series({SHELL_NAME.get(k, k): v for k, v in rep["shell_mix"].items()}),
                                       "#5B6CFF", 260))
            with b.container(key="card_perclip"):
                html(ui.card_title("Insights per clip"))
                if per:
                    chart(ui.bar_chart(pd.Series({ui.KIND_LABEL.get(k, k): v for k, v in per.items()}),
                                       "#3DD68C", 260, horizontal=True))
            st.write("")
            with st.container(key="card_players"):
                html(ui.card_title("Player call-outs"))
                pm = rep["player_mentions"]
                if len(pm):
                    show_df(pm.pivot_table(index=["number", "name"], columns="kind", values="count",
                                           fill_value=0).reset_index())
                else:
                    html('<div class="empty">Tag track numbers in the film library to see which players '
                         'get open or get undercut.</div>')
            soft = rep["insights"][rep["insights"].kind == "soft_spot"].dropna(subset=["x_yd", "y_yd"])
            if len(soft):
                st.write("")
                with st.container(key="card_soft"):
                    html(ui.card_title("Where the coverage holes show up", "Field yards"))
                    chart(ui.scatter_chart(soft, "x_yd", "y_yd"))

# ================================================================== ROSTER
elif page == "Roster":
    html(ui.page_header("Roster", "Teams, players and games used to organize your film."))
    a, b = st.columns([1, 2], gap="medium")
    with a.container(key="card_newteam"):
        html(ui.card_title("New team"))
        with st.form("team", border=False):
            n = st.text_input("Team name", label_visibility="collapsed", placeholder="Team name")
            if st.form_submit_button("Add team") and n.strip():
                lib.add_team(n.strip())
                st.rerun()
    with b.container(key="card_teamsel"):
        html(ui.card_title("Team"))
        team_id = team_picker("tp_team", "Select team")
    if team_id:
        st.write("")
        c1, c2 = st.columns(2, gap="medium")
        with c1.container(key="card_addplayer"):
            html(ui.card_title("Add player"))
            with st.form("player", border=False, clear_on_submit=True):
                pn = st.text_input("Name")
                x1, x2 = st.columns(2)
                num = x1.text_input("Jersey number")
                pos = x2.selectbox("Position", ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "CB", "S", "K/P", "Other"])
                if st.form_submit_button("Add player") and pn.strip():
                    lib.add_player(team_id, pn.strip(), num, pos)
        with c2.container(key="card_addgame"):
            html(ui.card_title("Add game"))
            with st.form("game", border=False, clear_on_submit=True):
                opp = st.text_input("Opponent")
                gd = st.date_input("Date")
                if st.form_submit_button("Add game") and opp.strip():
                    lib.add_game(team_id, opp.strip(), str(gd))
        st.write("")
        r1, r2 = st.columns(2, gap="medium")
        with r1.container(key="card_roster"):
            html(ui.card_title("Players"))
            pl = lib.players(team_id)
            show_df(pl[["number", "name", "position"]]) if len(pl) else html('<div class="empty">No players yet.</div>')
        with r2.container(key="card_games"):
            html(ui.card_title("Games"))
            gm = lib.games(team_id)
            show_df(gm[["game_date", "opponent"]]) if len(gm) else html('<div class="empty">No games yet.</div>')
