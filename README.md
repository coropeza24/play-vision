---
title: Play Vision
emoji: 🏈
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Reads football plays from film and NFL tracking data
---

# NFL Play Vision

Computer-vision play reader for football film. Upload footage of your players, your team or recent games;
YOLO detects and tracks every player, the engine reads the play frame by frame, and insights appear **while the
footage plays**, both drawn on the field and listed in a live feed.

## What it highlights

| Read | When | What you see |
|---|---|---|
| Coverage shell (Cover 0 / 1-high / 2-high) | pre-snap | Feed message + deep-safety count |
| Box count (light / loaded) | pre-snap | Run or pass recommendation |
| Pressure look / blitz (5+ rushers) | pre- and post-snap | Warning + hot-read reminder |
| **Run lanes** (drive opportunities) | first 2.5 s after the snap | Green lane drawn through the gap in the front |
| **Open receivers** (pass opportunities) | live | Green halo + separation in yards (now and projected 0.8 s ahead) |
| **Interception windows** (jumping routes) | live | Red line from the defender sitting in the throwing lane to the receiver |
| **Coverage holes** (defensive vulnerabilities) | live | Amber "soft spot" plus which receiver is closest to attack it |
| Ball in flight | live | Projected catch point and who wins the race to it (catch or INT chance) |

Plus the line of scrimmage, team-coloured player markers with track IDs, motion arrows, and a top-down mini-map.

## How it works

```
video ─► YOLO + ByteTrack ─► jersey-colour team split ─► pixel→yard mapping ─► play analyzer ─► overlay + live feed
         (detection.py)       (teams.py, KMeans in Lab)   (field.py)            (analytics.py)    (overlay.py)
                                                                                      │
                                                                     SQLite film library (library.py) ─► team reports
```

* **Detection/tracking:** Ultralytics YOLO with ByteTrack, so every player keeps an ID across frames.
* **Teams:** torso crops with turf pixels masked out, clustered into two jersey colours; referees (striped, low saturation) are filtered out.
* **Offense/defense + direction:** whichever team is closest to the ball is the offense; the defense sits on the far side of the line. Both can be overridden in the sidebar.
* **Snap:** detected when the median player speed jumps. The LOS is frozen at that moment.
* **Reads:** nearest-defender separation with velocity projection, defenders inside the passer→receiver lane, the largest empty circle in the coverage, and gaps in the defensive front.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo_synthetic.py     # end-to-end demo on a generated play (no weights or GPU needed)
python -m pytest -q          # 5 tests
streamlit run app.py         # the app
```

On first use with real video, Ultralytics downloads `yolo11n.pt` automatically. Install `ffmpeg` so annotated
videos play in the browser (otherwise use the download button).

## Real NFL games: tracking data

The **NFL tracking data** tab reads official NFL player-tracking data from the yearly
**NFL Big Data Bowl** on Kaggle: every player's position 10 times a second, on real plays.
The same play-reading engine runs on exact positions instead of YOLO detections and draws
the reads on a top-down field.

1. On kaggle.com, search "NFL Big Data Bowl", open the latest competition, accept the rules,
   and download the data (Data tab -> Download all). Unzip it.
2. In the app: Analyze -> NFL tracking data -> paste the folder path (e.g. `~/Downloads/nfl-big-data-bowl-2026`).
3. Pick a tracking week, filter by offense, pick a play, click **Analyze play**.

The first load of a week converts it to a fast cache in `data/cache/`. To try the tab without
downloading anything, paste `data/sample_tracking` (a generated sample, not a real play).

## Using the app

1. **Roster:** add your team, roster (name, number, position) and games.
2. **Analyze:** upload a file, **paste a link**, or run the demo play, then watch the read update live.
   Links can be direct video URLs (ending in .mp4 etc.), Dropbox share links, or Google Drive files shared
   with "anyone with the link". Streaming pages (YouTube, NFL.com, social media) aren't supported, because those
   sites don't allow downloading their videos.
3. **Overview:** totals across your library and the most recent clips.
4. **Film library:** reopen any clip. Tag track IDs with roster players so insights are credited to the right person.
5. **Team report:** see tendencies across every clip: coverage shells faced, average box, insights per clip, which players get open or get undercut, and where coverage holes appear.

CLI alternative: `python analyze.py play.mp4 --out output/play1`.

## Getting good results on real film

* **Footage:** All-22 / end-zone / high sideline angles work far better than broadcast close-ups. Trim clips to one play each, starting a second or two before the snap.
* **Fine-tune YOLO** (`train.py`): stock COCO weights find players but often miss the ball. Train on a labelled football dataset (classes `player`, `referee`, `football`), for example a public one from Roboflow Universe or 200-500 of your own frames labelled in CVAT, and then set the weights path in the sidebar.
* **Calibrate the field** (sidebar, *Field calibration*): enter 4+ pixel points with their yard coordinates (yard-line × hash intersections). Distances become real yards instead of estimates. This matters most for separation and cushion numbers.
* **Tune thresholds:** open separation, soft-spot size, run-lane width and projection time can all be changed in the sidebar.

## Limitations

* With uncalibrated broadcast footage, distances are approximate. The reads are about *relative* space.
* A moving or panning camera breaks a fixed homography. Use the approximate mode or stable film. A per-frame homography from detected yard lines is the natural next upgrade.
* Pile-ups at the line cause ID switches. Skill-position reads (receivers, DBs) are the most reliable.
* The reads are heuristics. They point you to frames worth checking, and a coach still makes the call.

## Project layout

```
app.py                 Streamlit UI (upload, live view, library, reports)
analyze.py             CLI
train.py               YOLO fine-tuning
demo_synthetic.py      End-to-end demo on a generated play
nfl_vision/
  detection.py         YOLO + ByteTrack wrapper
  teams.py             Jersey-colour team classifier
  field.py             Pixel <-> yard mapping (homography or approximate)
  analytics.py         Play-reading engine (all insights + thresholds)
  overlay.py           Field highlights, mini-map, live insight panel
  pipeline.py          Frame loop, video writer, reports
  library.py           SQLite film library + team reports
  sources.py           Fetch videos from links, trim to one play
  tracking.py          NFL Big Data Bowl tracking data -> same reads, top-down field
  ui.py                App styling and HTML components
  synthetic.py         Generated play + fake detector for demos/tests
tests/test_pipeline.py
```

## Ideas for next steps

* Jersey-number OCR to auto-tag players (crop the back of the jersey → a small digit classifier)
* Automatic yard-line detection (Hough lines + hash marks) for per-frame homography on panning cameras
* Route classification (slant, go, out, curl) from track shapes, to build a route-tree tendency chart
* Expected-completion model trained on NFL Big Data Bowl tracking data, to replace the separation heuristic
