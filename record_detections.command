#!/usr/bin/env bash
# Double-click: records what YOLO sees in the two highlight videos (a few minutes each).
cd "$(dirname "$0")"
mkdir -p data/dumps
U=data/uploads
echo "== 1/2  Bills vs Bears"
.venv/bin/python dump_detections.py "$U/19e1edbf_Josh_Allen_s_best_plays_from_4_TD_343_yard_game_vs_Bears_Wee.mp4" data/dumps/bills-bears.json.gz \
  || { echo "Something went wrong. Send Claude a screenshot."; read -r; exit 1; }
echo "== 2/2  49ers vs Chargers"
.venv/bin/python dump_detections.py "$U/403687bf_San_Francisco_49ers_vs._Los_Angeles_Chargers_Week_15.mp4" data/dumps/niners-chargers.json.gz \
  || { echo "Something went wrong. Send Claude a screenshot."; read -r; exit 1; }
echo
echo "Done! Go back to Claude and say: recording done"
read -r -p "Press Enter to close."
