import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

games = {"Bills vs Bears": "bills-vs-bears-josh-allen-top-plays",
         "49ers vs Chargers": "49ers-vs-chargers-game-highlights"}
callouts = {"open_receiver": "Open receivers", "int_window": "INT windows",
            "soft_spot": "Coverage holes", "run_lane": "Run lanes"}

per_play = {}
shells = {}
for name, folder in games.items():
    ins = pd.read_csv(Path("samples") / folder / "insights.csv")
    plays = json.loads((Path("samples") / folder / "summary.json").read_text())["plays"]
    per_play[name] = [(ins.kind == k).sum() / plays for k in callouts]
    msgs = ins[ins.kind == "coverage_shell"].message
    shells[name] = [msgs.str.startswith("Two-high").sum(), msgs.str.startswith("Single-high").sum()]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

x = np.arange(len(callouts))
width = 0.35
for i, (name, vals) in enumerate(per_play.items()):
    bars = ax1.bar(x + (i - 0.5) * width, vals, width, label=name)
    ax1.bar_label(bars, fmt="%.1f", padding=2)
ax1.set_xticks(x, list(callouts.values()))
ax1.set_ylabel("Callouts per play")
ax1.set_title("Play Vision callouts per play")
ax1.legend()

names = list(shells)
two = [shells[n][0] for n in names]
one = [shells[n][1] for n in names]
ax2.bar(names, two, label="Two-high")
ax2.bar(names, one, bottom=two, label="Single-high")
ax2.set_ylabel("Plays")
ax2.set_title("Coverage shell at the snap")
ax2.set_ylim(0, max(t + o for t, o in zip(two, one)) * 1.2)
ax2.legend()

plt.tight_layout()
plt.savefig("play_vision_stats.png", dpi=150)
plt.show()
