"""Stats graphic for the two highlight samples (open it in VS Code and run it).

    python stats_chart.py            -> play_vision_stats.png

Reads samples/*/insights.csv and summary.json. Callouts are counted per play,
because the two highlight videos show a different number of plays.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

GAMES = [("bills-vs-bears-josh-allen-top-plays", "Bills vs Bears"),
         ("49ers-vs-chargers-game-highlights", "49ers vs Chargers")]
CALLOUTS = [("open_receiver", "Open receivers"), ("int_window", "INT windows"),
            ("soft_spot", "Coverage holes"), ("run_lane", "Run lanes")]
SERIES = ["#338ced", "#e76624"]          # categorical slots 1-2, dark mode
SURFACE, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#2c2c2c"

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID})

rows, shells = [], []
for key, name in GAMES:
    d = Path("samples") / key
    ins = pd.read_csv(d / "insights.csv")
    plays = json.loads((d / "summary.json").read_text()).get("plays") or 1
    for kind, label in CALLOUTS:
        rows.append({"game": name, "callout": label, "per_play": (ins.kind == kind).sum() / plays})
    sh = ins[ins.kind == "coverage_shell"].message
    shells.append({"game": name, "Two-high": int(sh.str.startswith("Two-high").sum()),
                   "Single-high": int(sh.str.startswith("Single-high").sum()), "plays": plays})
df = pd.DataFrame(rows)

fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=SURFACE)
fig.text(0.05, 0.92, "Play Vision: what the model read", fontsize=30, fontweight="bold", color=INK)
fig.text(0.05, 0.875, "Week 15 highlight film, computer-vision callouts per play", fontsize=15, color=INK2)

# --- left: callouts per play, grouped horizontal bars
ax = fig.add_axes([0.17, 0.14, 0.44, 0.64], facecolor=SURFACE)
labels = [l for _, l in CALLOUTS][::-1]
h = 0.36
for i, (_, name) in enumerate(GAMES):
    vals = [df[(df.game == name) & (df.callout == l)].per_play.iloc[0] for l in labels]
    ys = [k + (0.5 - i) * (h + 0.04) for k in range(len(labels))]
    ax.barh(ys, vals, height=h, color=SERIES[i], label=name, edgecolor=SURFACE, linewidth=2)
    for y, v in zip(ys, vals):
        ax.text(v + 0.12, y, f"{v:.1f}", va="center", fontsize=13, color=INK)
ax.set_yticks(range(len(labels)), labels, fontsize=15)
ax.set_xlabel("Callouts per play", fontsize=13)
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False, fontsize=13, labelcolor=INK)
ax.set_title("Pass and run windows", loc="left", fontsize=17, color=INK, pad=34)

# --- right: coverage shell at the snap
ax2 = fig.add_axes([0.70, 0.14, 0.26, 0.64], facecolor=SURFACE)
x = range(len(shells))
two = [s["Two-high"] for s in shells]
one = [s["Single-high"] for s in shells]
ax2.bar(x, two, width=0.55, color="#00a888", edgecolor=SURFACE, linewidth=2, label="Two-high")
ax2.bar(x, one, width=0.55, bottom=two, color="#d28e05", edgecolor=SURFACE, linewidth=2, label="Single-high")
for k in x:
    ax2.text(k, two[k] / 2, str(two[k]), ha="center", va="center", fontsize=13, color="#ffffff")
    ax2.text(k, two[k] + one[k] / 2, str(one[k]), ha="center", va="center", fontsize=13, color="#ffffff")
ax2.set_xticks(list(x), [s["game"] for s in shells], fontsize=13, color=INK)
ax2.set_ylabel("Shells read at the snap", fontsize=13)
ax2.yaxis.grid(True, color=GRID, linewidth=1)
ax2.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.tick_params(axis="x", length=0)
ax2.legend(loc="upper left", frameon=False, fontsize=12, labelcolor=INK, bbox_to_anchor=(-0.02, 1.07), ncol=2)
ax2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax2.tick_params(axis="y", length=0)
ax.tick_params(axis="x", length=0)
ax2.set_title("Coverage shells", loc="left", fontsize=17, color=INK, pad=34)

fig.text(0.05, 0.04, "YOLO + ByteTrack, jersey-color team split, refs and sideline filtered out. "
         "Footage: Buffalo Bills, San Francisco 49ers.", fontsize=11, color=INK2)
fig.text(0.95, 0.04, "Chris Oropeza", fontsize=13, color=INK, ha="right", fontweight="bold")
fig.savefig("play_vision_stats.png", facecolor=SURFACE)
print("saved play_vision_stats.png")
