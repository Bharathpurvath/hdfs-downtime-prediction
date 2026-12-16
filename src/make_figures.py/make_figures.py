"""Explanatory chart: which log events travel with failure.

Reads data/templates.csv (written by merge_features.py). No model needed.

Run: python src/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tmpl = pd.read_csv(ROOT / "data" / "templates.csv")

t = tmpl[tmpl.blocks >= 200].copy()
t = t.sort_values("anomaly_rate_when_present").tail(12)
labels = [s[:62] + ("..." if len(s) > 62 else "") for s in t.template]

fig, ax = plt.subplots(figsize=(8.2, 4.8))
ax.barh(labels, t.anomaly_rate_when_present, color="#3b6ea5")
for i, (rate, n) in enumerate(zip(t.anomaly_rate_when_present, t.blocks)):
    ax.text(rate + 0.01, i, f"{rate:.0%} of {n:,} blocks", va="center", fontsize=7)
ax.set_xlabel("share of the blocks containing this event that failed")
ax.set_title("Which log events come with failure (HDFS_v1, 575,061 block traces)", fontsize=10)
ax.set_xlim(0, min(1.05, t.anomaly_rate_when_present.max() * 1.30))
ax.tick_params(axis="y", labelsize=7)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "template_signal.png", dpi=160)
print("wrote figures/template_signal.png")
