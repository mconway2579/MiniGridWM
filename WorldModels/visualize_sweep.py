"""Visualize world-model sweep performance in an interactive 3D scatter.

Reads TB event files under runs/WorldModels_runs/, parses (num_layers,
num_heads, ff_dim) from each run's directory name, takes the final scalar
under `loss/wm_val` (fallback `loss/val` for pre-rename runs), and opens a
matplotlib 3D scatter — drag to rotate, scroll to zoom.
"""
import os
import re
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS_DIR = os.path.join(_PROJECT_ROOT, "runs", "WorldModels_runs")

NAME_RE = re.compile(r"wm_L(\d+)_H(\d+)_ff(\d+)_")


def final_val_loss(run_dir: str) -> float | None:
    """Latest scalar under `loss/wm_val` (fallback `loss/val`); None if absent."""
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    for tag in ("loss/wm_val", "loss/val"):
        if tag in tags:
            scalars = ea.Scalars(tag)
            if scalars:
                return scalars[-1].value
    return None


def collect(runs_dir: str):
    rows = []
    for run_name in sorted(os.listdir(runs_dir)):
        run_path = os.path.join(runs_dir, run_name)
        if not os.path.isdir(run_path):
            continue
        m = NAME_RE.match(run_name)
        if not m:
            print(f"  skip (unparseable name): {run_name}")
            continue
        L, H, ff = int(m.group(1)), int(m.group(2)), int(m.group(3))
        vl = final_val_loss(run_path)
        if vl is None:
            print(f"  skip (no val scalar): {run_name}")
            continue
        rows.append((run_name, L, H, ff, vl))
        print(f"  L={L:>2} H={H:>2} ff={ff:>4} val={vl:.5f}  ({run_name})")
    return rows


def dedup(rows):
    """Multiple runs with the same (L, H, ff) — keep the one with lowest val."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r[1], r[2], r[3])].append(r)
    out = []
    for key, entries in groups.items():
        if len(entries) > 1:
            best = min(entries, key=lambda e: e[4])
            print(f"  dedup (L={key[0]} H={key[1]} ff={key[2]}): kept val={best[4]:.5f} "
                  f"from {len(entries)} runs")
            out.append(best)
        else:
            out.append(entries[0])
    return out


def plot(rows):
    if not rows:
        print("no rows; nothing to plot")
        return
    L = np.array([r[1] for r in rows])
    H = np.array([r[2] for r in rows])
    ff = np.array([r[3] for r in rows])
    vl = np.array([r[4] for r in rows])

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(H, L, ff, c=vl, cmap="viridis_r", s=160, edgecolor="k",
                    linewidth=0.4)
    ax.set_xlabel("num_heads")
    ax.set_ylabel("num_layers")
    ax.set_zlabel("ff_dim")
    ax.set_title(
        f"world-model sweep ({len(rows)} unique configs) — colored by final val loss "
        "(brighter/yellow = better)"
    )

    ax.set_xticks(sorted(set(H.tolist())))
    ax.set_yticks(sorted(set(L.tolist())))
    ax.set_zticks(sorted(set(ff.tolist())))

    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label("final val loss")

    best = int(np.argmin(vl))
    worst = int(np.argmax(vl))
    ax.text(H[best], L[best], ff[best],
            f"  best ({vl[best]:.4f})", fontsize=8, color="darkgreen")
    ax.text(H[worst], L[worst], ff[worst],
            f"  worst ({vl[worst]:.4f})", fontsize=8, color="darkred")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    print(f"reading runs from {RUNS_DIR}")
    rows = collect(RUNS_DIR)
    rows = dedup(rows)
    plot(rows)
