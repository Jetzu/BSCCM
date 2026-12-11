"""Paths and shared plot conventions for the BSCCM current overview."""

import argparse
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hpc/v181bb/v181bb10/.claude/skills/paper-figures")
import pfig

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / ".agent-research/results"
REPORT = RESULTS / "N138-overview-figures-helma-current-lf-marker"
DATA = REPORT / "data"
NOTEBOOK = ROOT / ".agent-research/notebook"
WORK = Path(os.environ.get("BSCCM_WORK", "/hnvme/workspace/v181bb10-bsccm")).resolve()
TARGETS = WORK / "targets_v5cx_v10.npz"
MARKERS = ("CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3")
DRAWS = {"b10": 0, "b01": 1}


def output_dir(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=REPORT / "figures",
                        help="Directory for figure folders (inside the worktree).")
    out = parser.parse_args().out.resolve()
    if not out.is_relative_to(ROOT):
        parser.error("--out must be inside the worktree")
    return out


def result(item, filename):
    (folder,) = RESULTS.glob(f"{item}-*")
    file = folder / filename
    if not file.is_file():
        raise FileNotFoundError(file)
    return file


def source(path, selector):
    path = Path(path)
    name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return f"{name} [{selector}]"


def table(name, frame, data_dir=None):
    if "source" not in frame or frame["source"].isna().any() or frame["source"].eq("").any():
        raise ValueError(f"{name} has rows without provenance")
    folder = DATA if data_dir is None else Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name}.csv"
    frame.to_csv(file, index=False)
    return file


def goal_targets():
    goal = NOTEBOOK / "GOAL.md"
    handoff = NOTEBOOK / "HANDOFF_2026-12-08.md"
    current = float(re.search(r"^target: (\d+\.\d+)", goal.read_text(), re.M)[1])
    legacy = float(re.search(r"^- Target (\.\d+)", handoff.read_text(), re.M)[1])
    return current, legacy


def load_targets():
    with np.load(TARGETS) as data:
        return {key: data[key] for key in ("Y", "mask", "names", "batch", "split", "cls3", "hist_row")}


def test_rows(targets, draw):
    eligible = (targets["mask"].any(axis=1) | (targets["cls3"] >= 0)) & (targets["hist_row"] < 0)
    return np.flatnonzero((targets["batch"] == draw) & (targets["split"] == 2) & eligible)


def marker_indices(targets):
    names = list(targets["names"])
    return [names.index(f"single:{marker}") for marker in MARKERS]


def shades(names, *, baseline=(), primary=None):
    return pfig.colors(names, baseline=baseline, primary=primary, root=ROOT, persist=False)


def grouped_bars(ax, labels, first, second, colors, series, reason):
    """Use pfig bar metadata and solid fills, with fixed positions for two series per category."""
    groups = []
    for a, b in zip(first, second, strict=True):
        groups.extend(([a], [b]))
    names = [f"{label} · {key}" for label in labels for key in series]
    width = 0.34
    pfig.bar(ax, groups, list(colors) * len(labels), names=names, err=None, width=width)
    for i, (bar, rings) in enumerate(zip(ax.patches, list(ax.collections), strict=True)):
        center = i // 2 + (-1 if i % 2 == 0 else 1) * (width / 2 + 0.03)
        bar.set_x(center - width / 2)
        bar.set_label(series[i] if i < 2 else "_nolegend_")
        rings.remove()
    ax.set_xticks(np.arange(len(labels)), labels, rotation=0, ha="center")
    ax.set_xlim(-0.57, len(labels) - 0.43)
    pfig.no_stats(ax, reason)


def legend(ax, **kwargs):
    return ax.legend(frameon=False, handlelength=1.5, **kwargs)


def ensemble_scores():
    path = result("N136", "BSCCM_n136_scores.csv")
    scores = pd.read_csv(path).set_index("arm")
    if not scores.index.is_unique:
        raise ValueError(f"Duplicate arm in {path}")
    return path, scores
