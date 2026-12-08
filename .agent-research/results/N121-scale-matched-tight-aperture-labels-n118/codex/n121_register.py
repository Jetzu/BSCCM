#!/usr/bin/env python3
"""Measure the translation from qDPC coordinates to native fluorescence coordinates."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy import fft, ndimage

DATA = Path("/hnvme/workspace/v181bb10-bsccm")
TARGETS = "targets_v5cx_v10.npz"
CHANNELS = ("426-446", "500-550", "550-570", "585-625", "627-673", "690-")
MARKERS = ("CD45", "CD123", "CD19", "CD56", "CD14", "CD16", "HLA-DR", "CD3")
GROUPS = (("CD123", "HLA-DR", "CD14"), ("CD3", "CD19", "CD56"), ("CD45",), ("CD16",))
GOAL_PANELS = ("CD19", "CD56", "HLA-DR", "CD3", "all")
MAX_LAG = 12
REG_CROP = slice(24, 104)
GRID = np.arange(-MAX_LAG, MAX_LAG + 1)
LAG_INDICES = GRID % 80
RY, RX = np.ogrid[-40:40, -40:40]
RADIUS = np.hypot(RY, RX)
WINDOW = np.clip((38 - RADIUS) / 10, 0, 1).astype(np.float32)
IMAGE_KEYS = ("pack/dpc.npy", "pack/fluor.npy")


def load_metadata(data, targets):
    index = pd.read_parquet(data / "bsccm_index.parquet")
    with np.load(targets) as archive:
        target = {key: archive[key] for key in
                  ("slide", "slide_names", "batch", "split", "hist_row", "fov", "names", "mask")}
    if not (np.array_equal(index.global_index, np.arange(len(index)))
            and np.array_equal(index.batch, target["batch"])
            and np.array_equal(index.data_path, target["slide_names"][target["slide"]])):
        raise ValueError("Index and target global row, batch or slide order differ")
    return index, target


def read_surface(data, columns, n):
    frame = pd.read_parquet(data / "bsccm_sm.parquet", columns=["global_index", *columns])
    if not np.array_equal(frame.global_index, np.arange(n)):
        raise ValueError("Surface marker parquet is out of global row order")
    return frame


def initialize_images(data, n):
    global phase, fluor
    phase, fluor = (np.load(data / key, mmap_mode="r") for key in IMAGE_KEYS)
    if phase.shape != (n, 128, 128) or phase.dtype != np.float32:
        raise ValueError("Wrong qDPC pack shape or dtype")
    if fluor.shape != (n, 6, 128, 128) or fluor.dtype != np.uint16:
        raise ValueError("Wrong fluorescence pack shape or dtype")


def train_mask(target):
    return (target["split"] == 0) & (target["hist_row"] < 0)


def gate_column(marker, batch):
    return f"selection_example_{marker}_positive_cells_batch_{batch}"


def calculate_surfaces(job):
    rows, selected = job
    q = np.array(phase[rows, REG_CROP, REG_CROP])
    # Median background per crop, then retain only phase above background.
    q -= np.median(q[:, RADIUS >= 32], axis=1)[:, None, None]
    np.maximum(q, 0, out=q)
    q *= WINDOW
    qnorm = np.linalg.norm(q.reshape(len(q), -1), axis=1)
    fq = fft.rfft2(q)
    maps = np.full((len(rows), len(CHANNELS), len(GRID), len(GRID)), np.nan, np.float32)
    for channel in range(len(CHANNELS)):
        selected_rows = np.flatnonzero(selected[:, channel] & (qnorm > 0) & np.isfinite(qnorm))
        if not len(selected_rows):
            continue
        # The pack stores the six spectral channels in reverse order.
        f = fluor[rows[selected_rows], 5 - channel, REG_CROP, REG_CROP].astype(np.float32)
        f -= np.median(f[:, RADIUS >= 32], axis=1)[:, None, None]
        np.maximum(f, 0, out=f)
        f *= WINDOW
        fnorm = np.linalg.norm(f.reshape(len(f), -1), axis=1)
        keep = fnorm > 0
        corr = fft.irfft2(fft.rfft2(f[keep]) * fq[selected_rows[keep]].conj())
        scores = corr[:, LAG_INDICES[:, None], LAG_INDICES]
        maps[selected_rows[keep], channel] = scores / (
            fnorm[keep] * qnorm[selected_rows[keep]])[:, None, None]
    return maps


def peak(scores):
    """Integer peak for pixel selection, plus quadratic interpolation for reporting."""
    iy, ix = np.unravel_index(scores.argmax(), scores.shape)
    subpixel = []
    for i, line in ((iy, scores[:, ix]), (ix, scores[iy])):
        delta = 0.0
        if 0 < i < len(line) - 1:
            curvature = line[i - 1] + line[i + 1] - 2 * line[i]
            if curvature < 0:
                delta = float(np.clip((line[i - 1] - line[i + 1]) / (2 * curvature), -.5, .5))
        subpixel.append(float(GRID[i] + delta))
    return int(GRID[iy]), int(GRID[ix]), *subpixel, float(scores[iy, ix])


def summarize(maps, fields, boot, rng):
    valid = np.isfinite(maps[:, 0, 0])
    maps, fields = maps[valid], fields[valid]
    unique, inv = np.unique(fields, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Fewer than two usable fields for a slide/channel bootstrap")
    observed = peak(maps.mean(axis=0, dtype=np.float64))
    by_field = np.zeros((len(unique), len(GRID), len(GRID)))
    np.add.at(by_field, inv, maps)
    counts = np.bincount(inv)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=boot)
    resampled = (weights @ by_field.reshape(len(unique), -1)) / (weights @ counts)[:, None]
    shifts = [peak(scores.reshape(len(GRID), len(GRID)))[2:4] for scores in resampled]
    low, high = np.percentile(shifts, [2.5, 97.5], axis=0)
    dy, dx, sub_dy, sub_dx, score = observed
    return dict(dy=dy, dx=dx, subpixel_dy=sub_dy, subpixel_dx=sub_dx,
                dy_ci_low=low[0], dy_ci_high=high[0], dx_ci_low=low[1], dx_ci_high=high[1],
                n_cells=len(maps), n_fields=len(unique), peak_score=score,
                boundary_peak=max(abs(dy), abs(dx)) == MAX_LAG,
                wide_ci=max(high - low) > 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--max-per-slide", type=int, default=4000)
    parser.add_argument("--bright-per-channel", type=int, default=384)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=118)
    args = parser.parse_args()
    if not (args.workers > 0 and 1 <= args.max_per_slide <= 4000
            and 32 <= args.bright_per_channel <= args.max_per_slide and args.bootstrap >= 100):
        parser.error("Use positive workers, 32–4000 sampled rows/slide, at least 32 bright rows and 100 bootstrap draws")
    index, target = load_metadata(args.data, args.targets or args.data / TARGETS)
    initialize_images(args.data, len(index))
    clean = train_mask(target)
    columns = [f"Fluor_{c}_{kind}" for kind in ("total_raw", "background_lowess") for c in CHANNELS]
    gates = [gate_column(m, b) for m in (*MARKERS, "autofluor") for b in np.unique(target["batch"])]
    surface = read_surface(args.data, columns + gates, len(index))
    raw = surface[columns[:6]].to_numpy() - surface[columns[6:]].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    records, calibration = [], []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for slide, frame in index.groupby("data_path", sort=True):
            rows = frame.index.to_numpy()
            panel, batch = frame.antibodies.iloc[0], int(frame.batch.iloc[0])
            eligible = rows[clean[rows]]
            rows = np.sort(rng.choice(eligible, min(len(eligible), args.max_per_slide), replace=False))
            calibration.append(rows)
            gate = gate_column("autofluor" if panel == "unstained" else panel, batch)
            positive = surface.loc[rows, gate].eq(True).to_numpy() if gate in gates else np.zeros(len(rows), bool)
            selection = np.zeros((len(rows), 6), bool)
            cohorts = []
            for ch in range(len(CHANNELS)):
                signal = raw[rows, ch]
                finite = np.isfinite(signal)
                pos, neg = signal[positive & finite], signal[~positive & finite]
                use_gate = len(pos) >= 32 and len(neg) >= 32 and np.median(pos) > np.percentile(neg, 90)
                candidates = np.flatnonzero(finite & (positive if use_gate else True))
                rank = np.argsort(signal[candidates], kind="stable")[-args.bright_per_channel:]
                selection[candidates[rank], ch] = True
                cohorts.append("bright_author_positive" if use_gate else "bright_channel_tail")
            use = selection.any(axis=1)
            rows_used, selection = rows[use], selection[use]
            jobs = [(rows_used[k:k + 48], selection[k:k + 48]) for k in range(0, len(rows_used), 48)]
            maps = np.concatenate(pool.map(calculate_surfaces, jobs, chunksize=1))
            for ch, channel in enumerate(CHANNELS):
                stats = summarize(maps[:, ch], target["fov"][rows_used], args.bootstrap, rng)
                records.append(dict(slide=slide, slide_id=int(target["slide"][rows[0]]),
                                    batch=batch, panel=panel, channel=channel, cohort=cohorts[ch],
                                    n_slide_pool=len(rows), n_slide_image_rows=len(rows_used), **stats))
            print(f"{slide}: {len(rows_used)}/{len(rows)} calibration images", flush=True)
    pd.DataFrame(records).to_csv(args.out / "registration.csv", index=False)
    np.save(args.out / "calibration_rows.npy", np.sort(np.concatenate(calibration)), allow_pickle=False)
    print(f"Wrote {len(records)} slide/channel shifts to {args.out / 'registration.csv'}", flush=True)


if __name__ == "__main__":
    main()
