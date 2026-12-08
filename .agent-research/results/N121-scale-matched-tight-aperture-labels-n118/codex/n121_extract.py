#!/usr/bin/env python3
"""Extract registered and sign-reversed marker labels with resumable CPU chunks."""
import argparse
import fcntl
import hashlib
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal as process_signal
from zipfile import BadZipFile

import n121_register as reg
import numpy as np
import pandas as pd
from scipy import ndimage

ARMS = ("registered", "reversed")
PIXELS = ("full", "even", "odd")
INSCRIBED_CIRCLE_AREA = np.pi * 64**2
COFACTORS = {m: 150.0 if m in ("CD16", "CD45") else 500.0 for m in reg.MARKERS}
GROUP_NAMES = ["/".join(g) for g in reg.GROUPS]
CROP = slice(14, 115)
YY, XX = np.ogrid[-50:51, -50:51]
RADIUS = np.hypot(YY, XX)
CENTER = RADIUS <= 5
TARGET_LIMIT = RADIUS <= 40


def aperture(phase):
    """Build a phase-only cell aperture and an annulus with other objects excluded."""
    q = phase[CROP, CROP]
    if not np.isfinite(q).all():
        return None, 1
    smooth = ndimage.gaussian_filter(q, 1.25, radius=4)
    reference = smooth[RADIUS >= 43]
    bg = np.median(reference)
    noise = 1.4826 * np.median(np.abs(reference - bg))
    core = np.percentile(smooth[CENTER], 85)
    if core <= bg + max(3 * noise, .05):
        return None, 2
    blobs, _ = ndimage.label(smooth > bg + max(3 * noise, .15 * (core - bg)),
                             structure=np.ones((3, 3), dtype=bool))
    center = np.unravel_index(np.argmax(np.where(CENTER, smooth, -np.inf)), smooth.shape)
    label = blobs[center]
    target = ndimage.binary_fill_holes((blobs == label) & TARGET_LIMIT)
    if not label or target.sum() < 20:
        return None, 2
    distance = ndimage.distance_transform_edt(~target)
    foreground = distance <= 3
    neighbors = (blobs != 0) & (blobs != label)
    neighbor_padding = ndimage.binary_dilation(neighbors, iterations=3)
    annulus = (distance >= 7) & (distance <= 15) & ~neighbor_padding
    if annulus.sum() < 64:
        return None, 3
    return tuple(tuple(i + CROP.start for i in np.nonzero(region))
                 for region in (foreground, annulus)), 0


def integrate(image, regions, dy, dx):
    """Translate mask coordinates, keeping the detector pixels on their original grid."""
    fy, fx = regions[0]
    by, bx = regions[1]
    foreground = image[fy + dy, fx + dx]
    background = image[by + dy, bx + dx]
    parity = (dy + dx) % 2
    f_even = (fy + fx) % 2 == parity
    b_even = (by + bx) % 2 == parity
    full = foreground.sum(dtype=np.float64) - np.median(background) * len(foreground)
    halves = []
    for fg, bg in ((f_even, b_even), (~f_even, ~b_even)):
        if not (fg.sum() >= 4 and bg.sum() >= 16):
            return np.full(3, np.nan)
        # Report each checkerboard half in full-aperture units.
        halves.append((foreground[fg].mean() - np.median(background[bg])) * len(foreground))
    return np.array([full, *halves])


def extract_chunk(job):
    rows, shifts, shading = job
    signal = np.full((len(rows), 2, 3, 6), np.nan, np.float32)
    geometry = np.zeros((len(rows), 3), np.uint16)  # status, area, annulus area
    for i, row in enumerate(rows):
        regions, status = aperture(reg.phase[row])
        geometry[i, 0] = status
        if status:
            continue
        geometry[i, 1:] = [len(region[0]) for region in regions]
        for ch, (dy, dx) in enumerate(shifts[i]):
            image = reg.fluor[row, 5 - ch]
            registered = integrate(image, regions, dy, dx) / INSCRIBED_CIRCLE_AREA
            reversed_shift = integrate(image, regions, -dy, -dx) / INSCRIBED_CIRCLE_AREA
            signal[i, 0, :, ch] = registered * shading[i, ch]
            signal[i, 1, :, ch] = reversed_shift * shading[i, ch]
        if not np.isfinite(signal[i]).all():
            geometry[i, 0] = 4
    return rows, signal, geometry


def regularized_unmix(values, spectra, weight):
    """Solve nonnegative L1-penalized least squares for two or four fixed spectra."""
    values = np.asarray(values, np.float64)
    k = len(spectra)
    if np.linalg.matrix_rank(spectra) != k:
        raise ValueError("Spectral model is rank deficient")
    gram = spectra @ spectra.T
    penalty = .7 * spectra.shape[1] / k * np.asarray(weight)
    projection = values @ spectra.T - penalty / 2
    # Compare the objective relative to the all-zero solution.
    best = np.zeros(len(values))
    result = np.zeros((len(values), k))
    for size in range(1, k + 1):
        for active in combinations(range(k), size):
            g = gram[np.ix_(active, active)]
            p = projection[:, active]
            x = p @ np.linalg.inv(g)
            objective = -np.sum(x * p, axis=1)
            use = (x >= 0).all(axis=1) & (objective < best)
            result[use] = 0
            result[np.ix_(use, active)] = x[use]
            best[use] = objective[use]
    return result


def unmix(rows, signal, index, target, surface, fit, good):
    names = list(target["names"])
    amplitude = np.full((len(rows), 2, 3, len(names)), np.nan, np.float32)
    batch = target["batch"][rows]
    panels = index.antibodies.to_numpy()[rows]
    slide = target["slide"][rows]
    spectra_report = []
    groups = [names.index(f"grp:{g}") for g in GROUP_NAMES]
    for b in np.unique(batch[fit]):
        raw_spectra = {}
        for marker in (*reg.MARKERS, "autofluor"):
            stain = "unstained" if marker == "autofluor" else marker
            same = fit & (batch == b) & (panels == stain)
            author_gate = surface[reg.gate_column(marker, b)].eq(True).to_numpy()[rows]
            positive = same & author_gate
            negative = same & ~author_gate & np.isin(slide, np.unique(slide[positive]))
            if min(positive.sum(), negative.sum()) < 8:
                raise ValueError(f"Too few calibration cells for batch {b} {marker}")
            x = signal[:, 0, 0]
            raw_spectra[marker] = np.maximum(0, x[positive].mean(axis=0, dtype=np.float64)
                                            - x[negative].mean(axis=0, dtype=np.float64))
            spectra_report.append(dict(batch=b, spectrum=marker, n_positive=int(positive.sum()),
                                       n_negative=int(negative.sum()),
                                       **dict(zip(reg.CHANNELS, raw_spectra[marker]))))
        for group, name in zip(reg.GROUPS, GROUP_NAMES):
            if len(group) > 1:
                raw_spectra[name] = np.mean([raw_spectra[m] for m in group], axis=0)
                spectra_report.append(dict(batch=b, spectrum=name,
                                           **dict(zip(reg.CHANNELS, raw_spectra[name]))))
        norm = {m: np.linalg.norm(s) for m, s in raw_spectra.items()}
        if min(norm.values()) <= 0:
            raise ValueError(f"Unidentifiable spectrum for batch {b}")
        unit = {m: s / norm[m] for m, s in raw_spectra.items()}
        pooled = np.stack([unit[g] for g in GROUP_NAMES])
        _, _, vh = np.linalg.svd(np.stack([raw_spectra[g] for g in GROUP_NAMES]), full_matrices=False)
        group_weight = pooled @ np.abs(vh[0]) / [norm[g] for g in GROUP_NAMES]
        autofl = unit["autofluor"]
        for panel in np.unique(panels[batch == b]):
            keep = np.flatnonzero(good & (batch == b) & (panels == panel))
            values = signal[keep].reshape(-1, 6)
            if panel in ("unstained", "all"):
                z = regularized_unmix(values, pooled, group_weight).reshape(-1, 2, 3, 4)
                amplitude[keep[:, None], :, :, groups] = z.transpose(0, 3, 1, 2)
            if panel == "unstained":
                z = regularized_unmix(values, autofl[None, :], [1])
                amplitude[keep, :, :, names.index("autofl")] = z.reshape(-1, 2, 3)
            elif panel in reg.MARKERS:
                z = regularized_unmix(values, np.stack([unit[panel], autofl]),
                                       [float(autofl @ unit[panel] / norm[panel]), 1])
                cols = [names.index(f"single:{panel}"), names.index("autofl")]
                amplitude[keep[:, None], :, :, cols] = z.reshape(-1, 2, 3, 2).transpose(0, 3, 1, 2)
    return amplitude, spectra_report


def normalize(rows, amplitude, target, fit, panels, good):
    """Reuse fixed N051 cofactors and v3/v5 normalization on clean split 0."""
    batch, slide = target["batch"][rows], target["slide"][rows]
    names = target["names"]
    mask = target["mask"][rows] & good[:, None]
    labels = np.zeros_like(amplitude, dtype=np.float32)
    stats = []
    for j, name in enumerate(names):
        for b in np.unique(batch[fit]):
            train = fit & (batch == b)
            selected = mask[:, j] & (batch == b)
            ref = selected & fit
            if not selected.any():
                continue
            if ref.sum() < 2:
                raise ValueError(f"Insufficient clean split-0 reference for {name} batch {b}")
            a = amplitude[:, :, :, j].astype(np.float64)
            full = a[:, 0, 0]
            pooled = name.startswith("grp:")
            floor_ref = train & (panels == "unstained") if pooled else ref
            # Reproduce the author's low-end clipping without using validation or test rows.
            above_zero = full[floor_ref & (full > 0)]
            floor = float(np.percentile(above_zero, .5)) if len(above_zero) else 0.0
            before = np.maximum(a, floor)
            offset = 0.
            if name.startswith("single:"):
                cofactor = COFACTORS[name.split(":")[1]]
            elif pooled:
                unstained = before[floor_ref, 0, 0]
                offset = float(np.median(unstained))
                cofactor = float(1.4826 * np.median(np.abs(unstained - offset)) + 1e-6)
            else:
                cofactor = max(float(np.percentile(before[ref, 0, 0], 10)), 1e-6)
            z = np.arcsinh((before - offset) / cofactor)
            mean = float(z[ref, 0, 0].mean())
            scale = float(z[ref, 0, 0].std() + 1e-6)
            z = (z - mean) / scale
            stats.append(dict(target=name, batch=b, step="v3", n=int(ref.sum()), floor=floor,
                              offset=offset, cofactor=cofactor, center=mean, scale=scale))
            slides = np.unique(slide[selected])
            if (pooled or name == "autofl") and len(slides) > 1:
                for s in slides:
                    on_slide = selected & (slide == s)
                    cal = on_slide & fit
                    if cal.sum() < 2:
                        raise ValueError(f"Insufficient clean split-0 reference for {name} slide {s}")
                    q1, median, q3 = np.percentile(z[cal, 0, 0], [25, 50, 75])
                    spread = max((q3 - q1) / 1.349, 1e-6)
                    z[on_slide] = (z[on_slide] - median) / spread
                    stats.append(dict(target=name, batch=b, step="v5_slide", slide=s,
                                      n=int(cal.sum()), center=median, scale=spread))
                mean = z[ref, 0, 0].mean()
                scale = max(z[ref, 0, 0].std(), 1e-6)
                z = (z - mean) / scale
                stats.append(dict(target=name, batch=b, step="v5_batch", n=int(ref.sum()),
                                  center=mean, scale=scale))
            labels[selected, :, :, j] = z[selected]
    if not np.isfinite(labels).all():
        raise ValueError("Nonfinite normalized label")
    return labels, mask, stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_rows(rows):
    return hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest()


def row_file(path, n):
    rows = np.load(path, allow_pickle=False)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or (rows < 0).any() or (rows >= n).any() or len(np.unique(rows)) != len(rows)):
        raise ValueError(f"{path} must contain unique, in-range one-dimensional integer row IDs")
    return np.sort(rows.astype(np.int64))


def input_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def atomic_npz(path, **arrays):
    # A same-directory partial keeps publication atomic across scratch and output filesystems.
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_shard(path, rows):
    with np.load(path, allow_pickle=False) as shard:
        r, signal, geometry = (shard[key] for key in ("rows", "signal", "geometry"))
    if (not np.array_equal(r, rows) or signal.shape != (len(rows), 2, 3, 6)
            or signal.dtype != np.float32 or geometry.shape != (len(rows), 3)
            or geometry.dtype != np.uint16):
        raise ValueError(f"Invalid cached shard {path}")
    return signal, geometry


def load_shifts(path, target):
    shifts = pd.read_csv(path)
    required = pd.MultiIndex.from_product([target["slide_names"], reg.CHANNELS],
                                          names=["slide", "channel"])
    shifts = shifts.set_index(["slide", "channel"], verify_integrity=True).reindex(required)
    xy = shifts[["dy", "dx"]].to_numpy(dtype=float)
    if not (np.isfinite(xy).all() and (abs(xy) <= reg.MAX_LAG).all()
            and np.array_equal(xy, np.rint(xy))):
        raise ValueError("Registration requires a valid integer translation per slide and channel")
    return xy.astype(np.intp).reshape(-1, 6, 2)


def get_shading(surface, training):
    columns = lambda suffix: [f"Fluor_{c}_{suffix}" for c in reg.CHANNELS]
    shading = surface[columns("shading")].to_numpy()
    corrected = surface[columns("shading_corrected")].to_numpy()
    net = surface[columns("total_raw")].to_numpy() - surface[columns("background_lowess")].to_numpy()
    # Recover the released normalization constants from the same clean reference rows.
    x = net[training]
    gain = np.nanmedian(np.divide(corrected[training] * shading[training], x,
                                   out=np.full_like(x, np.nan), where=np.abs(x) > 1), axis=0)
    if not (np.isfinite(shading).all() and (shading > 0).all()
            and np.isfinite(gain).all() and (gain > 0).all()):
        raise ValueError("Invalid released fluorescence shading calibration")
    return gain / shading


def run(args, index, target, wanted, calibration):
    directory = args.out / "chunks"
    directory.mkdir(exist_ok=True)
    rows = np.union1d(wanted, calibration)
    panel = index.antibodies.to_numpy()
    surface = reg.read_surface(args.data,
                               [reg.gate_column(m, b) for m in (*reg.MARKERS, "autofluor")
                                for b in np.unique(target["batch"])]
                               + [f"Fluor_{c}_{suffix}" for suffix in
                                  ("shading", "shading_corrected", "total_raw", "background_lowess")
                                  for c in reg.CHANNELS], len(index))
    shading = get_shading(surface, calibration)
    shifts = load_shifts(args.registration, target)
    metadata = dict(rows=digest_rows(rows), calibration=digest_rows(calibration),
                    chunk_size=args.chunk_size,
                    code=[sha(Path(__file__)), sha(Path(reg.__file__))],
                    registration=sha(args.registration),
                    inputs=[input_identity(path) for path in
                            [args.data / key for key in (*reg.IMAGE_KEYS, "bsccm_index.parquet",
                                                        "bsccm_sm.parquet")] + [args.targets]])
    manifest = directory / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("Chunk manifest mismatch. Use a fresh output directory for changed inputs")
    else:
        partial = manifest.with_suffix(".partial")
        partial.write_text(json.dumps(metadata, indent=2) + "\n")
        partial.replace(manifest)
    signal = np.empty((len(rows), 2, 3, 6), np.float32)
    geometry = np.empty((len(rows), 3), np.uint16)
    pending = {}
    saved = 0
    for start in range(0, len(rows), args.chunk_size):
        end = min(start + args.chunk_size, len(rows))
        shard = directory / f"{start:07d}.npz"
        selected = rows[start:end]
        if shard.exists():
            try:
                signal[start:end], geometry[start:end] = load_shard(shard, selected)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pending[int(selected[0])] = (start, end, shard)
            else:
                saved += 1
        else:
            pending[int(selected[0])] = (start, end, shard)
    print(f"Extracting {len(rows):,} crops ({len(wanted):,} requested); "
          f"{saved} saved chunks, {len(pending)} pending", flush=True)
    if pending:
        reg.initialize_images(args.data, len(index))
        jobs = ((rows[start:end], shifts[target["slide"][rows[start:end]]], shading[rows[start:end]])
                for start, end, _ in pending.values())
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, (chunk_rows, chunk_signal, chunk_geometry) in enumerate(
                    pool.imap_unordered(extract_chunk, jobs, chunksize=1), 1):
                start, end, shard = pending[int(chunk_rows[0])]
                atomic_npz(shard, rows=chunk_rows, signal=chunk_signal, geometry=chunk_geometry)
                signal[start:end], geometry[start:end] = chunk_signal, chunk_geometry
                if i % 64 == 0 or i == len(pending):
                    print(f"Saved {i}/{len(pending)} new chunks", flush=True)
    good = geometry[:, 0] == 0
    fit = np.isin(rows, calibration) & good
    amplitude, spectra = unmix(rows, signal, index, target, surface, fit, good)
    labels, mask, normalization = normalize(rows, amplitude, target, fit, panel[rows], good)
    selected = np.searchsorted(rows, wanted)
    audit = {}
    if args.sample:
        audit = dict(registered_full_signal=signal[selected, 0, 0],
                     registered_full_unmixed=amplitude[selected, 0, 0])
    pd.DataFrame(spectra).to_csv(args.out / "spectra.csv", index=False)
    pd.DataFrame(normalization).to_csv(args.out / "normalization.csv", index=False)
    atomic_npz(args.out / "labels.npz", rows=wanted, Y=labels[selected], mask=mask[selected],
               geometry=geometry[selected], names=target["names"], arms=ARMS, pixels=PIXELS,
               batch=target["batch"][wanted], fov=target["fov"][wanted],
               slide=target["slide"][wanted], split=target["split"][wanted], **audit)
    print(f"Wrote {len(wanted):,} rows to labels.npz; {int(good[selected].sum()):,} valid masks", flush=True)


def stop_for_preemption(signum, _frame):
    # Unwind the worker pool and lock. Completed shards are already on disk.
    raise SystemExit(128 + signum)


def main():
    process_signal.signal(process_signal.SIGTERM, stop_for_preemption)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=reg.DATA)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=256)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--rows", type=Path, help="1-D NPY array of global row IDs")
    selection.add_argument("--all", action="store_true", help="Extract all pack rows")
    selection.add_argument("--sample", action="store_true", help="Extract requested split-2 panels")
    args = parser.parse_args()
    if args.workers <= 0 or args.chunk_size <= 0:
        parser.error("--workers and --chunk-size must be positive")
    args.targets = args.targets or args.data / reg.TARGETS
    index, target = reg.load_metadata(args.data, args.targets)
    n = len(index)
    calibration = row_file(args.calibration, n)
    if not reg.train_mask(target)[calibration].all():
        raise ValueError("Calibration rows must all be clean split-0 cells")
    if args.sample:
        wanted = np.flatnonzero((target["split"] == 2) & index.antibodies.isin(reg.GOAL_PANELS))
    elif args.rows:
        wanted = row_file(args.rows, n)
    else:
        wanted = np.arange(n)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, index, target, wanted, calibration)


if __name__ == "__main__":
    main()
