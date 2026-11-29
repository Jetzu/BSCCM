"""Measure each central Wright cell on a 2x2 block-mean grid; export blinded QC."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import convex_hull_image, disk

from n101_common import DATA, DESCRIPTORS, OUT, cohort

PITCH = 2 * .0534  # micrometres on the measurement grid, native scale from audit_match.py
HIST = DATA / "pack/histology.npy"
TOUCH = np.ones((3, 3), bool)


def segment(raw):
    """Masks are pixel areas (including holes filled within individual nuclear lobes)."""
    rgb = raw.reshape(199, 2, 199, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    border = np.concatenate([rgb[:10].reshape(-1, 3), rgb[-10:].reshape(-1, 3),
                             rgb[10:-10, :10].reshape(-1, 3), rgb[10:-10, -10:].reshape(-1, 3)])
    white = np.maximum(np.median(border, axis=0), 1)
    trans = np.clip((rgb + 1) / (white + 1), .001, 1.5)
    od = -np.log(trans)
    mean_od = od.mean(axis=2)
    dark = ndi.gaussian_filter(mean_od, 1.5)
    edge = np.r_[dark[:10].ravel(), dark[-10:].ravel(), dark[:, :10].ravel(), dark[:, -10:].ravel()]
    threshold = max(.045, np.median(edge) + 6 * np.median(np.abs(edge - np.median(edge))),
                    .35 * threshold_otsu(dark))
    candidates = ndi.binary_closing(dark > threshold, disk(2), border_value=0)
    labels, _ = ndi.label(candidates, TOUCH)
    # Reject small specks and components that do not approach the central 4.3-um diameter.
    yy, xx = np.ogrid[-99:100, -99:100]
    overlap = np.bincount(labels[yy*yy + xx*xx <= 20**2], minlength=labels.max()+1)
    overlap[0] = 0
    cell = np.zeros_like(labels, dtype=bool)
    nuc = cell.copy()
    interior = cell.copy()
    metrics = [np.nan] * 4
    reason = "no_central_cell"
    if overlap.max() >= 45:
        cell = ndi.binary_fill_holes(labels == overlap.argmax())
        # Closing erodes the outermost two rows/columns, so test the effective border.
        if cell.sum() < 180:
            reason = "small_cell"
        elif cell[:3].any() or cell[-3:].any() or cell[:, :3].any() or cell[:, -3:].any():
            reason = "truncated_cell"
        else:
            # Co-absorption in red and green suppresses cyan cytoplasm and pink granules.
            # Smooth over fine puncta before thresholding, retain separated lobes.
            stain = ndi.gaussian_filter(np.minimum(od[..., 0], od[..., 1]), 2.5)
            cut = max(.13, threshold_otsu(stain[cell]))
            objects, n = ndi.label(ndi.binary_opening(cell & (stain > cut), disk(2)), TOUCH)
            sizes = np.bincount(objects.ravel(), minlength=n + 1)
            keep = sizes >= max(30, .015 * cell.sum())
            keep[0] = False
            nuc = ndi.binary_fill_holes(keep[objects]) & cell
            reason = "no_nucleus"
            if nuc.any():
                metrics[:3] = [nuc.sum() * PITCH**2, nuc.sum() / cell.sum(),
                               nuc.sum() / convex_hull_image(nuc).sum()]
                # The Gaussian is explicitly truncated at 3 px; no nuclear or exterior
                # pixels enter the high-pass response at any measured cytoplasm pixel.
                interior = ndi.binary_erosion(cell & ~nuc, np.ones((7, 7), bool))
                reason = "small_cytoplasm"
                if interior.sum() >= 30:
                    hi = mean_od - ndi.gaussian_filter(mean_od, 1., truncate=3.)
                    metrics[3] = np.mean(np.square(hi[interior]), dtype=np.float64)
                    reason = "ok"
    return trans, cell, nuc, interior, metrics, reason


def open_hist():
    global images
    images = np.load(HIST, mmap_mode="r")


def measure(row):
    _, cell, nuc, interior, metrics, reason = segment(images[row])
    return (row, *metrics, cell.sum(), nuc.sum(), interior.sum(), reason)


def montage(df, path):
    rng = np.random.default_rng(101)
    slots = np.concatenate([rng.choice(part.hist_row, min(8, len(part)), replace=False)
                            for _, part in df.groupby("batch")])
    rng.shuffle(slots)
    h = np.load(HIST, mmap_mode="r")
    canvas = Image.new("RGB", (4 * 250, ((len(slots) + 3) // 4) * 146), "white")
    draw = ImageDraw.Draw(canvas)
    for j, row in enumerate(slots):
        trans, cell, nuc, _, _, _ = segment(h[row])
        rgb = (np.clip(trans, 0, 1) * 255).astype(np.uint8)
        marked = rgb.copy()
        for mask, color in [(cell, (0, 165, 80)), (nuc, (255, 185, 0))]:
            marked[mask ^ ndi.binary_erosion(mask, TOUCH, iterations=2)] = color
        x, y = j % 4 * 250, j // 4 * 146
        for k, arr in enumerate((rgb, marked)):
            canvas.paste(Image.fromarray(arr).resize((123, 123), Image.Resampling.LANCZOS), (x+123*k, y))
        draw.text((x+4, y+124), f"{j+1:02d}", fill="black")
    canvas.save(path)
    pd.DataFrame({"slot": np.arange(1, len(slots)+1), "hist_row": slots}).to_csv(
        path.with_name("n101_montage_key.csv"), index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--scratch", type=Path, help="resume completed measurements from this directory")
    args = p.parse_args()
    df = cohort()
    if len(df) != len(np.load(HIST, mmap_mode="r")):
        raise ValueError("histology length differs from verified hist_cells mapping")
    args.out.mkdir(parents=True, exist_ok=True)
    montage(df, args.out / "n101_blinded.png")
    cols = ["hist_row", *DESCRIPTORS, "cell_px", "nucleus_px", "cyto_interior_px", "qc"]
    # Recycle workers periodically to bound RSS from the 15 GB image mmap.
    with mp.Pool(args.workers, initializer=open_hist, maxtasksperchild=8) as pool:
        if args.scratch is None:
            measurements = pd.DataFrame(pool.map(measure, df.hist_row, chunksize=16), columns=cols)
        else:
            args.scratch.mkdir(parents=True, exist_ok=True)
            tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
            parts = []
            for start in range(0, len(df), 512):
                rows = df.hist_row.iloc[start:start+512]
                shard = args.scratch / f"wright-{tag}-{HIST.stat().st_mtime_ns}-{start}.csv"
                if not shard.exists():
                    values = pool.map(measure, rows, chunksize=16)
                    tmp = shard.with_suffix(".tmp")
                    with tmp.open("w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(cols)
                        writer.writerows(values)
                    tmp.replace(shard)
                part = pd.read_csv(shard)
                if not np.array_equal(rows, part.hist_row):
                    raise ValueError(f"invalid descriptor shard {shard}")
                parts.append(part)
            measurements = pd.concat(parts, ignore_index=True)
    table = df.merge(measurements, on="hist_row", validate="one_to_one")
    table.to_csv(args.out / "n101_descriptors.csv", index=False, float_format="%.10g")
    print(table.groupby(["batch", "qc"]).size().to_string())


if __name__ == "__main__":
    main()
