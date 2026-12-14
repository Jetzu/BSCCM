"""Origin: cc (Claude Code, 2026-12-14) - Extract Panel A fluorescence (CD45, CD3, CD4) for S-BIAD505 intact scenes 0..71.
Note: Verified via CZI XML that intact scenes 0..71 belong entirely to ArrayName A1/A2/A3 = Panel A
  (DAPI, eGFP-CD45, PE-CD3, APC-CD4). Scenes 72..499 are corrupted upstream in Experiment-800.czi.
Reads ONLY (C=1,2,3) over already-detected WBC centroids in sbiad505_pack/meta.npz (never alters lf.npy).
Outputs: /p/scratch/hai_1421/bsccm/external/sbiad505_pack/labels.npz & summary JSON update.
"""
import json
import os
import numpy as np
from pylibCZIrw import czi as pyczi


def main():
    w = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    czi_p = os.path.join(w, "external", "sbiad505", "human_wbc_microscopy", "Experiment-800.czi")
    pack_dir = os.path.join(w, "external", "sbiad505_pack")
    meta = np.load(os.path.join(pack_dir, "meta.npz"))
    scenes = meta["scene"]
    cy = meta["cy"]
    cx = meta["cx"]
    N = len(scenes)
    assert N == 12950

    raw_sig = np.zeros((N, 4), dtype=np.float32)  # DAPI, CD45, CD3, CD4 mean intensity in r<=14px minus local bg
    bg_sig = np.zeros((N, 4), dtype=np.float32)

    yy, xx = np.ogrid[-32:32, -32:32]
    rr = np.sqrt(yy * yy + xx * xx)
    cell_mask = rr <= 14.0
    ring_mask = (rr >= 24.0) & (rr <= 31.0)

    order = np.argsort(scenes)
    with pyczi.open_czi(czi_p) as doc:
        for si in np.unique(scenes):
            roi = doc.scenes_bounding_rectangle[int(si)]
            r = (roi.x, roi.y, roi.w, roi.h)
            planes = [doc.read(plane={"C": c, "Z": 1}, scene=int(si), roi=r)[..., 0].astype(np.float32) for c in range(4)]
            idx_s = np.flatnonzero(scenes == si)
            for idx in idx_s:
                y0, x0 = int(cy[idx]), int(cx[idx])
                y1, y2 = max(0, y0 - 32), min(roi.h, y0 + 32)
                x1, x2 = max(0, x0 - 32), min(roi.w, x0 + 32)
                cm = cell_mask[(32 - (y0 - y1)):(32 + (y2 - y0)), (32 - (x0 - x1)):(32 + (x2 - x0))]
                rm = ring_mask[(32 - (y0 - y1)):(32 + (y2 - y0)), (32 - (x0 - x1)):(32 + (x2 - x0))]
                for c in range(4):
                    patch = planes[c][y1:y2, x1:x2]
                    bg = float(np.median(patch[rm]))
                    fg = float(np.mean(patch[cm])) - bg
                    raw_sig[idx, c] = fg
                    bg_sig[idx, c] = bg

    # Robust asinh transform using per-channel positive MAD on negative/background-centered distribution
    y_norm = np.zeros((N, 3), dtype=np.float32)  # CD45, CD3, CD4
    ch_names = ["CD45", "CD3", "CD4"]
    stats = {}
    for k, ch in enumerate(ch_names):
        v = raw_sig[:, k + 1]
        med = float(np.median(v))
        low = v[v <= med]
        mad = max(1.4826 * float(np.median(np.abs(low - med))) if len(low) > 10 else float(np.std(v)), 1.0)
        z = np.arcsinh((v - med) / (2.0 * mad))
        y_norm[:, k] = (z - z.mean()) / max(float(z.std()), 1e-6)
        stats[ch] = dict(med=med, mad=mad, p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)))

    np.savez(
        os.path.join(pack_dir, "labels.npz"),
        Y=y_norm,
        raw_net=raw_sig,
        bg_med=bg_sig,
        names=np.array(ch_names),
        scene=scenes,
        panel=np.array(["A"] * N),
    )
    print("Saved sbiad505_pack/labels.npz:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
