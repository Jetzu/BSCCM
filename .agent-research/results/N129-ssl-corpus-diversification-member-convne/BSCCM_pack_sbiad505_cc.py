"""Origin: cc (Claude Code, 2026-12-09) - N129 S-BIAD505 WBC LF cropper.
Purpose: Segment nucleated WBCs in intact scenes (0..71; upstream Experiment-800.czi has invalid subblock
magic past byte 4.15 GB despite valid EBI MD5) using DAPI (C=0, Z=1, Otsu + area filter), and save ONLY
the 3 pure transmitted-light LF channels (C=4 Bright, C=5 Oblique, C=6 PGC at Z=1) as 128x128 float16 crops
to /p/scratch/hai_1421/bsccm/external/sbiad505_pack/{lf.npy, meta.npz, pack.json}.
"""
import argparse, json, os
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from pylibCZIrw import czi as pyczi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    wdef = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
    ap.add_argument('--czi', default=wdef + '/external/sbiad505/human_wbc_microscopy/Experiment-800.czi')
    ap.add_argument('--out', default=wdef + '/external/sbiad505_pack')
    ap.add_argument('--max-scenes', type=int, default=500)
    a = ap.parse_args()

    crops, meta_rows = [], []
    n_ok, n_fail = 0, 0
    with pyczi.open_czi(a.czi) as doc:
        n_total = min(a.max_scenes, len(doc.scenes_bounding_rectangle))
        for si in range(n_total):
            roi = doc.scenes_bounding_rectangle[si]
            r = (roi.x, roi.y, roi.w, roi.h)
            try:
                dapi = doc.read(plane={'C': 0, 'Z': 1}, scene=si, roi=r)[..., 0].astype(np.float32)
                bf   = doc.read(plane={'C': 4, 'Z': 1}, scene=si, roi=r)[..., 0].astype(np.float32)
                obl  = doc.read(plane={'C': 5, 'Z': 1}, scene=si, roi=r)[..., 0].astype(np.float32)
                pgc  = doc.read(plane={'C': 6, 'Z': 1}, scene=si, roi=r)[..., 0].astype(np.float32)
            except Exception as e:
                n_fail += 1
                if n_fail == 1:
                    print(f'first unreadable scene {si}: {e}', flush=True)
                continue
            n_ok += 1
            # Per-FOV background normalization of the 3 pure LF channels
            bf_med = max(float(np.median(bf)), 1.0)
            lf0 = np.log(np.clip(bf / bf_med, 1e-2, None))
            obl_med = float(np.median(obl)); obl_mad = max(1.4826 * float(np.median(np.abs(obl - obl_med))), 1.0)
            lf1 = np.arcsinh((obl - obl_med) / obl_mad)
            pgc_med = float(np.median(pgc)); pgc_mad = max(1.4826 * float(np.median(np.abs(pgc - pgc_med))), 1.0)
            lf2 = np.arcsinh((pgc - pgc_med) / pgc_mad)
            lf = np.stack([lf0, lf1, lf2], axis=0).astype(np.float16)

            thr = threshold_otsu(dapi)
            bw = ndi.binary_opening(ndi.binary_fill_holes(dapi > thr), iterations=2)
            lab, _ = ndi.label(bw)
            for prop in regionprops(lab):
                if not (150 <= prop.area <= 8000):
                    continue
                cy, cx = int(round(prop.centroid[0])), int(round(prop.centroid[1]))
                if cy < 64 or cy >= roi.h - 64 or cx < 64 or cx >= roi.w - 64:
                    continue
                crops.append(lf[:, cy - 64:cy + 64, cx - 64:cx + 64].copy())
                meta_rows.append((si, cy, cx, int(prop.area)))
            if n_ok % 20 == 0:
                print(f'scene {si}: ok={n_ok} total_cells={len(crops)}', flush=True)

    N = len(crops)
    if N == 0:
        raise SystemExit('no WBC crops extracted')
    os.makedirs(a.out, exist_ok=True)
    arr = np.stack(crops, axis=0)   # (N, 3, 128, 128) fp16
    rs = np.sort(np.random.default_rng(0).choice(N, min(N, 5000), replace=False))
    cen = arr[rs, :, 32:96, 32:96].astype(np.float32)
    chan_scale = np.array([max(float(np.std(cen[:, c])), 1e-3) for c in range(3)], dtype=np.float32)
    np.save(os.path.join(a.out, 'lf.npy'), arr)
    m = np.asarray(meta_rows, dtype=np.int32)
    np.savez(os.path.join(a.out, 'meta.npz'), scene=m[:, 0], cy=m[:, 1], cx=m[:, 2], area=m[:, 3], chan_scale=chan_scale)
    json.dump(dict(
        N=int(N), intact_scenes=int(n_ok), unreadable_scenes=int(n_fail),
        lf_channels=['Bright (log-ratio)', 'Oblique (asinh)', 'PGC (asinh)'],
        excluded_channels='DAPI/EGFP/RPe/APC (DAPI used for centroid detection only, never saved)',
        pixel_size_um=0.1656, chan_scale=chan_scale.tolist(),
    ), open(os.path.join(a.out, 'pack.json'), 'w'), indent=1)
    print(f'done: N={N} from {n_ok} intact scenes ({n_fail} unreadable); chan_scale={chan_scale.tolist()}', flush=True)


if __name__ == '__main__':
    main()
