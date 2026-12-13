"""Origin: cc (Claude Code, 2026-12-13) - Pack Guck OSF 3zkvw RT-DC brightfield 7-lineage WBC dataset.
Purpose: Extract all labeled WBCs from /p/scratch/hai_1421/bsccm/external/guck_3zkvw/{train_data,test_data}.zip using
ONLY pure brightfield `image`, `image_bg`, and object coordinates (`pos_x`, `pos_y`, `imaging:pixel size`), strictly
EXCLUDING all fluorescence channels (`fl1_*`, `fl2_*`, `fl3_*`). Subtracts per-event background `image_bg` via
log-ratio `log(clip(crop / max(bg_crop, 1.0), 0.1, 10.0))` in 64x64 cell-centered crops, computes `[BF_log, dBF_dx, dBF_dy]`
as `(N, 3, 64, 64)` float16, aligns labels to `{0:T, 1:B, 2:NK, 3:Mono, 4:Neutro, 5:Baso, 6:Eosinophil}`, and saves
/p/scratch/hai_1421/bsccm/external/guck_3zkvw_pack/{imgs.npy, labels.npy, split.npy, donor_ids.npy, pack.json}.
"""
import io
import json
import os
import zipfile
from collections import defaultdict
import h5py
import hdf5plugin  # noqa: F401 - registers HDF5 Zstd/LZ4 filters
import numpy as np

BASE = "/p/scratch/hai_1421/bsccm/external/guck_3zkvw"
OUT = "/p/scratch/hai_1421/bsccm/external/guck_3zkvw_pack"
LABEL_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC", "Eosinophil"]
WBC_GROUPS = ("ml_score_g1b", "ml_score_g1e", "ml_score_g1m", "ml_score_g1n", "ml_score_l10")


def _infer_label(path: str):
    low = path.lower()
    if "/ml_score_g1b/" in low:
        return 5, "ml_score_g1b"
    if "/ml_score_g1e/" in low:
        return 6, "ml_score_g1e"
    if "/ml_score_g1m/" in low:
        return 3, "ml_score_g1m"
    if "/ml_score_g1n/" in low:
        return 4, "ml_score_g1n"
    if "_ml_score_l10" in low or "/ml_score_l10/" in low:
        if "tcell" in low:
            return 0, "ml_score_l10"
        if "bcell" in low:
            return 1, "ml_score_l10"
        if "nkcell" in low or "_nk" in low:
            return 2, "ml_score_l10"
    return None, None


def _session_name(path: str) -> str:
    parts = path.split("/")
    # Use leaf parent directory (e.g. 20230223_05_Baso or GLCA_xxx) so donor/day sessions stay distinct
    return parts[-2] if len(parts) >= 2 else parts[0]


def _pack_file(h5: h5py.File, expected_ml_key: str) -> np.ndarray:
    ev = h5["events"]
    if expected_ml_key in ev:
        keep_mask = np.asarray(ev[expected_ml_key][:]) > 0.5
    else:
        keep_mask = np.ones(ev["image"].shape[0], dtype=bool)
    idx = np.flatnonzero(keep_mask)
    if idx.size == 0:
        return np.zeros((0, 3, 64, 64), dtype=np.float16)

    imgs = np.asarray(ev["image"][idx], dtype=np.float32)
    bgs = np.asarray(ev["image_bg"][idx], dtype=np.float32) if "image_bg" in ev else np.full_like(imgs, 128.0)
    H, W = imgs.shape[1], imgs.shape[2]
    px_size = float(h5.attrs.get("imaging:pixel size", 0.34))
    if "pos_x" in ev and "pos_y" in ev:
        cx = np.rint(np.asarray(ev["pos_x"][idx], dtype=np.float32) / px_size).astype(np.int32)
        cy = np.rint(np.asarray(ev["pos_y"][idx], dtype=np.float32) / px_size).astype(np.int32)
    else:
        cx = np.full(len(idx), W // 2, dtype=np.int32)
        cy = np.full(len(idx), H // 2, dtype=np.int32)

    cx = np.clip(cx, 32, W - 32)
    cy = np.clip(cy, 32, H - 32)

    out = np.empty((len(idx), 3, 64, 64), dtype=np.float32)
    for i in range(len(idx)):
        x0, y0 = int(cx[i]) - 32, int(cy[i]) - 32
        cr = imgs[i, y0 : y0 + 64, x0 : x0 + 64]
        bg = np.maximum(bgs[i, y0 : y0 + 64, x0 : x0 + 64], 1.0)
        bf_log = np.log(np.clip(cr / bg, 0.1, 10.0))
        dx = np.zeros_like(bf_log)
        dy = np.zeros_like(bf_log)
        dx[:, 1:-1] = 0.5 * (bf_log[:, 2:] - bf_log[:, :-2])
        dy[1:-1, :] = 0.5 * (bf_log[2:, :] - bf_log[:-2, :])
        out[i, 0] = bf_log
        out[i, 1] = dx
        out[i, 2] = dy
    return out.astype(np.float16)


def main():
    os.makedirs(OUT, exist_ok=True)
    imgs_list, labels_list, split_list, sess_names = [], [], [], []
    sess_to_id = {}
    sess_ids_list = []
    counts = defaultdict(lambda: defaultdict(int))

    for split_id, zname in [(0, "train_data.zip"), (1, "test_data.zip")]:
        zpath = os.path.join(BASE, zname)
        with zipfile.ZipFile(zpath, "r") as zf:
            files = sorted(n for n in zf.namelist() if n.endswith(".rtdc") and any(g in n for g in WBC_GROUPS))
            for fn in files:
                lbl, ml_key = _infer_label(fn)
                if lbl is None:
                    continue
                with h5py.File(io.BytesIO(zf.read(fn)), "r") as h5:
                    arr = _pack_file(h5, ml_key)
                m = arr.shape[0]
                if m == 0:
                    continue
                sname = _session_name(fn)
                if sname not in sess_to_id:
                    sess_to_id[sname] = len(sess_names)
                    sess_names.append(sname)
                sid = sess_to_id[sname]
                imgs_list.append(arr)
                labels_list.append(np.full(m, lbl, dtype=np.int64))
                split_list.append(np.full(m, split_id, dtype=np.int32))
                sess_ids_list.append(np.full(m, sid, dtype=np.int32))
                counts[f"split{split_id}"][LABEL_NAMES[lbl]] += m

    imgs = np.concatenate(imgs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    split = np.concatenate(split_list, axis=0)
    donor_ids = np.concatenate(sess_ids_list, axis=0)
    assert np.isfinite(imgs).all(), "Non-finite values found in Guck packed images"

    tr = split == 0
    rs = np.sort(np.random.default_rng(0).choice(np.flatnonzero(tr), min(int(tr.sum()), 5000), replace=False))
    cen = imgs[rs, :, 12:52, 12:52].astype(np.float32)
    chan_scale = [float(max(np.std(cen[:, c]), 1e-3)) for c in range(3)]

    np.save(os.path.join(OUT, "imgs.npy"), imgs)
    np.save(os.path.join(OUT, "labels.npy"), labels)
    np.save(os.path.join(OUT, "split.npy"), split)
    np.save(os.path.join(OUT, "donor_ids.npy"), donor_ids)
    meta = {
        "N": int(len(imgs)),
        "N_train": int((split == 0).sum()),
        "N_test": int((split == 1).sum()),
        "shape": list(imgs.shape),
        "dtype": "float16",
        "channels": ["BF log(image/image_bg)", "d(BF_log)/dx", "d(BF_log)/dy"],
        "excluded_channels": ["fl1_*, fl2_*, fl3_* fluorescence channels (strictly never read)"],
        "label_names": LABEL_NAMES,
        "sessions": sess_names,
        "counts_by_split": {k: dict(v) for k, v in counts.items()},
        "chan_scale": chan_scale,
    }
    with open(os.path.join(OUT, "pack.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Packed Guck 3zkvw: N={meta['N']} (train={meta['N_train']}, test={meta['N_test']}), sessions={len(sess_names)}, chan_scale={[round(x, 4) for x in chan_scale]}")
    print("Counts by split:", meta["counts_by_split"])


if __name__ == "__main__":
    main()
