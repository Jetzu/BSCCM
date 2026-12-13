"""Origin: cc (Claude Code, 2026-12-13) - Pack BBBC045 13-donor Amnis ImageStream WBC dataset (pure label-free only).
Purpose: Extract non-empty 55x55 cell tiles from /p/scratch/hai_1421/bsccm/external/bbbc045/Stained_Montages.zip using ONLY
  - ch5 (Brightfield)
  - ch1 (Darkfield / SSC)
while strictly EXCLUDING ch3 (fluorescence staining). Normalizes BF via log-ratio over positive tile border median and
DF/SSC via asinh over positive tile border MAD, center-pads to (N, 3, 64, 64) float16 as [BF, BF, DF] (matching ImageStream
3-channel layout), aligns lineage labels to BSCCM + Eos/Other:
  {0: T, 1: B, 2: NK (unused), 3: Mono, 4: Neutro, 5: Baso/pDC (unused), 6: Eosinophil/Other},
and writes /p/scratch/hai_1421/bsccm/external/bbbc045_pack/{imgs.npy, labels.npy, donor_ids.npy, pack.json}.
"""
import io
import json
import os
import zipfile
from collections import defaultdict
import numpy as np
import tifffile

SRC = "/p/scratch/hai_1421/bsccm/external/bbbc045/Stained_Montages.zip"
OUT = "/p/scratch/hai_1421/bsccm/external/bbbc045_pack"

# Aligned with BSCCM 6-lineage indices {0:T, 1:B, 2:NK, 3:Mono, 4:Neutro, 5:Baso/pDC} + 6:Other/Eosinophil
CLASS_MAP = {
    "T": 0,
    "B": 1,
    "monocyte": 3,
    "neutrophil": 4,
    "eosinophil": 6,
}
LABEL_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC", "Eosinophil"]


def _norm_bf_df(bf_tiles: np.ndarray, df_tiles: np.ndarray) -> np.ndarray:
    """Normalize (M, 55, 55) BF and DF tiles without touching fluorescence ch3, pad to (M, 3, 64, 64)."""
    m = bf_tiles.shape[0]
    out = np.zeros((m, 3, 64, 64), dtype=np.float32)
    pad = (64 - 55) // 2  # 4 pixels top/left, 5 bottom/right

    # Pre-slice border mask for 55x55 tiles (outer 3 px frame)
    bmask = np.zeros((55, 55), dtype=bool)
    bmask[:3, :] = True
    bmask[-3:, :] = True
    bmask[:, :3] = True
    bmask[:, -3:] = True

    for i in range(m):
        bf = bf_tiles[i].astype(np.float64)
        df = df_tiles[i].astype(np.float64)

        b_bf = bf[bmask]
        pos_bf = b_bf[b_bf > 0]
        bg_bf = float(np.median(pos_bf)) if pos_bf.size >= 10 else float(np.median(bf[bf > 0]))
        bg_bf = max(bg_bf, 1e-6)
        # Keep zero-padded sub-regions inside partial tiles near 0 after log-ratio
        bf_safe = np.where(bf > 0, bf / bg_bf, 1.0)
        n_bf = np.log(np.clip(bf_safe, 1e-2, 1e2))

        b_df = df[bmask]
        pos_df = b_df[b_df > 0]
        if pos_df.size >= 10:
            bg_df = float(np.median(pos_df))
            mad_df = max(1.4826 * float(np.median(np.abs(pos_df - bg_df))), float(np.std(pos_df)) * 0.5, 1e-5)
        else:
            nz_df = df[df > 0]
            bg_df = float(np.median(nz_df)) if nz_df.size else 0.0
            mad_df = 1e-4
        n_df = np.where(df > 0, np.arcsinh((df - bg_df) / mad_df), 0.0)

        out[i, 0, pad : pad + 55, pad : pad + 55] = n_bf
        out[i, 1, pad : pad + 55, pad : pad + 55] = n_bf
        out[i, 2, pad : pad + 55, pad : pad + 55] = n_df

    return out.astype(np.float16)


def main():
    os.makedirs(OUT, exist_ok=True)
    with zipfile.ZipFile(SRC, "r") as zf:
        ch5_files = sorted(n for n in zf.namelist() if n.endswith(".tif") and "/ch5_" in n)
        imgs_list, labels_list, donors_list = [], [], []
        donor_names = sorted({n.split("/")[1] for n in ch5_files})
        donor_to_id = {d: i for i, d in enumerate(donor_names)}
        counts = defaultdict(lambda: defaultdict(int))

        for p5 in ch5_files:
            parts = p5.split("/")
            donor, cls_name = parts[1], parts[2]
            if cls_name not in CLASS_MAP:
                continue
            p1 = p5.replace("/ch5_", "/ch1_")
            if "ch3_" in p1 or "ch3_" in p5:
                raise AssertionError("Fluorescence channel ch3 must never be read")
            bf_mont = tifffile.imread(io.BytesIO(zf.read(p5)))
            df_mont = tifffile.imread(io.BytesIO(zf.read(p1)))
            if bf_mont.shape != (1650, 1650) or df_mont.shape != (1650, 1650):
                raise ValueError(f"Unexpected montage shape: {bf_mont.shape}, {df_mont.shape}")

            bf_tiles = bf_mont.reshape(30, 55, 30, 55).swapaxes(1, 2).reshape(900, 55, 55)
            df_tiles = df_mont.reshape(30, 55, 30, 55).swapaxes(1, 2).reshape(900, 55, 55)
            keep = (bf_tiles.max(axis=(1, 2)) > 0) & np.isfinite(bf_tiles).all(axis=(1, 2)) & np.isfinite(df_tiles).all(axis=(1, 2))
            k_idx = np.flatnonzero(keep)
            if k_idx.size == 0:
                continue

            arr = _norm_bf_df(bf_tiles[k_idx], df_tiles[k_idx])
            m = arr.shape[0]
            imgs_list.append(arr)
            labels_list.append(np.full(m, CLASS_MAP[cls_name], dtype=np.int64))
            donors_list.append(np.full(m, donor_to_id[donor], dtype=np.int32))
            counts[donor][cls_name] += m

    imgs = np.concatenate(imgs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    donor_ids = np.concatenate(donors_list, axis=0)
    assert np.isfinite(imgs).all(), "Non-finite values found in packed images"

    # Compute center-crop per-channel scale on float32 sample for normalization telemetry
    rs = np.sort(np.random.default_rng(0).choice(len(imgs), min(len(imgs), 5000), replace=False))
    cen = imgs[rs, :, 12:52, 12:52].astype(np.float32)
    chan_scale = [float(max(np.std(cen[:, c]), 1e-3)) for c in range(3)]

    np.save(os.path.join(OUT, "imgs.npy"), imgs)
    np.save(os.path.join(OUT, "labels.npy"), labels)
    np.save(os.path.join(OUT, "donor_ids.npy"), donor_ids)
    meta = {
        "N": int(len(imgs)),
        "shape": list(imgs.shape),
        "dtype": "float16",
        "channels": ["ch5 Brightfield (log-ratio)", "ch5 Brightfield (log-ratio)", "ch1 Darkfield/SSC (asinh)"],
        "excluded_channels": ["ch3 fluorescence staining (strictly never read)"],
        "label_names": LABEL_NAMES,
        "class_map": CLASS_MAP,
        "donor_names": donor_names,
        "counts_by_donor": {d: dict(counts[d]) for d in donor_names},
        "counts_by_class": {LABEL_NAMES[i]: int((labels == i).sum()) for i in range(len(LABEL_NAMES))},
        "chan_scale": chan_scale,
    }
    with open(os.path.join(OUT, "pack.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Packed BBBC045: N={meta['N']}, shape={meta['shape']}, chan_scale={[round(x, 4) for x in chan_scale]}")
    print("Class counts:", meta["counts_by_class"])


if __name__ == "__main__":
    main()
