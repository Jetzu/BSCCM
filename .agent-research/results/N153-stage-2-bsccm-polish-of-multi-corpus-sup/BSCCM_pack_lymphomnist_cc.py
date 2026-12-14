"""Origin: cc (Claude Code, 2026-12-14) - Pack LymphoMNIST (80,000 brightfield B, CD4+ T, CD8+ T images).
Purpose: Convert downloaded raw Pascal-Vincent IDX files (`TvsB.zip`) into a standardized label-free pack at
  /p/scratch/hai_1421/bsccm/external/lymphomnist_pack/{imgs.npy, labels.npy, subtypes.npy, split.npy, pack.json}
  compatible with bsccm.ext_lineage.ExtLineagePack (0=T, 1=B, active_cols=(0,1), split 0=train/1=test).
Note: Per-cell border-normalized log-ratio matching BSCCM optical preprocessing so background is ~0 and cells are negative/positive contrast.
"""
import hashlib
import json
import os
import struct
import numpy as np


def read_idx_img(p):
    with open(p, "rb") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)


def read_idx_lbl(p):
    with open(p, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8)


def main():
    w = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    raw = os.path.join(w, "external", "lymphomnist", "raw")
    out = os.path.join(w, "external", "lymphomnist_pack")
    os.makedirs(out, exist_ok=True)

    xs, ys_raw, ys_bsccm, splits = [], [], [], []
    # Raw labels: 0=B, 1=T4 (CD4+ T), 2=T8 (CD8+ T) -> BSCCM 6-lineage: 0=T, 1=B
    for sp_idx, sp_name in [(0, "train"), (1, "test")]:
        img = read_idx_img(os.path.join(raw, f"{sp_name}_images")).astype(np.float32)
        lbl = read_idx_lbl(os.path.join(raw, f"{sp_name}_labels")).astype(np.int64)
        assert len(img) == len(lbl)
        # Border median (outer 4 px ring) log-ratio normalization for illumination invariance
        border = np.concatenate([
            img[:, :4, :].reshape(len(img), -1),
            img[:, -4:, :].reshape(len(img), -1),
            img[:, 4:-4, :4].reshape(len(img), -1),
            img[:, 4:-4, -4:].reshape(len(img), -1),
        ], axis=1)
        bg = np.maximum(np.median(border, axis=1), 1.0)[:, None, None]
        bf_log = np.log(np.clip(img / bg, 1e-2, 10.0))
        # Repeat brightfield into 3 channels (matches 3-ch stem schema cleanly)
        x3 = np.repeat(bf_log[:, None, :, :], 3, axis=1).astype(np.float16)
        assert np.isfinite(x3).all(), f"non-finite values in {sp_name}"
        y_b = np.where(lbl == 0, 1, 0).astype(np.int64)  # 0=B -> 1(B), 1/2=T4/T8 -> 0(T)
        xs.append(x3)
        ys_raw.append(lbl)
        ys_bsccm.append(y_b)
        splits.append(np.full(len(lbl), sp_idx, dtype=np.int64))

    imgs = np.concatenate(xs, axis=0)
    labels = np.concatenate(ys_bsccm, axis=0)
    subtypes = np.concatenate(ys_raw, axis=0)
    split = np.concatenate(splits, axis=0)

    # Channel SD strictly on train center crop
    tr_sel = np.flatnonzero(split == 0)
    rs = np.sort(np.random.default_rng(0).choice(tr_sel, min(len(tr_sel), 10000), replace=False))
    cen = imgs[rs, :, 16:48, 16:48].astype(np.float32)
    chan_scale = [max(float(np.std(cen[:, c])), 1e-3) for c in range(3)]

    np.save(os.path.join(out, "imgs.npy"), imgs)
    np.save(os.path.join(out, "labels.npy"), labels)
    np.save(os.path.join(out, "subtypes.npy"), subtypes)
    np.save(os.path.join(out, "split.npy"), split)

    meta = dict(
        N=int(len(labels)),
        shape=list(imgs.shape),
        dtype="float16",
        channels=["Brightfield (border-median log-ratio)"] * 3,
        label_names=["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"],
        subtype_names=["B", "T4", "T8"],
        active_cols=[0, 1],
        counts_train={
            "T": int(((split == 0) & (labels == 0)).sum()),
            "B": int(((split == 0) & (labels == 1)).sum()),
            "T4": int(((split == 0) & (subtypes == 1)).sum()),
            "T8": int(((split == 0) & (subtypes == 2)).sum()),
        },
        counts_test={
            "T": int(((split == 1) & (labels == 0)).sum()),
            "B": int(((split == 1) & (labels == 1)).sum()),
            "T4": int(((split == 1) & (subtypes == 1)).sum()),
            "T8": int(((split == 1) & (subtypes == 2)).sum()),
        },
        chan_scale=chan_scale,
        zip_sha256=hashlib.sha256(open(os.path.join(w, "external", "lymphomnist", "TvsB.zip"), "rb").read()).hexdigest(),
    )
    with open(os.path.join(out, "pack.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
