"""Origin: cc (Claude Code, 2026-12-13) - N146 external multi-donor lineage pack supervision.
Purpose: Load packed pure label-free external WBC datasets (`bbbc045_pack` 13 donors ImageStream, `guck_3zkvw_pack`
RT-DC 100 sessions split==0 only) alongside BSCCM single-draw training, map each pack through a dedicated 3-channel
ConvNeXt patchify stem (`bsccm.decomp.convnext_ifc_stem`) into the shared encoder trunk and 6-lineage head (`model['lin']`),
and compute class-masked cross-entropy (`masked_ext_lineage_ce`) so unmeasured classes (e.g. NK/Baso in BBBC045)
receive exact zero gradient.
"""
from __future__ import annotations

import json
import os
import numpy as np
import torch
from torch.nn import functional as F

BSCCM_LIN_NAMES = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]

PACK_SPECS = {
    "bbbc045": {
        "subdir": "bbbc045_pack",
        # BBBC045 measures T(0), B(1), Mono(3), Neutro(4); excludes Eosinophil(6) & leaves NK(2), Baso(5) masked
        "active_cols": (0, 1, 3, 4),
        "use_split": False,
    },
    "guck": {
        "subdir": "guck_3zkvw_pack",
        # Guck OSF 3zkvw train split==0 covers all 6 BSCCM lineages (Eosinophil 6 excluded)
        "active_cols": (0, 1, 2, 3, 4, 5),
        "use_split": True,
    },
    "lymphomnist": {
        "subdir": "lymphomnist_pack",
        # LymphoMNIST brightfield B/T4/T8 lymphocytes mapped to T(0) vs B(1); official train(0)/test(1) split
        "active_cols": (0, 1),
        "use_split": True,
    },
    "dryad_tb": {
        "subdir": "dryad_synapse_pack",
        # Dryad 10.5061/dryad.ht76hdrk7 ImageStreamX brightfield human T_cell(0) & B_cell(1) singlets
        "active_cols": (0, 1),
        "use_split": True,
    },
}


class ExtLineagePack:
    """In-memory or mmap-backed pure label-free external WBC classification source with class-balanced sampling."""

    def __init__(
        self,
        name: str,
        work_dir: str | None = None,
        exclude_donors: list[str] | tuple[str, ...] | None = None,
        only_donors: list[str] | tuple[str, ...] | None = None,
        eval_split: bool = False,
    ):
        if name not in PACK_SPECS:
            raise ValueError(f"Unknown external lineage pack {name!r}; expected one of {tuple(PACK_SPECS)}")
        if exclude_donors and only_donors:
            raise ValueError("exclude_donors and only_donors are mutually exclusive")
        spec = PACK_SPECS[name]
        wdir = work_dir or os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
        root = os.path.join(wdir, "external", spec["subdir"])
        with open(os.path.join(root, "pack.json"), "r") as f:
            meta = json.load(f)

        labels_all = np.load(os.path.join(root, "labels.npy"))
        keep = np.isin(labels_all, spec["active_cols"])
        if spec["use_split"]:
            split_all = np.load(os.path.join(root, "split.npy"))
            keep &= split_all == (1 if eval_split else 0)

        self.donor_names_used: list[str] = []
        self.excluded_donors: list[str] = sorted({d.strip() for d in (exclude_donors or []) if d.strip()})
        only_clean = sorted({d.strip() for d in (only_donors or []) if d.strip()})
        donor_names_arr = None
        if self.excluded_donors or only_clean or "donor_names" in meta:
            donor_path = os.path.join(root, "donor_ids.npy")
            if os.path.exists(donor_path):
                donor_ids = np.load(donor_path)
                names_key = "donor_names" if "donor_names" in meta else ("sessions" if "sessions" in meta else None)
                if names_key is not None:
                    names_list = [str(x) for x in meta[names_key]]
                    known = set(names_list)
                    req = set(self.excluded_donors) | set(only_clean)
                    if req - known:
                        raise ValueError(f"Pack {name!r} unknown donors {sorted(req - known)}; known={sorted(known)}")
                    donor_names_arr = np.asarray(names_list, dtype=object)[donor_ids]
                    if self.excluded_donors:
                        keep &= ~np.isin(donor_names_arr, self.excluded_donors)
                    if only_clean:
                        keep &= np.isin(donor_names_arr, only_clean)
        elif (self.excluded_donors or only_clean):
            raise ValueError(f"Pack {name!r} cannot filter donors without donor_ids.npy")

        self.name = name
        self.eval_split = bool(eval_split)
        self.active_cols = tuple(spec["active_cols"])
        self.rows = np.flatnonzero(keep)
        if len(self.rows) == 0:
            raise ValueError(f"Pack {name!r} has 0 rows after filtering")
        self.labels = labels_all[self.rows].astype(np.int64)
        if donor_names_arr is not None:
            self.donor_names_used = sorted(set(str(x) for x in donor_names_arr[self.rows].tolist()))
            if self.excluded_donors and (set(self.donor_names_used) & set(self.excluded_donors)):
                raise AssertionError(f"Pack {name!r} donor leakage detected")
        self.imgs = np.load(os.path.join(root, "imgs.npy"), mmap_mode="r")
        self.chan_scale = torch.tensor(meta["chan_scale"], dtype=torch.float32).view(1, 3, 1, 1)

        self.by_class = {c: np.flatnonzero(self.labels == c) for c in self.active_cols}
        for c, idx in self.by_class.items():
            if len(idx) == 0 and not eval_split and not only_clean:
                raise ValueError(f"Pack {name!r} has 0 rows for active class {c}")
        self.class_counts = {BSCCM_LIN_NAMES[c]: int(len(idx)) for c, idx in self.by_class.items()}

    def iter_eval_batches(self, bs: int):
        """Yield sequential `(x_raw_fp32, y_bsccm_int64, row_idx_np)` batches over `self.rows`."""
        for start in range(0, len(self.rows), int(bs)):
            end = min(start + int(bs), len(self.rows))
            rows_b = self.rows[start:end]
            y_b = self.labels[start:end]
            x_np = np.array(self.imgs[rows_b], dtype=np.float32)
            yield torch.from_numpy(x_np), torch.from_numpy(y_b), rows_b

    def sample_batch(self, bs: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a class-balanced batch `(x_raw_fp32, y_bsccm_int64)` using private numpy RNG."""
        k = len(self.active_cols)
        per = bs // k
        rem = bs % k
        picks = []
        y_list = []
        order = rng.permutation(k)
        for rank, ci in enumerate(order):
            c = self.active_cols[ci]
            pool = self.by_class[c]
            n_take = per + (1 if rank < rem else 0)
            sel_local = rng.choice(pool, size=n_take, replace=len(pool) < n_take)
            picks.append(self.rows[sel_local])
            y_list.append(np.full(n_take, c, dtype=np.int64))
        row_idx = np.concatenate(picks)
        y_np = np.concatenate(y_list)
        perm = rng.permutation(len(row_idx))
        x_np = np.array(self.imgs[row_idx[perm]], dtype=np.float32)
        return torch.from_numpy(x_np), torch.from_numpy(y_np[perm])


def prep_and_augment(
    x_raw: torch.Tensor,
    chan_scale_dev: torch.Tensor,
    aug_gen: torch.Generator,
    train: bool = True,
    target_size: int = 128,
) -> torch.Tensor:
    """Scale by pack per-channel SD, resize bilinearly to 128x128, and apply D4 + brightness jitter."""
    x = x_raw.float() / chan_scale_dev
    if x.shape[-2] != target_size or x.shape[-1] != target_size:
        x = F.interpolate(x, size=(target_size, target_size), mode="bilinear", align_corners=False)
    if train:
        n = x.shape[0]
        rots = torch.randint(0, 4, (n,), generator=aug_gen)
        flips = torch.randint(0, 2, (n,), generator=aug_gen)
        gains = torch.empty((n, 1, 1, 1), dtype=torch.float32).uniform_(0.9, 1.1, generator=aug_gen).to(x.device)
        codes = (rots + 4 * flips).to(x.device)
        out = torch.empty_like(x)
        for code in range(8):
            sel = codes == code
            if sel.any():
                part = torch.rot90(x[sel], code % 4, (-2, -1))
                out[sel] = part.flip(-1) if code >= 4 else part
        x = out * gains
    return x


def masked_ext_lineage_ce(
    logits_6: torch.Tensor,
    y_bsccm: torch.Tensor,
    active_cols: tuple[int, ...],
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy strictly over `logits_6[:, active_cols]` on `y_bsccm >= 0`, yielding zero gradient on inactive logits."""
    valid = y_bsccm >= 0
    if not bool(valid.any().item()):
        return logits_6.sum() * 0.0
    sub = logits_6[valid][:, active_cols]
    yv = y_bsccm[valid]
    lut = torch.full((6,), -1, dtype=torch.long, device=y_bsccm.device)
    for local_idx, col in enumerate(active_cols):
        lut[col] = local_idx
    local_y = lut[yv]
    if (local_y < 0).any():
        raise ValueError("y_bsccm contains class outside active_cols")
    w = None
    if class_weights is not None:
        w = class_weights.to(device=sub.device, dtype=sub.dtype)
    return F.cross_entropy(sub, local_y, weight=w)
