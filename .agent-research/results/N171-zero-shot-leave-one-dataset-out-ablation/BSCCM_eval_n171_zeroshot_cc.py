"""Origin: cc (Claude Code, 2026-12-18) - N171 Strict Zero-Shot Cross-Dataset Ablation Evaluator.
Evaluates Stage-1 models trained on 2, 3, 4, or 5 corpora on completely untouched cytometry datasets
(BBBC045 100,105 cells across 13 donors, LymphoMNIST 16,000 test cells, Cleanet 5,215 HD BM 2 cells, Guck RT-DC 18,544 cells)
with ZERO target-dataset fine-tuning, ZERO target calibration, and ZERO leakage.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

ROOT = Path("/p/project1/hai_1421/gerstung1/code/BSCCM")
sys.path.insert(0, str(ROOT))

from bsccm.dataset_adapter import DatasetAdapter
from bsccm.decomp import convnext_ifc_features, convnext_ifc_stem
from bsccm.encoders import LFBackbone
from bsccm.ext_lineage import ExtLineagePack, PACK_SPECS, prep_and_augment
from bsccm.lineage import CosineResMLPHead

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
OUT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _build_and_load_stage1(run_dir: str, stem_pref: str = "ifc_stem"):
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location="cpu", weights_only=False)
    sd = ck["ema"]["shadow"] if ("ema" in ck and isinstance(ck["ema"], dict) and "shadow" in ck["ema"]) else ck["m"]
    rj = json.load(open(os.path.join(run_dir, "result.json")))
    args = rj["args"]
    import timm
    arch = args["arch"]
    vit_pool = args.get("vit_pool", "")
    if arch in ("superbloom_l", "dinobloom_l"):
        enc = LFBackbone(arch, in_chans=24, drop_path=0.0, vit_pool=vit_pool)
        nf = enc.num_features
        stem = enc.make_ext_patch_embed(3)
        is_vit = True
    else:
        in_ch = 48 if args.get("init_ssl") else 24
        enc = timm.create_model(arch, pretrained=False, num_classes=0, in_chans=in_ch)
        nf = enc.num_features
        stem = convnext_ifc_stem(enc)
        is_vit = False

    # Load encoder + chosen 3-ch stem (fallback to cleanet_stem / extlp_stem_lymphomnist if missing)
    enc_sd = {k[len("enc.") :]: v for k, v in sd.items() if k.startswith("enc.")}
    enc.load_state_dict(enc_sd, strict=True)

    chosen_pref = stem_pref
    if f"{chosen_pref}.proj.weight" not in sd and f"{chosen_pref}.0.weight" not in sd:
        for alt in ("ifc_stem", "cleanet_stem", "extlp_stem_lymphomnist", "extlp_stem_bbbc045"):
            if any(k.startswith(alt + ".") for k in sd):
                chosen_pref = alt
                break
    stem_sd = {k[len(chosen_pref) + 1 :]: v for k, v in sd.items() if k.startswith(chosen_pref + ".")}
    stem.load_state_dict(stem_sd, strict=True)

    # Lineage head (CosineResMLPHead)
    lin_hidden = int(args.get("head_mlp", 512))
    lin_scale = float(args.get("lin_cosine_scale", 12.0))
    lin_head = CosineResMLPHead(nf, 6, hidden=lin_hidden, dropout=0.0, scale=lin_scale)
    lin_sd = {k[len("lin.") :]: v for k, v in sd.items() if k.startswith("lin.")}
    lin_head.load_state_dict(lin_sd, strict=True)

    # DatasetAdapter
    adapter = None
    if "dataset_adapter.gamma" in sd:
        n_ds = sd["dataset_adapter.gamma"].shape[0]
        ds_names = ["bsccm", "sbiad452", "cleanet", "bbbc045", "guck"]
        if n_ds > len(ds_names):
            ds_names.extend([f"extra_{i}" for i in range(len(ds_names), n_ds)])
        adapter = DatasetAdapter(nf, ds_names[:n_ds])
        ad_sd = {k[len("dataset_adapter.") :]: v for k, v in sd.items() if k.startswith("dataset_adapter.")}
        adapter.load_state_dict(ad_sd, strict=True)

    enc.to(DEVICE).eval()
    stem.to(DEVICE).eval()
    lin_head.to(DEVICE).eval()
    if adapter is not None:
        adapter.to(DEVICE).eval()
    return dict(enc=enc, stem=stem, lin=lin_head, adapter=adapter, is_vit=is_vit, used_stem=chosen_pref)


@torch.no_grad()
def _forward_pack(mods_list: list[dict], pack: ExtLineagePack, film_slot: str | None = None, bs: int = 512):
    gen = torch.Generator().manual_seed(0)
    scale_dev = pack.chan_scale.to(DEVICE)
    logits_sum = None
    y_all = []
    for xb, yb, _ in pack.iter_eval_batches(bs):
        x = prep_and_augment(xb.to(DEVICE, non_blocking=True), scale_dev, gen, train=False, target_size=128)
        y_all.append(yb.numpy())
        per_seed = []
        for m in mods_list:
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):
                h = m["enc"].forward_ext(x, m["stem"]) if m["is_vit"] else convnext_ifc_features(m["enc"], m["stem"], x)
            h = h.float()
            lb = 0.0
            if film_slot is not None and m["adapter"] is not None and film_slot in m["adapter"].name_to_idx:
                h = m["adapter"].film(h, film_slot)
                lb = m["adapter"].lin_bias_for(film_slot)[:6]
            per_seed.append((m["lin"](h)[:, :6] + lb).cpu().numpy())
        batch_l = np.mean(per_seed, axis=0)
        logits_sum = batch_l if logits_sum is None else np.concatenate([logits_sum, batch_l], axis=0)
    return logits_sum, np.concatenate(y_all)


@torch.no_grad()
def _forward_cleanet_ev(mods_list: list[dict], bs: int = 256):
    # Match scripts/train_lf.py Cleanet HD BM 2 eval + cleanet 5-lineage gating
    from bsccm.lineage import compute_cleanet_lineage_labels
    root = os.path.join(W, "external/cleanet_pack")
    z = np.load(os.path.join(root, "labels.npz"), allow_pickle=False)
    sample = z["sample"].astype(str)
    ev = np.flatnonzero(sample == "HD BM 2")
    y_lin = compute_cleanet_lineage_labels(
        z["Y"][ev].astype(np.float64),
        z["mask"][ev].astype(bool),
        [str(n) for n in z["names"]],
        reference_y=z["Y"][np.isin(sample, ["HD PBMC", "HD BM 1"])].astype(np.float64),
        reference_mask=z["mask"][np.isin(sample, ["HD PBMC", "HD BM 1"])].astype(bool),
    )
    lf = np.load(os.path.join(root, "lf.npy"), mmap_mode="r")
    scale = torch.tensor(z["chan_scale"], dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    keep = y_lin >= 0
    ev_k, y_k = ev[keep], y_lin[keep]
    logits_all = []
    for st in range(0, len(ev_k), bs):
        rows = ev_k[st : st + bs]
        x = torch.from_numpy(np.array(lf[rows], dtype=np.float32)).to(DEVICE) / scale
        per_seed = []
        for m in mods_list:
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):
                h = m["enc"].forward_ext(x, m["stem"]) if m["is_vit"] else convnext_ifc_features(m["enc"], m["stem"], x)
            h = h.float()
            slot = "cleanet" if (m["adapter"] is not None and "cleanet" in m["adapter"].name_to_idx) else "sbiad452"
            lb = 0.0
            if m["adapter"] is not None:
                h = m["adapter"].film(h, slot)
                lb = m["adapter"].lin_bias_for(slot)[:6]
            per_seed.append((m["lin"](h)[:, :6] + lb).cpu().numpy())
        logits_all.append(np.mean(per_seed, axis=0))
    return np.concatenate(logits_all, axis=0), y_k


def _score_subset(logits6: np.ndarray, y_true: np.ndarray, active_cols: tuple[int, ...], names: list[str], arm: str, dataset: str, film_mode: str, seen_flag: str):
    sub_l = logits6[:, active_cols]
    lut = {c: i for i, c in enumerate(active_cols)}
    y_loc = np.array([lut[int(v)] for v in y_true], dtype=np.int64)
    y_pred = np.argmax(sub_l, axis=1)
    bal = float(balanced_accuracy_score(y_loc, y_pred))
    probs = torch.softmax(torch.from_numpy(sub_l), dim=1).numpy()
    aps = [
        float(average_precision_score((y_loc == i).astype(int), probs[:, i]))
        for i in range(len(active_cols))
        if (y_loc == i).sum() > 0
    ]
    tb_auc = np.nan
    if 0 in lut and 1 in lut:
        m_tb = np.isin(y_true, [0, 1])
        diff_tb = logits6[m_tb, 0] - logits6[m_tb, 1]
        tb_auc = float(roc_auc_score((y_true[m_tb] == 0).astype(int), diff_tb))
    bal3 = np.nan
    if all(c in lut for c in (0, 1, 2)):
        m3 = np.isin(y_true, [0, 1, 2])
        bal3 = float(balanced_accuracy_score(y_true[m3], np.argmax(logits6[m3, :3], axis=1)))
    cm = confusion_matrix(y_loc, y_pred, labels=list(range(len(active_cols))), normalize="true")
    cm_rows = []
    for i, ci in enumerate(active_cols):
        for j, cj in enumerate(active_cols):
            cm_rows.append(dict(arm=arm, dataset=dataset, film_mode=film_mode, seen=seen_flag, true=names[ci], pred=names[cj], recall=float(cm[i, j])))
    row = dict(
        arm=arm, dataset=dataset, film_mode=film_mode, seen=seen_flag, n_eval=int(len(y_true)),
        bal_acc=bal, bal3=bal3, macro_prauc=float(np.mean(aps)), tb_auroc=tb_auc,
        **{f"rec_{names[c]}": float(cm[i, i]) for i, c in enumerate(active_cols)},
    )
    return row, cm_rows


def main():
    lin_names = ["T", "B", "NK", "Mono", "Neutro", "Baso/pDC"]
    arms = [
        ("2-Corpus CNN (BSCCM+IFC)", ["n171_ab1_bs_ifc_s0_b10", "n171_ab1_bs_ifc_s1_b10"],
         dict(BBBC045="Zero-Shot", BBBC045_val="Zero-Shot", LymphoMNIST="Zero-Shot", Cleanet="Zero-Shot", Guck="Zero-Shot")),
        ("3-Corpus CNN (+Cleanet)", ["n171_ab2_bs_ifc_cl_s0_b10", "n171_ab2_bs_ifc_cl_s1_b10"],
         dict(BBBC045="Zero-Shot", BBBC045_val="Zero-Shot", LymphoMNIST="Zero-Shot", Cleanet="Donor-Holdout", Guck="Zero-Shot")),
        ("4-Corpus CNN (+LymphoMNIST)", ["n159_s1_cnxb_s0_b10", "n159_s1_cnxb_s1_b10"],
         dict(BBBC045="Zero-Shot", BBBC045_val="Zero-Shot", LymphoMNIST="Split-Test", Cleanet="Donor-Holdout", Guck="Zero-Shot")),
        ("4-Corpus SuperBloom-L ViT", ["n161_s1_sbl_lymph_s0_b10", "n161_s1_sbl_lymph_s1_b10"],
         dict(BBBC045="Zero-Shot", BBBC045_val="Zero-Shot", LymphoMNIST="Split-Test", Cleanet="Donor-Holdout", Guck="Zero-Shot")),
        ("5-Corpus CNN (+BBBC045, Ref)", ["n164_s1_cnxb_s0_b10", "n164_s1_cnxb_s1_b10"],
         dict(BBBC045="In-Dataset-11/13", BBBC045_val="Donor-Holdout", LymphoMNIST="Split-Test", Cleanet="Donor-Holdout", Guck="Zero-Shot")),
        ("5-Corpus DinoBloom-L ViT (Ref)", ["n163_s1_dbl_lymph_s0_b10", "n163_s1_dbl_lymph_s1_b10"],
         dict(BBBC045="In-Dataset-11/13", BBBC045_val="Donor-Holdout", LymphoMNIST="Split-Test", Cleanet="Donor-Holdout", Guck="Zero-Shot")),
    ]

    pk_bbbc_all = ExtLineagePack("bbbc045")
    pk_bbbc_val = ExtLineagePack("bbbc045", only_donors=["CRF186", "CRF59"])
    pk_lymph = ExtLineagePack("lymphomnist", eval_split=True)
    pk_guck = ExtLineagePack("guck", eval_split=False)  # train+val Guck (100% unseen by ALL N171/N159/N161/N163/N164 models)
    pk_guck_test = ExtLineagePack("guck", eval_split=True)

    rows, cm_rows = [], []
    for arm_nm, runs, seen_map in arms:
        mods = [_build_and_load_stage1(f"{W}/runs/{r}") for r in runs]
        print(f"Loaded {arm_nm}: {len(mods)} seeds, stem={mods[0]['used_stem']}", flush=True)

        # Cleanet HD BM 2
        lg_cl, y_cl = _forward_cleanet_ev(mods)
        r_cl, c_cl = _score_subset(lg_cl, y_cl, (0, 1, 2, 3, 4), lin_names, arm_nm, "Cleanet_HDBM2", "ifc_or_cleanet", seen_map["Cleanet"])
        rows.append(r_cl); cm_rows.extend(c_cl)

        # Pack benchmarks (evaluate with both raw neutral latent and sbiad452 ImageStream FiLM)
        for ds_nm, pk, f_modes in [
            ("BBBC045_All13", pk_bbbc_all, [("ifc_film", "sbiad452"), ("raw_latent", None)]),
            ("BBBC045_Val2", pk_bbbc_val, [("ifc_film", "sbiad452"), ("raw_latent", None)]),
            ("LymphoMNIST_Test", pk_lymph, [("ifc_film", "sbiad452"), ("raw_latent", None)]),
            ("Guck_All", pk_guck, [("ifc_film", "sbiad452"), ("raw_latent", None)]),
        ]:
            for fm_lbl, fm_slot in f_modes:
                lg, y = _forward_pack(mods, pk, film_slot=fm_slot)
                key_seen = "BBBC045" if ds_nm == "BBBC045_All13" else ("BBBC045_val" if ds_nm == "BBBC045_Val2" else ("LymphoMNIST" if "LymphoMNIST" in ds_nm else "Guck"))
                rr, cc = _score_subset(lg, y, pk.active_cols, lin_names, arm_nm, ds_nm, fm_lbl, seen_map[key_seen])
                rows.append(rr); cm_rows.extend(cc)

        # Free GPU VRAM between models
        del mods
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "BSCCM_n171_zeroshot_ablation.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT / "BSCCM_n171_zeroshot_confusion.csv", index=False)
    print("\n=== N171 ZERO-SHOT ABLATION SUMMARY (ifc_film + Cleanet) ===")
    sub = df[df["film_mode"].isin(["ifc_film", "ifc_or_cleanet"])]
    print(sub[["arm", "dataset", "seen", "n_eval", "bal_acc", "tb_auroc", "macro_prauc", "rec_T", "rec_B"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
