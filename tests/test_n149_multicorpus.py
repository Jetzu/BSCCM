"""Origin: cc (Claude Code, 2026-12-13) - N149 strict zero-leakage and module integrity unit tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from bsccm.coexp import CleanetData, CleanetSet
from bsccm.dataset_adapter import DatasetAdapter
from bsccm.ext_lineage import ExtLineagePack, masked_ext_lineage_ce
from bsccm.lineage import ResMLPHead, apply_ifc_lineage_labels, compute_ifc_lineage_labels

W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")


def test_cleanet_split_zero_leakage():
    tr_d = "HD PBMC,HD BM 1,AML BM 1,AML BM 2,AML BM 3,AML BM 4"
    ev_d = "HD BM 2"
    cl = CleanetData(os.path.join(W, "external/cleanet_pack"), tr_d, test_donors=ev_d)
    assert len(cl.tr) > 40000
    assert len(cl.ev) == 5215
    assert np.intersect1d(cl.tr, cl.ev).size == 0
    assert set(cl.sample[cl.tr]).isdisjoint(set(cl.sample[cl.ev]))
    ds_tr = CleanetSet(cl, train=True)
    ds_ev = CleanetSet(cl, train=False)
    assert len(ds_tr) == len(cl.tr)
    assert len(ds_ev) == len(cl.ev)
    with pytest.raises(ValueError):
        CleanetData(os.path.join(W, "external/cleanet_pack"), "HD PBMC,HD BM 2", test_donors="HD BM 2")


def test_bbbc045_and_guck_split_zero_leakage():
    val_donors = ["CRF130", "CRF132"]
    pk_tr = ExtLineagePack("bbbc045", work_dir=W, exclude_donors=val_donors)
    pk_ev = ExtLineagePack("bbbc045", work_dir=W, only_donors=val_donors)
    assert np.intersect1d(pk_tr.rows, pk_ev.rows).size == 0
    assert set(pk_tr.donor_names_used).isdisjoint(set(val_donors))
    assert set(pk_ev.donor_names_used) == set(val_donors)
    assert len(pk_tr.rows) + len(pk_ev.rows) == (25210 + 4128 + 4346 + 62379)

    gk_tr = ExtLineagePack("guck", work_dir=W, eval_split=False)
    gk_ev = ExtLineagePack("guck", work_dir=W, eval_split=True)
    assert np.intersect1d(gk_tr.rows, gk_ev.rows).size == 0
    assert len(gk_ev.rows) == (68 + 648 + 304 + 180 + 10 + 247)


def test_sbiad452_donor_and_lineage_threshold_isolation():
    root = os.path.join(W, "external/sbiad452_pack")
    with np.load(os.path.join(root, "labels.npz"), allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        y = z["Y"].astype(np.float32)
        sample = z["sample"].astype(str)
    donor = np.array([s.split("_")[0] for s in sample])
    tr = np.flatnonzero(np.isin(donor, ["sample0", "sample1"]))
    ev = np.flatnonzero(donor == "sample2")
    assert np.intersect1d(tr, ev).size == 0
    y_tr, _, meta = compute_ifc_lineage_labels(y, names, tr, seed=0)
    assert (y_tr[ev] == -1).all()
    y_ev = apply_ifc_lineage_labels(y, names, ev, meta)
    assert (y_ev[tr] == -1).all()
    assert (y_ev[ev] >= 0).sum() > 20000


def test_pack_channels_fluorescence_free():
    for sub, key, bad_words in [
        ("bbbc045_pack", "channels", ("ch3", "fluorescen")),
        ("cleanet_pack", "lf_frames", ("fluorescen", "535", "600", "790")),
        ("guck_3zkvw_pack", "channels", ("fl1", "fl2", "fl3")),
        ("sbiad452_pack", "lf_channels", ("CD19", "CD3", "fluorescen")),
        ("sbiad505_pack", "lf_channels", ("DAPI", "EGFP", "APC")),
    ]:
        meta = json.load(open(os.path.join(W, "external", sub, "pack.json")))
        ch_str = " ".join(meta[key]).lower()
        for bw in bad_words:
            assert bw.lower() not in ch_str, f"Unexpected channel {bw} in {sub}: {meta[key]}"


def test_dataset_adapter_resmlp_and_masked_ce():
    ad = DatasetAdapter(16, ["bsccm", "sbiad452", "cleanet", "bbbc045", "guck"], n_lin=7)
    reg = ResMLPHead(16, 13, hidden=32)
    lin = ResMLPHead(16, 7, hidden=32)
    h = torch.randn(10, 16, requires_grad=True)
    hf = ad.film(h, "bbbc045")
    assert torch.allclose(hf, h)  # zero init identity
    _ = reg(hf)
    logits = lin(hf)[:, :6] + ad.lin_bias_for("bbbc045")[:6]
    y = torch.tensor([0, 1, 3, 4, 0, 1, 3, 4, 0, 1], dtype=torch.long)
    loss = masked_ext_lineage_ce(logits, y, (0, 1, 3, 4)) + 1e-3 * ad.l2()
    loss.backward()
    assert ad.lin_bias.grad is not None
    # Inactive lineage cols (2=NK, 5=Baso) must receive exact zero gradient
    assert torch.all(ad.lin_bias.grad[3, [2, 5]] == 0.0)
    assert torch.isfinite(loss)


def test_train_lf_cli_parses_n149_flags():
    out = subprocess.run(
        ["python3", "-I", os.path.join(REPO, "scripts/train_lf.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    for flag in ("--ext-cleanet-test-donors", "--ext-bbbc-val-donors", "--dataset-film", "--ext-anneal", "--save-ext-eval", "--init-trunk-from"):
        assert flag in out.stdout
