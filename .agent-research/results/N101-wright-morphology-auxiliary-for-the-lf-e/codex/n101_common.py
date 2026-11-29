"""Shared Wright cohort and output conventions for N101."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd

DATA = Path("/hnvme/workspace/v181bb10-bsccm")
TARGETS = DATA / "targets_v5cx_v10.npz"
REPO = Path("/home/hpc/v181bb/v181bb10/BSCCM")
OUT = Path(__file__).resolve().parent
DESCRIPTORS = ["nucleus_area_um2", "nucleus_cell_ratio", "nuclear_solidity", "cyto_texture_energy"]
# Map cell draw to the model that excluded that draw from SSL and fine-tuning.
MODEL = {0: "n051_v10_base_b10", 1: "n051_v10_base_b01"}


def cohort():
    ids = np.load(DATA / "pack/hist_cells.npy")
    with np.load(TARGETS) as t:
        rows = t["hist_row"]
        if not (np.array_equal(np.sort(ids), np.flatnonzero(rows >= 0))
                and np.array_equal(rows[ids], np.arange(len(ids)))):
            raise ValueError("hist_cells is not the inverse of targets hist_row")
        df = pd.DataFrame(dict(G=ids, hist_row=rows[ids], batch=t["batch"][ids],
                               slide=t["slide"][ids], fov=t["fov"][ids],
                               pair_suspect=t["gs_pair_suspect"][ids]))
    if set(df.batch.unique()) != set(MODEL):
        raise ValueError("unexpected draw labels")
    return df


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
