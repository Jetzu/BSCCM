"""Independent CPU controls for the grouped ridge null and the frozen LF forward pass."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from n101_common import DATA, DESCRIPTORS, MODEL
from n101_probe import LAMBDA, SEED, permutations, score_draw, summarize


def segmentation_control():
    from n101_wright import PITCH, segment
    y, x = np.ogrid[-99:100, -99:100]
    disk = x*x + y*y <= 38**2
    lobes = ((x+13)**2 + y*y <= 9**2) | ((x-13)**2 + y*y <= 9**2)
    rgb = np.full((199, 199, 3), 3000, dtype=np.uint16)
    def assess():
        return segment(rgb.repeat(2, axis=0).repeat(2, axis=1))
    assert assess()[-1] == "no_central_cell"
    rgb[disk] = [2250, 2730, 2700]
    rgb[lobes] = [930, 1080, 1900]
    _, cell, nucleus, cyto, m, qc = assess()
    assert qc == "ok" and not (nucleus & ~cell).any() and not (cyto & nucleus).any()
    assert .8 < m[0] / (lobes.sum()*PITCH**2) < 1.2 and .3 < m[2] < .9
    assert m[3] < 1e-12
    grain = ((x + y) % 2 == 0) & disk & ~lobes
    rgb[grain] = (rgb[grain]*.95).astype(rgb.dtype)
    assert assess()[4][3] > .0001
    print("PASS empty crop, separated nuclear lobes, pixel-area scale, flat and textured cytoplasm")


def probe_control():
    rng = np.random.default_rng(8)
    group = np.repeat(np.arange(35), rng.integers(1, 8, 35))
    x = rng.normal(size=(len(group), 12))
    x[:, -1] = 0  # constant feature
    y = x[:, :4].copy()
    y[:7, 3] = np.nan
    df = pd.DataFrame(y, columns=DESCRIPTORS).assign(batch=0, slide=group // 20, fov=group % 20,
                                                    hist_row=np.arange(len(x)), G=np.arange(len(x)))
    scores, folds = score_draw(df, x)
    assert len(scores) == 4 * 5 * 21 and folds.groupby(["slide", "fov"]).fold.nunique().max() == 1
    assert summarize(scores).passes.all()
    for j, name in enumerate(DESCRIPTORS):
        valid = np.isfinite(y[:, j])
        p = permutations(group[valid], np.random.default_rng(SEED))
        assert np.array_equal(group[valid][p], np.broadcast_to(group[valid], p.shape))
        for arm in (0, 1, 20):
            # Directly shuffle X, independently standardize, fit sklearn ridge, and
            # correlate on held-out fields. The implementation shuffles Y by the inverse.
            perm_x = x[valid][np.argsort(p[arm])]
            for k in range(5):
                test = folds.fold.to_numpy()[valid] == k
                scaler = StandardScaler().fit(perm_x[~test])
                model = Ridge(alpha=LAMBDA * (~test).sum()).fit(scaler.transform(perm_x[~test]), y[valid, j][~test])
                ref = np.corrcoef(y[valid, j][test], model.predict(scaler.transform(perm_x[test])))[0, 1]
                row = scores[(scores.descriptor == name) & (scores.repeat == arm) & (scores.fold == k)]
                np.testing.assert_allclose(row.r, ref, atol=1e-11)
    # Field-only structure can predict a descriptor yet contains no same-cell signal.
    field_x = rng.normal(size=(35, 12))[group]
    df[DESCRIPTORS] = field_x[:, :4]
    neg, _ = score_draw(df, field_x)
    np.testing.assert_allclose(summarize(neg).delta_r, 0, atol=1e-11)
    print("PASS grouped folds, paired signal, field-only negative, 60 explicit shuffled-X ridge fits")


def encoder_control():
    import zipfile
    from numpy.lib import format
    from bsccm.gpu_norm import GPUNorm
    from n101_extract import extract, load_encoder
    norm = GPUNorm("cpu")
    for draw, run in MODEL.items():
        path = DATA / "runs" / run / "features.npz"
        with np.load(path) as d:
            ids = d["G"][:4]
        # Stream just four reference vectors from the original N087 dump.
        with zipfile.ZipFile(path) as z, z.open("H.npy") as f:
            assert format.read_magic(f) == (1, 0)
            shape, fortran, dtype = format.read_array_header_1_0(f)
            assert shape[1] == 2048 and not fortran
            ref = np.frombuffer(f.read(4 * shape[1] * dtype.itemsize), dtype).reshape(4, -1).astype(float)
        x = extract(load_encoder(draw, "cpu"), norm, ids, "cpu", 2, 0).astype(float)
        cos = (x * ref).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(ref, axis=1))
        print(run, "CPU fp32 vs cached GPU bf16, per-cell cosines", cos)
        assert cos.min() > .999


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", action="store_true")
    args = parser.parse_args()
    segmentation_control()
    probe_control()
    if args.encoders:
        from n101_common import REPO
        sys.path.insert(0, str(REPO))
        encoder_control()
