"""Build the provenance tables for the Helma LF-to-marker figures."""

from functools import partial
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/n139_codex")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[2] / "figures/current"))
from common import DATA as N138_DATA, DRAWS, MARKERS, ROOT, TARGETS, WORK
from common import marker_indices, result, source, table, test_rows
import make_percell
from make_setup import member_components

SEED = 139
BOOT = 1_000
FIELD_MIN = 20
RUNS = WORK / "runs"
R50 = "ResNet-50"
CYTO = "Cytoland"
SMALL, BASE, LARGE = ("ConvNeXt-S", "ConvNeXt-B", "ConvNeXt-L")
FAMILIES = (R50, CYTO, SMALL, BASE, LARGE)
VITS = ("DinoBloom-B", "DINOv3-B", "DINOv3-S")
E12, E14 = "E12", "E14-wcls0"
POOLED = ("CD3/CD19/CD56", "CD45", "CD16")
CLASSES = ("All", "Lymphocyte", "Granulocyte", "Monocyte")
KEY = ("CD19", "HLA-DR", "CD56")
CAL = ("CD16", "HLA-DR", "CD19")
MEMBERS = {
    "n048_v9_base": "R50-base", "n048_v9_zoom2": "R50-zoom",
    "comp_base": "R50-comp", "comp_z2": "R50-zc",
    "n053_cytoland": "Cyto-plain", "comp_cyto": "Cyto-comp",
    "cnxs_plain": "S-plain", "cnxs_comp": "S-comp",
    "n103_cnxb_plain": "B-plain", "n103_cnxb_comp": "B-comp",
    "n110_cnxl_plain": "L-plain", "n110_cnxl_comp": "L-comp",
}


def save(name, rows):
    return table(name, pd.DataFrame(rows), HERE / "data")


def run_name(family, seed, direction, v9=False):
    if family == R50:
        prefix = ("n048_v9_base" if seed == 0 else "n048_v9_base_seed5") if v9 else (
            "n051_v10_base" if seed == 0 else "n051_v10_base_s1")
    elif family == CYTO:
        prefix = "n053_cytoland" if seed == 0 else "n053_cytoland_s1"
    elif family == SMALL:
        prefix = (f"n085_cnxs120_plain_s{seed}" if direction == "b10" else
                  ("n083_cnxs120_s0", "n084_cnxs120_s1")[seed])
    elif family == BASE:
        prefix = f"n103_cnxb_plain_s{seed}"
    elif family == LARGE:
        item = "n110" if seed < 2 else "n111" if seed < 4 else "n112"
        prefix = f"{item}_cnxl_plain_s{seed}"
    else:
        prefix = dict(zip(VITS, ("n053_dinobloom_b", "n053_dinov3_b", "n053_dinov3_s")))[family]
    return f"{prefix}_{direction}"


def seeds(family, v9=False):
    if family == R50 and v9:
        return (0, 5)
    return range(8 if family == LARGE else 1 if family in VITS else 2)


class Archive:
    def __init__(self):
        # The N138 loader normally writes to N138. Redirect just its two table calls.
        with patch.object(make_percell, "table", partial(table, data_dir=HERE / "data")):
            self.e12, self.labels, _, _ = make_percell.load_e12()
        self.cols = dict(zip(MARKERS, marker_indices(self.labels), strict=True))
        self.names = list(self.labels["names"])
        self.y = self.labels["Y"]
        self.mask = self.labels["mask"]
        self.cls = self.labels["cls3"]
        self.slide = self.labels["slide"]
        self.fov = self.labels["fov"]
        np.testing.assert_array_equal(self.labels["cls3_names"], np.char.lower(CLASSES[1:]))
        self.rows = {d: test_rows(self.labels, draw) for d, draw in DRAWS.items()}
        self._predictions = {}

    def prediction(self, run, direction):
        if run not in self._predictions:
            path = RUNS / run / "eval_preds.npz"
            with np.load(path) as data:
                g, p = data["G"], data["P"]
            np.testing.assert_array_equal(g, self.rows[direction], err_msg=str(path))
            assert p.shape == (len(g), len(self.names)) and np.isfinite(p).all(), path
            self._predictions[run] = p
        return self._predictions[run]

    def measured(self, g, j):
        return self.mask[g, j] & np.isfinite(self.y[g, j])

    def e12_member_arrays(self, direction):
        specs = member_components(direction)
        pooled = [self.names.index(f"grp:{name}") for name in POOLED]
        matrices = {}
        for member in MEMBERS:
            components = [(self.prediction(f"{run}_{direction}", direction), role)
                          for run, role in specs[member]]
            if components[0][1] == "all outputs":
                matrices[member] = np.mean([p for p, _ in components], axis=0)
            else:
                pairs = []
                for (single, role_s), (panel, role_p) in zip(components[::2], components[1::2], strict=True):
                    assert (role_s, role_p) == ("single", "pooled")
                    p = single.copy()
                    p[:, pooled] = panel[:, pooled]
                    pairs.append(p)
                matrices[member] = np.mean(pairs, axis=0)
        np.testing.assert_allclose(np.mean(list(matrices.values()), axis=0),
                                   self.e12[direction][0], rtol=2e-6, atol=1e-6)
        return matrices


def label_source(direction, target, prediction):
    return (prediction + " + " + source(
        TARGETS, f"batch={DRAWS[direction]} split=2, G rows, mask and finite Y, target={target}"))


def ensemble_source(direction, target):
    return label_source(direction, target, source(HERE / "data/e12_members.csv", f"direction={direction}"))


def direction_scores(archive, p, d, columns):
    g = archive.rows[d]
    scores = []
    for j in columns:
        keep = archive.measured(g, j)
        scores.append(np.corrcoef(archive.y[g[keep], j], p[keep, j])[0, 1])
    return np.array(scores)


def legacy_score(family, seed, direction):
    if family in (R50, CYTO, *VITS):
        if family == R50 and seed == 1:
            path = result("N108", "n108_scores.csv")
            selector = "arm=control r50 s1 (n051_v10_base_s1)"
            value = pd.read_csv(path).set_index("arm").loc[selector[4:], direction]
        else:
            filename = {R50: "n053_baseline.csv", CYTO: "n053_followup.csv"}.get(family, "n053_scores.csv")
            path = result("N053", filename)
            model = run_name(family, seed, direction).removesuffix(f"_{direction}")
            selector = f"model={model}"
            value = pd.read_csv(path).set_index("model").loc[model, direction]
    elif family in (SMALL, BASE):
        path = result("N103", "n103_single_by_seed_dir.csv")
        arm = "cnxs plain (ConvNeXt-S 120-ep SSL)" if family == SMALL else "cnxb plain (ConvNeXt-B 200-ep SSL)"
        frame = pd.read_csv(path)
        selector = f"arm={arm}, seed={seed}, direction={direction}"
        value = frame.loc[(frame.arm == arm) & (frame.seed == seed) & (frame.direction == direction), "value"].item()
    else:
        item = "N110" if seed < 2 else "N111" if seed < 4 else "N112"
        path = result(item, f"{item.lower()}_scores.csv")
        arm = f"single L plain s{seed}"
        selector = f"set={arm}"
        value = pd.read_csv(path).set_index("set").loc[arm, direction]
    return value, source(path, f"{selector}, column={direction if family not in (SMALL, BASE) else 'value'}")


def encoder_tables(archive):
    marker_rows, aggregate, dynamics = [], [], []
    c11 = [j for j, name in enumerate(archive.names[:12]) if "CD123/HLA" not in name]
    for v9, families in ((False, (*FAMILIES, *VITS)), (True, (R50,))):
        for family in families:
            for seed in seeds(family, v9):
                for d in DRAWS:
                    run = run_name(family, seed, d, v9)
                    path = RUNS / run / "eval_preds.npz"
                    p = archive.prediction(run, d)
                    r = direction_scores(archive, p, d, c11)
                    for marker, value in zip(MARKERS, r[:8], strict=True):
                        marker_rows.append(dict(family=family, variant="v9" if v9 else "v10",
                                                seed=seed, direction=d, marker=marker, r=value,
                                                source=label_source(d, f"single:{marker}", source(path, "P and G"))))
                    if not v9:
                        old, prov = legacy_score(family, seed, d)
                        np.testing.assert_allclose(r.mean(), old, atol=1e-8, rtol=0, err_msg=run)
                        aggregate.append(dict(family=family, seed=seed, direction=d, common11=old,
                                              source=prov + " + " + label_source(d, "common-11", source(path, "P and G"))))
                    if family not in FAMILIES or (family == R50 and not v9):
                        continue
                    log_path = path.with_name("result.json")
                    info = json.loads(log_path.read_text())
                    assert info["args"]["seed"] == seed and not info["args"].get("adabn")
                    assert info["final"] == info["log"][-1]
                    assert [step["epoch"] for step in info["log"]] == list(range(1, 11))
                    assert info["n_eval"] == len(archive.rows[d])
                    if not v9:
                        end = [info["final"][f"r/single:{m}"] for m in MARKERS]
                        np.testing.assert_allclose(end, r[:8], atol=2e-6, rtol=0, err_msg=run)
                    for step in info["log"]:
                        for m in MARKERS:
                            dynamics.append(dict(family=family, seed=seed, direction=d, epoch=step["epoch"],
                                                 marker=m, r=step[f"r/single:{m}"], n=step[f"n/single:{m}"],
                                                 source=source(log_path, f"log epoch={step['epoch']}, r/n for single:{m}")))
    e14_path = result("N136", "BSCCM_n136_per_marker.csv")
    published = pd.read_csv(e14_path).query("arm == @E14").set_index("marker").loc[list(MARKERS)]
    for d, (p, _, _) in archive.e12.items():
        scores = direction_scores(archive, p, d, archive.cols.values())
        for marker, value in zip(MARKERS, scores, strict=True):
            for family, val, provenance in (
                (E12, value, ensemble_source(d, f"single:{marker}")),
                (E14, published.loc[marker, d], source(e14_path, f"arm={E14}, marker={marker}, column={d}")),
            ):
                marker_rows.append(dict(family=family, variant="v10", seed=0, direction=d,
                                        marker=marker, r=val, source=provenance))
    save("encoder_marker", marker_rows)
    save("encoder_legacy", aggregate)
    save("training_epochs", dynamics)
    return published


def ensemble_tables(archive):
    rng = np.random.default_rng(SEED)
    subsets, membership = {}, []
    for k in range(1, 13):
        choices = list(combinations(range(12), k))
        selected = rng.choice(len(choices), min(len(choices), 200), replace=False) if len(choices) > 200 else range(len(choices))
        subsets[k] = [choices[i] for i in sorted(selected)]
    pairs = []
    marker_scores = {k: [] for k in subsets}
    for d in DRAWS:
        matrices = archive.e12_member_arrays(d)
        sources = member_components(d)
        g = archive.rows[d]
        for member, label in MEMBERS.items():
            for run, role in sources[member]:
                path = RUNS / f"{run}_{d}" / "eval_preds.npz"
                membership.append(dict(direction=d, member=label, role=role, run=f"{run}_{d}",
                                       source=source(path, f"P and G, member={member}, role={role}")))
        per_k = {k: [] for k in subsets}
        for m, j in archive.cols.items():
            keep = archive.measured(g, j)
            y = archive.y[g[keep], j].astype(float)
            x = np.stack([matrices[key][keep, j] for key in MEMBERS]).astype(float)
            residual_r = np.corrcoef(x - y)
            prov = source(HERE / "data/ensemble_components.csv", f"direction={d}") + " + "
            prov += source(TARGETS, f"batch={DRAWS[d]}, split=2, mask and finite Y, single:{m}")
            for a, first in enumerate(MEMBERS.values()):
                for b, second in enumerate(MEMBERS.values()):
                    pairs.append(dict(direction=d, marker=m, member_a=first, member_b=second,
                                      n=len(y), r=residual_r[a, b], source=prov))
            yc = y - y.mean()
            xc = x - x.mean(axis=1, keepdims=True)
            cov = xc @ yc
            gram = xc @ xc.T
            for k, sets in subsets.items():
                ids = np.asarray(sets)
                den = np.sqrt(gram[ids[:, :, None], ids[:, None, :]].sum(axis=(1, 2)) * (yc @ yc))
                r = cov[ids].sum(axis=1) / den
                per_k[k].append(r)
                np.testing.assert_allclose(r[0], np.corrcoef(x[ids[0]].mean(axis=0), y)[0, 1], atol=1e-12)
            np.testing.assert_allclose(per_k[12][-1][0], np.corrcoef(archive.e12[d][0][keep, j], y)[0, 1],
                                       atol=2e-7, rtol=0)
        for k, scores in per_k.items():
            marker_scores[k].append(np.column_stack(scores))

    rows, quartiles = [], []
    for k, rr in marker_scores.items():
        means = np.mean(rr, axis=0)
        for ids, values in zip(subsets[k], means, strict=True):
            member_names = "|".join(list(MEMBERS.values())[i] for i in ids)
            prov = source(HERE / "data/ensemble_components.csv", f"members={member_names}, both directions")
            prov += " + " + source(TARGETS, "batch 0 and 1, split=2, finite masked Y for eight single markers")
            rows.append(dict(k=k, subset=member_names, min8=values.min(), mean8=values.mean(),
                             **dict(zip(MARKERS, values, strict=True)), source=prov))
        for metric, stat in (("min8", means.min(axis=1)), ("mean8", means.mean(axis=1))):
            q1, median, q3 = np.quantile(stat, [0.25, 0.5, 0.75])
            quartiles.append(dict(k=k, metric=metric, n=len(stat), q1=q1, median=median, q3=q3,
                                  source=source(HERE / "data/ensemble_subsets.csv", f"k={k}, column={metric}")))
    save("ensemble_components", membership)
    save("ensemble_subsets", rows)
    save("ensemble_quartiles", quartiles)
    save("ensemble_residual_correlations", pairs)


def fields(archive, g):
    return np.unique(np.column_stack((archive.slide[g], archive.fov[g])), return_inverse=True, axis=0)


def moments(y, p, inverse, nf):
    # Centre once before aggregating to keep moment-based Pearson numerically stable.
    y, p = y - y.mean(), p - p.mean()
    return np.column_stack([np.bincount(inverse, weights=v, minlength=nf)
                            for v in (np.ones(len(y)), y, p, y * y, p * p, y * p)])


def moment_r(m):
    n, y, p, yy, pp, yp = np.moveaxis(m, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vy, vp = yy - y * y / n, pp - p * p / n
        valid = (n > 1) & (vy > 0) & (vp > 0)
        return np.where(valid, (yp - y * p / n) / np.sqrt(vy * vp), np.nan)


def field_weights(rng, n_fields):
    return rng.multinomial(n_fields, np.full(n_fields, 1 / n_fields), size=BOOT)


def bootstrap(y, p, inverse, nf, rng, *, include_residual=False):
    stat = moments(y, p, inverse, nf)
    point = moment_r(stat.sum(axis=0))
    np.testing.assert_allclose(point, np.corrcoef(y, p)[0, 1], atol=1e-12)
    weights = field_weights(rng, nf)
    sampled_moments = weights @ stat
    sampled_r = moment_r(sampled_moments)
    valid = np.isfinite(sampled_r)
    lo, hi = np.quantile(sampled_r[valid], [0.025, 0.975])
    result = dict(r=point, lo=lo, hi=hi, n=len(y), n_fields=nf, valid_resamples=int(valid.sum()))
    if include_residual:
        counts, centred_y, centred_p = sampled_moments[:, :3].T
        residual = (p - y).mean()
        sampled_residual = residual + (centred_p - centred_y) / counts
        residual_lo, residual_hi = np.quantile(sampled_residual, [0.025, 0.975])
        result.update(median_cells_per_field=np.median(stat[:, 0]), mean_residual=residual,
                      residual_lo=residual_lo, residual_hi=residual_hi)
    return result


def eta2(v, c):
    centred = v - v.mean()
    between = sum(np.sum(c == g) * centred[c == g].mean() ** 2 for g in range(3))
    return between / (centred @ centred)


def per_cell_tables(archive):
    rng = np.random.default_rng(SEED)
    decile_rng = np.random.default_rng(SEED)
    uncertainty, by_field, cal, deciles = [], [], [], []
    gate_r, gate_eta, coverage = [], [], []
    g0 = archive.rows["b10"]
    assert np.all(archive.cls[archive.rows["b01"]] < 0)
    for m, j in archive.cols.items():
        keep = archive.measured(g0, j)
        counts = [int(np.sum(keep & (archive.cls[g0] == k))) for k in range(3)]
        assert counts == [0, 0, 0], (m, counts)
        coverage.append(dict(marker=m, n_labelled=int(keep.sum()), n_lymphocyte=counts[0],
                             n_granulocyte=counts[1], n_monocyte=counts[2],
                             source=source(TARGETS, f"batch=0 split=2 eligible G; mask, finite Y, cls3, single:{m}")))
    for d, (matrix, g, _) in archive.e12.items():
        for m, j in archive.cols.items():
            keep = archive.measured(g, j)
            y, p = archive.y[g[keep], j].astype(float), matrix[keep, j].astype(float)
            labelled_rows = g[keep]
            field, inverse = fields(archive, labelled_rows)
            assert np.unique(field[:, 0]).size == 1, (d, m)
            prov = ensemble_source(d, f"single:{m}")
            field_prov = prov + " + " + source(TARGETS, "slide/fov keyed by G")
            fit = bootstrap(y, p, inverse, len(field), rng, include_residual=True)
            uncertainty.append(dict(direction=d, marker=m, **fit, source=field_prov))
            measure = moments(y, p, inverse, len(field))
            rr = moment_r(measure)
            for i, (slide, fov) in enumerate(field):
                n = int(measure[i, 0])
                valid = n >= FIELD_MIN and np.isfinite(rr[i])
                by_field.append(dict(direction=d, marker=m, slide=int(slide), fov=int(fov), n=n,
                                     eligible=bool(valid), r=rr[i] if valid else np.nan, source=field_prov))
            ratio = p.std() / y.std()
            slope = ((p - p.mean()) @ (y - y.mean())) / ((y - y.mean()) @ (y - y.mean()))
            np.testing.assert_allclose(slope, fit["r"] * ratio, atol=1e-12)
            cal.append(dict(direction=d, marker=m, n=len(y), slope=slope, sd_ratio=ratio, source=prov))
            if m in CAL:
                # Quantile boundaries keep tied predictions in a single bin.
                cuts = np.quantile(p, np.linspace(0, 1, 11))
                bins = np.searchsorted(cuts[1:-1], p, side="left")
                for k in np.unique(bins):
                    chosen = bins == k
                    bin_fields, bin_inverse = fields(archive, labelled_rows[chosen])
                    bin_y, bin_p = y[chosen], p[chosen]
                    weights = field_weights(decile_rng, len(bin_fields))
                    # Each sampled field contributes all of its cells from this bin.
                    counts = weights @ np.bincount(bin_inverse)
                    measured = weights @ np.bincount(bin_inverse, weights=bin_y) / counts
                    residual = weights @ np.bincount(bin_inverse, weights=bin_p - bin_y) / counts
                    measured_lo, measured_hi = np.quantile(measured, [0.025, 0.975])
                    residual_lo, residual_hi = np.quantile(residual, [0.025, 0.975])
                    deciles.append(dict(direction=d, marker=m, decile=k + 1, n=len(bin_y), n_fields=len(bin_fields),
                                        mean_predicted=bin_p.mean(), mean_measured=bin_y.mean(),
                                        measured_lo=measured_lo, measured_hi=measured_hi,
                                        mean_residual=(bin_p - bin_y).mean(), residual_lo=residual_lo, residual_hi=residual_hi,
                                        edge_lo=cuts[k], edge_hi=cuts[k + 1], source=field_prov))

    d = "b10"
    p, g, _ = archive.e12[d]
    for target in POOLED:
        j = archive.names.index(f"grp:{target}")
        observed = archive.measured(g, j)
        c = archive.cls[g]
        prov = ensemble_source(d, f"grp:{target}") + " + " + source(TARGETS, "cls3, slide and fov keyed by G")
        y_all, p_all = archive.y[g, j].astype(float), p[:, j].astype(float)
        for k, label in enumerate(CLASSES, start=-1):
            keep = observed if k == -1 else observed & (c == k)
            field, inverse = fields(archive, g[keep])
            gate_r.append(dict(target=target, group=label, **bootstrap(y_all[keep], p_all[keep],
                               inverse, len(field), rng), source=prov))
        keep = observed & (c >= 0)
        y_eta, p_eta, c_eta = y_all[keep], p_all[keep], c[keep]
        gate_eta.append(dict(target=target, n=len(c_eta), measured=eta2(y_eta, c_eta),
                             predicted=eta2(p_eta, c_eta), source=prov))
    for name, rows in (("uncertainty", uncertainty), ("field_coverage", by_field),
                       ("calibration", cal), ("calibration_deciles", deciles), ("celltype_coverage", coverage),
                       ("celltype_correlation", gate_r), ("celltype_variance", gate_eta)):
        save(name, rows)


def label_tables(published):
    path = N138_DATA / "setup.csv"
    setup = pd.read_csv(path)
    e14_path = result("N136", "BSCCM_n136_per_marker.csv")
    rows = []
    for d, draw in DRAWS.items():
        for marker in MARKERS:
            select = (setup.direction == d) & (setup.draw == 1 - draw) & (setup.metric == f"train:{marker}")
            n = setup.loc[select, "value"].item()
            provenance = source(path, f"direction={d}, draw={1-draw}, metric=train:{marker}")
            provenance += " + " + source(e14_path, f"arm={E14}, marker={marker}, column={d}")
            rows.append(dict(direction=d, marker=marker, n_train=n, r=published.loc[marker, d], source=provenance))
    save("label_counts", rows)
    rho, p = spearmanr([row["n_train"] for row in rows], [row["r"] for row in rows])
    save("label_counts_spearman", [dict(rho=rho, p=p, n=len(rows),
                                       source=source(HERE / "data/label_counts.csv", "all 16 points, n_train vs r"))])

    path = result("N040", "n040_lc_per_target.csv")
    labels = pd.read_csv(path)
    weak = ("single:CD19", "single:CD56", "single:CD123", "single:HLA-DR")
    rows = []
    for frac, frame in labels.groupby("frac"):
        assert len(frame) == 22 and frame.groupby("dir").size().eq(11).all()
        for metric, keep in (("Common-11", frame.target.notna()),
                             ("Four weak markers", frame.target.isin(weak))):
            sel = frame.loc[keep]
            filt = "11 common targets" if metric == "Common-11" else "|".join(weak)
            rows.append(dict(fraction=frac, metric=metric, r=sel.r.mean(), n=len(sel),
                             source=source(path, f"frac={frac}, both directions, {filt}")))
    save("label_fraction", rows)
    path = result("N108", "n108_scores.csv")
    frame = pd.read_csv(path).set_index("arm")
    n099 = result("N099", "n099_scores.csv")
    n099_frame = pd.read_csv(n099).set_index("set")
    rows = []
    for group, selector in (("Control", "control r50"), ("Pseudo-label student", "student r50")):
        for seed in (0, 1):
            arm = next(name for name in frame.index if name.startswith(f"{selector} s{seed}"))
            prov = source(path, f"arm={arm}, GOAL")
            value = frame.loc[arm, "GOAL"]
            if seed == 0:
                arm0 = "student alone" if group == "Pseudo-label student" else "n051_v10_base (control)"
                np.testing.assert_allclose(value, n099_frame.loc[arm0, "GOAL"], atol=5e-5, rtol=0)
                prov += " + " + source(n099, f"set={arm0}, GOAL, rounded cross-check")
            rows.append(dict(group=group, seed=seed, common11=value, source=prov))
    save("label_student", rows)


def main():
    archive = Archive()
    published = encoder_tables(archive)
    ensemble_tables(archive)
    per_cell_tables(archive)
    label_tables(published)
    print("Provenance tables complete.", flush=True)


if __name__ == "__main__":
    main()
