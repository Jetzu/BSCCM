"""N101 paired ridge probe, independent encoders and folds for each held-out draw."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from n101_common import DESCRIPTORS, MODEL, OUT, cohort

N_FOLDS = 5
N_SHUFFLES = 20
SEED = 101
LAMBDA = .1  # loss = mean squared residual + lambda * sum(squared coefficients)


def load_draw(part, feature_dir):
    draw = int(part.batch.iloc[0])
    model = MODEL[draw]
    with np.load(feature_dir / f"{model}_gs.npz") as z:
        g = z["G"]
        if (g.ndim != 1 or not np.array_equal(np.sort(g), np.sort(part.G))
                or z["encoder"].item() != model or not np.array_equal(z["batch"], np.full(len(g), draw))):
            raise ValueError(f"{model}: expected exactly all held-out GS rows, each once")
        aligned = part.set_index("G").loc[g].reset_index()
        if not np.array_equal(aligned.hist_row, z["hist_row"]):
            raise ValueError("feature hist_row disagrees with targets")
        x = z["H"]
    if x.shape != (len(g), 2048) or not np.isfinite(x).all():
        raise ValueError("bad frozen feature matrix")
    # Canonical order makes the seeded permutations independent of feature dump order.
    order = np.argsort(g)
    return aligned.iloc[order].reset_index(drop=True), x[order]


def permutations(groups, rng):
    """p[arm, i] indexes a target assigned to LF feature row i. Arm 0 is identity."""
    order = np.argsort(groups, kind="stable")
    fields = np.split(order, 1 + np.flatnonzero(np.diff(groups[order])))
    perm = np.tile(np.arange(len(groups)), (1 + N_SHUFFLES, 1))
    for arm in perm[1:]:
        for field in fields:
            if len(field) > 1:
                arm[field] = rng.permutation(field)
    return perm


def predict(x_train, x_test, y_train):
    """Train-only standardization; solve all descriptor/shuffle RHS with one factorization."""
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    gram = x_train.T @ x_train
    gram.flat[::len(gram)+1] += LAMBDA * len(x_train)
    intercept = y_train.mean(axis=0)
    coef = solve(gram, x_train.T @ (y_train-intercept), assume_a="pos", check_finite=False)
    return x_test @ coef + intercept


def pearson(y, pred):
    y = y - y.mean(0)
    pred = pred - pred.mean(0)
    den = np.linalg.norm(y, axis=0) * np.linalg.norm(pred, axis=0)
    if np.any(den == 0):
        raise ValueError("undefined Pearson correlation in a held-out fold")
    return (y * pred).sum(0) / den


def score_draw(part, x):
    draw = int(part.batch.iloc[0])
    groups = part.groupby(["slide", "fov"], sort=True).ngroup().to_numpy()
    fold = np.full(len(part), -1)
    for k, (_, test) in enumerate(GroupKFold(N_FOLDS).split(x, groups=groups)):
        fold[test] = k
    # Reuse identical row masks without throwing out valid nuclear measures
    # for cells whose cytoplasm is too thin for the texture calculation.
    masks = {}
    for name in DESCRIPTORS:
        valid = np.isfinite(part[name].to_numpy())
        masks.setdefault(valid.tobytes(), []).append(name)
    records = []
    for names in masks.values():
        valid = np.isfinite(part[names[0]].to_numpy())
        fields = groups[valid]
        p = permutations(fields, np.random.default_rng(SEED + draw))
        if not valid.any() or len(np.unique(fields)) < N_FOLDS:
            raise ValueError(f"too few usable fields for {names}")
        xf = np.asarray(x[valid], np.float64)
        yf = part.loc[valid, names].to_numpy(dtype=np.float64)
        # Pairing (X_i,Y_p[i]) is exactly a within-field permutation of X by p inverse.
        # Shuffle BOTH train and test associations. Field-disjoint folds never mix.
        y = yf[p].transpose(1, 0, 2).reshape(len(yf), -1)
        for k in range(N_FOLDS):
            test = fold[valid] == k
            if test.sum() < 2 or (~test).sum() < 2:
                raise ValueError(f"too few eligible rows in fold {k} for {names}")
            prediction = predict(xf[~test], xf[test], y[~test])
            corr = pearson(y[test], prediction).reshape(len(p), len(names))
            fixed = (p[:, test] == p[0, test]).mean(axis=1)
            for arm, values in enumerate(corr):
                for name, r in zip(names, values):
                    records.append(dict(batch=draw, encoder=MODEL[draw], fold=k, descriptor=name,
                                        arm="true" if arm == 0 else "shuffle", repeat=arm,
                                        n_train=int((~test).sum()), n_test=int(test.sum()),
                                        n_fields=int(np.unique(fields[test]).size),
                                        fraction_still_paired=fixed[arm], r=r))
    return pd.DataFrame(records), part[["G", "hist_row", "batch", "slide", "fov"]].assign(fold=fold)


def summarize(scores):
    means = scores.groupby(["descriptor", "arm"]).r.mean().unstack()
    result = means.rename(columns={"true": "true_r", "shuffle": "shuffle_r"}).reindex(DESCRIPTORS)
    result["delta_r"] = result.true_r - result.shuffle_r
    result["passes"] = result.delta_r >= .10
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--descriptors", type=Path, default=OUT / "n101_descriptors.csv")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", default=48, type=int)
    args = p.parse_args()
    base = cohort()
    desc = pd.read_csv(args.descriptors)
    keys = ["G", "hist_row", "batch", "slide", "fov"]
    if len(base) != len(desc):
        raise ValueError("need one descriptor row per GS pair, including failed segmentations")
    table = base.merge(desc[keys + DESCRIPTORS], on=keys, validate="one_to_one")
    if len(table) != len(base) or np.isinf(table[DESCRIPTORS]).any().any():
        raise ValueError("descriptor keys or measurements invalid")
    scores, folds = [], []
    with threadpool_limits(limits=args.threads, user_api="blas"):
        for _, part in table.groupby("batch"):
            aligned, features = load_draw(part, args.features)
            s, f = score_draw(aligned, features)
            scores.append(s)
            folds.append(f)
    scores = pd.concat(scores, ignore_index=True)
    summary = summarize(scores)
    passed = int(summary.passes.sum())
    decision = dict(decision="continue" if passed >= 2 else "kill_at_step_1", passed=passed,
                    required=2, delta_threshold=.10, folds=N_FOLDS, shuffles=N_SHUFFLES,
                    seed=SEED, ridge_lambda=LAMBDA, aggregation="equal weight to each draw and fold")
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "n101_fold_scores.csv", index=False)
    pd.concat(folds).to_csv(args.out / "n101_folds.csv", index=False)
    summary.to_csv(args.out / "n101_gate.csv")
    (args.out / "n101_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(summary.to_string(), json.dumps(decision), sep="\n")


if __name__ == "__main__":
    main()
