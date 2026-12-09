# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N128 stage 1 scoring from each run's r_per_marker.csv (BSCCM_train_ifc_decomp_cc.py): 1a shift ladder (in-session /
#   same-donor-other-session / other-donor r per marker, drop_session, drop_donor) and 1b POOLED vs DECOMPOSED on the unseen donor
#   with the pre-registered PRIMARY gate. Run: python3 -I BSCCM_score_stage1_cc.py <runs root> <out dir>
import csv
import sys
from pathlib import Path

import numpy as np

MARKERS = ['CD15', 'Siglec8', 'CD14', 'CD19', 'CD3', 'CD45', 'CD4', 'CD56', 'CD8']
root, out = Path(sys.argv[1]), Path(sys.argv[2])


def load(run):
    d = {}
    with open(root / run / 'r_per_marker.csv') as h:
        for row in csv.DictReader(h):
            d[(row['eval_set'], row['marker'])] = float(row['r']) if row['r'] else np.nan
    return d


# ---- 1a shift ladder
LADDER = {'sample1_early': ('n128_1a_s1e_seed0', 'sample1_late', ['sample0', 'sample2_early', 'sample2_late']),
          'sample2_early': ('n128_1a_s2e_seed0', 'sample2_late', ['sample0', 'sample1_early', 'sample1_late'])}
rows, summary = [], []
for train, (run, sess, donors) in LADDER.items():
    d = load(run)
    for m in MARKERS:
        r_in = d[(f'heldout:{train}', m)]
        r_se = d[(f'test:{sess}', m)]
        r_do_each = [d[(f'test:{s}', m)] for s in donors]
        r_do = float(np.mean(r_do_each))
        rows.append(dict(train=train, run=run, marker=m, r_in_session=r_in, r_same_donor_other_session=r_se, r_other_donor=r_do,
                         **{f'r_{s}': v for s, v in zip(donors, r_do_each)}, drop_session=r_in - r_se, drop_donor=r_in - r_do))
    sub = [r for r in rows if r['train'] == train]
    mean = lambda k: float(np.mean([r[k] for r in sub]))
    ds, dd = mean('drop_session'), mean('drop_donor')
    reading = ('drop_donor <= drop_session + .01: donor shift NOT larger than session shift -> more donors are not the lever (falsifier (b))'
               if dd <= ds + .01 else 'drop_donor > drop_session + .01: donor shift larger than session shift')
    summary.append(dict(train=train, run=run, macro_r_in_session=mean('r_in_session'), macro_r_same_donor_other_session=mean('r_same_donor_other_session'),
                        macro_r_other_donor=mean('r_other_donor'), drop_session=ds, drop_donor=dd, drop_donor_minus_drop_session=dd - ds,
                        reading=reading))
fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(out / 'BSCCM_n128_1a_ladder_per_marker.csv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(dict.fromkeys([k for r in rows for k in r]))); w.writeheader(); w.writerows(rows)
with open(out / 'BSCCM_n128_1a_ladder_summary.csv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

# ---- 1b pooled vs decomposed on the unseen donor
long, macro = [], {}
for arm in ('pooled', 'decomposed'):
    for seed in (0, 1):
        run = f'n128_1b_{arm}_seed{seed}'
        d = load(run)
        for es in ('test:all', 'test:sample2_early', 'test:sample2_late', 'heldout:all'):
            rs = [d[(es, m)] for m in MARKERS]
            for m, v in zip(MARKERS, rs):
                long.append(dict(arm=arm, seed=seed, run=run, eval_set=es, marker=m, r=v))
            long.append(dict(arm=arm, seed=seed, run=run, eval_set=es, marker='macro', r=float(np.mean(rs))))
            long.append(dict(arm=arm, seed=seed, run=run, eval_set=es, marker='min', r=float(np.min(rs))))
            long.append(dict(arm=arm, seed=seed, run=run, eval_set=es, marker='count_ge_0.8', r=int(np.sum(np.asarray(rs) >= .8))))
            if es == 'test:all':
                macro[(arm, seed)] = float(np.mean(rs))
with open(out / 'BSCCM_n128_1b_per_marker.csv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(long[0])); w.writeheader(); w.writerows(long)
diff = [macro[('decomposed', s)] - macro[('pooled', s)] for s in (0, 1)]
spread_arm = max(abs(macro[(a, 0)] - macro[(a, 1)]) for a in ('pooled', 'decomposed'))
spread_diff = abs(diff[0] - diff[1])
mean_diff = float(np.mean(diff))
gate = mean_diff > .01 and mean_diff > spread_arm
g = dict(pooled_seed0=macro[('pooled', 0)], pooled_seed1=macro[('pooled', 1)], decomposed_seed0=macro[('decomposed', 0)],
         decomposed_seed1=macro[('decomposed', 1)], diff_seed0=diff[0], diff_seed1=diff[1], mean_diff=mean_diff,
         seed_spread_max_arm=spread_arm, paired_diff_range=spread_diff, gate_mean_diff_gt_0p01=mean_diff > .01,
         gate_mean_diff_gt_seed_spread=mean_diff > spread_arm, PRIMARY_GATE='PASS' if gate else 'FAIL',
         verdict_with_paired_range_instead='PASS' if (mean_diff > .01 and mean_diff > spread_diff) else 'FAIL')
with open(out / 'BSCCM_n128_1b_gate.csv', 'w', newline='') as h:
    w = csv.DictWriter(h, fieldnames=list(g)); w.writeheader(); w.writerow(g)
for s in summary:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()})
