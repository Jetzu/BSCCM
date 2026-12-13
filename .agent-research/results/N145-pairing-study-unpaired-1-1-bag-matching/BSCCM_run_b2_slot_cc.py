#!/usr/bin/env python3
"""Origin: cc (Claude Code, 2026-12-13) - Sequential slot runner for the 21 N145 Scenario B2 S-BIAD452 LODO runs.
Purpose: Dispatches the 21 combinations of test_donor in {0, 1, 2} x 7 arms:
  [paired, K=1, K=4, K=16, K=64, K=16+anchor 0.01, K=16+anchor 0.05]
across 7 GPU slots (3 runs per slot on 2 dc-hwai nodes), invoking BSCCM_train_ifc_pairing_cc.main(argv).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import BSCCM_train_ifc_pairing_cc as tr

ARMS = [
    ("paired", ["--mode", "paired"]),
    ("k1", ["--mode", "unpaired", "--K", "1"]),
    ("k4", ["--mode", "unpaired", "--K", "4"]),
    ("k16", ["--mode", "unpaired", "--K", "16"]),
    ("k64", ["--mode", "unpaired", "--K", "64"]),
    ("k16_a1", ["--mode", "unpaired", "--K", "16", "--anchor-frac", "0.01"]),
    ("k16_a5", ["--mode", "unpaired", "--K", "16", "--anchor-frac", "0.05"]),
]

JOBS = []
for d in (0, 1, 2):
    for arm_name, flags in ARMS:
        JOBS.append((f"{arm_name}_d{d}", d, flags))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slot", type=int, required=True, choices=list(range(7)))
    ap.add_argument("--n-slots", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    W = os.environ.get("BSCCM_WORK", "/p/scratch/hai_1421/bsccm")
    slot_jobs = JOBS[args.slot :: args.n_slots]
    for tag, donor, flags in slot_jobs:
        out_dir = f"{W}/runs/n145_b2_{tag}"
        argv = ["--out", out_dir, "--test-donor", str(donor)] + flags
        print(f"[slot {args.slot}] tag={tag} argv={' '.join(argv)}", flush=True)
        if not args.dry_run:
            tr.main(argv)


if __name__ == "__main__":
    main()
