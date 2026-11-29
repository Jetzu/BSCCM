ROLE: (1) idea-writer and (2) diagnosis red-team for a stalled ML project (second review without progress). Read-only analysis;
write ONLY /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/codex/ideas.md and /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/codex/diag_redteam.md (each <= 1200 words). Scratch /tmp/n102_codex.
Read: /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/attempts.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/declined.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N102-review-2-lf-mk-goal-6967-vs-70-after-5-m/diagnosis.md, /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N095-review-lf-mk-common-11-goal-6967-vs-70-a/ideas.md (+ its agents/ and codex/
reports: what was already proposed/tested), /home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/GOAL.md, KNOWLEDGE.md headline, and the N099/N100/N101 items in
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/notebook/items/. Saved predictions: /hnvme/workspace/v181bb10-bsccm/runs/<run>_<b10|b01>/eval_preds.npz (E8 members per
/home/hpc/v181bb/v181bb10/BSCCM/.agent-research/results/N085-stronger-members-convnext-s-with-120-ep/n085_score.py; new: n099_student, n100_fb, n101_morph); read-only python via
apptainer exec -B /hnvme,/home/hpc /hnvme/workspace/v181bb10-bsccm/env/bsccm.sif python3 -I.
(1) IDEAS: >= 5, >= 2 contradicting how we work now; each: mechanism, why it moves the diagnosed bottleneck, expected gain, cheapest
falsifier (GPU-h), build cost. Do not repeat tested/declined ideas. Include re-scoping proposals for the GOAL if you think the target is
not resolvable (but rank them separately; they need a user ruling).
(2) DIAGNOSIS RED-TEAM: "Claim: ensemble saturation under a fixed two-draw label set; the gap is below test noise. Evidence: attempts.md,
diagnosis.md. Do not fix. What simpler explanation fits equally? Where does the evidence mislead? NOTHING BREAKS if none." Measure
what you can (e.g. error correlation of n099_student with E8 members, per-direction diversity, whether N101's b01 gain is additive to E8).
