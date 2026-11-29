# N101 Step 2 writer handoff

The patch is ready for Claude’s red-team check. The only live code file it targets is `scripts/train_lf.py`. From the repository root, `git apply --check "$step2/train_lf.diff"` checks integration, where `step2` is the absolute path of this directory. Applying the diff to a fresh scratch copy reproduced the delivered `train_lf.py` byte for byte. The source SHA-256 was `901a83a4e77dbf3de0e3fef0604767f4946361b85d53f0bddbcabb2bbcb1f1e9`.

## Data and recipe

Run `python n101_make_aux.py` here in the project environment to rebuild both files from `../n101_descriptors.csv`. The builder uses the Step 1 descriptor names and atomic NPZ writer. It keeps every Wright-paired cell in the chosen draw, including rows with missing measurements. It takes the natural logarithm of nuclear area and cytoplasm texture energy, then standardizes each column over its observed values in that draw (population SD). Missing values remain NaN. [Builder](n101_make_aux.py#L14)

| Protocol | NPZ | GS rows | Present area / ratio / solidity / texture |
|---|---|---:|---|
| b1to0 | [aux_b1to0.npz](aux_b1to0.npz) | 5,697 | 5,646 / 5,646 / 5,646 / 5,503 |
| b0to1 | [aux_b0to1.npz](aux_b0to1.npz) | 10,015 | 9,986 / 9,986 / 9,986 / 9,702 |

For the registered screen, add `--morph-aux "$step2/aux_b1to0.npz" --morph-w 0.5` to the seed-0 b1to0 N051 v10 base recipe. Use `aux_b0to1.npz` for b0to1 and a fresh output directory for each arm.

## Trainer changes

- A positive weight enables morphology and requires a source-draw protocol, a file and GS exclusion from marker supervision. The loader checks the schema, exact GS row membership and disjointness from both marker splits. It indexes descriptors by global ID and shuffles a separate batch of 64 per marker step. On the supplied cohorts it drops the short tail of each shuffle, then reshuffles when the loader cycles. [Validation and loader](train_lf.py#L255)
- The auxiliary batch runs through training `prep` and the same encoder, including training-mode BatchNorm. Only the new `model['morph'] = nn.Linear(NF, 4)` head consumes these features. Its MSE averages over observed cells within each descriptor, then equally over descriptors present in the batch. An all-missing batch contributes zero loss and zero gradient. Marker loss, class CE, evaluation and statistics derived from `tr` keep their original rows. [Head](train_lf.py#L414) · [Shared encoder](train_lf.py#L502) · [Weighted loss](train_lf.py#L771)
- Both flags are in `_NEW_DEFAULTS`. At weight zero the trainer omits both from run arguments and checkpoint configuration, ignores any supplied path, and constructs the original model and loaders. When enabled, the checkpoint configuration records the path, weight and SHA-256 of the exact NPZ bytes loaded. [Run arguments](train_lf.py#L646) · [Checkpoint configuration](train_lf.py#L672)

## Verification and limits

`python test_n101_morph.py -v` passed both no-training unit tests. They cover both directions, scrambled global IDs, exclusion of non-GS outliers, log scaling, missingness, rejection of wrong-draw/overlapping/incomplete/duplicate IDs, and exact masked loss and gradients. [Unit tests](test_n101_morph.py#L36)

On the real data, independent per-draw calculations reproduced both NPZs including their NaN locations. Both marker splits matched their archived checkpoint IDs with morphology on and off. With morphology off and a nonexistent path supplied, both archived CUDA configuration dictionaries matched after CPU setup and comparison with the archived device setting. The original and patched trainers had identical initial state tensors and bit-identical CPU forward outputs for both N051 recipes. A real draw-1 CPU forward with two marker cells and 64 GS cells matched an independent calculation of the combined loss and stopped before backward or an optimizer step.

No job was submitted. Full training, CUDA execution, a resumed training trajectory and the preregistered performance thresholds remain untested. The live trainer and notebook were left for Claude to integrate after review.
