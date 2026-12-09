# N125 outsider: how I would solve LF->surface markers in a new draw from scratch
Read only: notebook/GOAL.md, N125 attempts.md, declined.md. I did not read KNOWLEDGE or the diagnosis. GPU-h are on H100. Gains are my own estimates [unverified]. The bar is .7087 (best .70325 + 2 x noise .0027).

## Framing
The attempts list shows a pattern. Readout, loss and robustness changes have been flat (N114-N120). Only REPRESENTATION changes moved the score (N085/N103/N110, longer in-domain SSL). There is a second structural fact. Most slides carry ONE antibody, so each cell gives one marker coordinate. The current models never see the JOINT marker structure, so each head learns its own decision boundary under the shift. Below, "alignment" means aligning both modalities to a shared cell-state space. It does not mean pixel or label registration, which N118/N121 refuted.

## Ideas
### 1. External joint-marker prior: image -> cell-state latent -> marker decoder (CONTRADICTS: no per-marker regressors)
- Mechanism: fit a low-dim generative model p(m|z) (normalising flow or VAE, about 8 latent dims) on public data with all 8 markers jointly measured. Candidate: Hao et al. 2021 CITE-seq PBMC (https://pubmed.ncbi.nlm.nih.gov/34062119/: "211,000 human peripheral blood mononuclear cells (PBMCs) with panels extending to 228 antibodies"). CD3/19/56/14/16/HLA-DR/CD123/CD45 in the panel are [unverified]. A healthy-PBMC CyTOF/flow set from FlowRepository is an alternative. Learn a per-marker monotone map from ADT/CyTOF scale to BSCCM fluorescence scale on the SOURCE draw only, by quantile matching per marker. This is a learned prior, which declined.md allows. The image encoder (the existing SSL ConvNeXt) outputs q(z|x). Train with a masked likelihood that scores only the observed single marker per cell. Predict E[m|x].
- Why it helps in a new draw: a draw shift that pushes a head into an impossible combination (e.g. CD3+CD19+) is projected back onto the biology manifold. Every single-stain cell now trains all markers through z, so the effective labels per marker go up about 8x.
- Expected gain: +.005 to +.02 [unverified]. Most of it on weak/coupled targets (within-lymph CD19/CD56/CD16). Bounded because CD45/CD14-type targets are already easy.
- Cheapest falsifier: fit the flow on CPU from the ADT h5. Put a z-head plus the frozen decoder on frozen E14/N110 features. Train b1to0 and b0to1 masked-likelihood heads: about 4 GPU-h. Kill it if common-11 is < E14 single-member +.003.
- Build: 2-3 days (data download, quantile bridge, masked NLL).

### 2. Use slides/acquisition sessions as environments, not draws (CONTRADICTS: per-draw supervised ERM)
- Mechanism: inside the source draw, every slide or antibody batch is an environment with its own stain lot, focus and LED state. Train with V-REx or GroupDRO across slide environments. Select checkpoints and members by leave-one-SLIDE-out r, not in-draw random-split r.
- Why: with 2 draws there is only 1 shift per direction to learn from. Slides give tens of small shifts of the same acquisition kind, all inductive. This is not DSU (N115), which perturbs features synthetically; here the environments are real.
- Expected gain: +.003 to +.008, mostly via better model selection.
- Falsifier: 0 GPU-h first. Using existing members' OOF predictions, does leave-one-slide-out r rank the 12-19 ensemble members the same way the cross-draw r does (Spearman > .6)? If yes, re-select or weight the ensemble by it (0.5 GPU-h). Then run one V-REx ConvNeXt-L at about 8 GPU-h.
- Build: 1 day.

### 3. Diagnose the shift, then use physics-model augmentation from the LED array forward model
- Mechanism: (a) Train a 1-GPU-h draw classifier on cell-free background crops and on cell crops. Then regress per-cell draw logits on the marker residuals. This tells you whether the error is acquisition-driven (illumination, defocus, LED intensity or angle) or biology-driven (donor composition). (b) If it is acquisition-driven, simulate the LED-array forward model during training: per-LED intensity jitter, defocus via the angle-dependent phase, NA/pupil change. Optionally feed DPC/phase channels computed from the 24 LEDs. BSCCM documents the setup: "a programmable LED array ... label-free contrast modes such as brightfield and differential phase contrast" (https://waller-lab.github.io/BSCCM).
- Why: physically correct augmentations cover the actual nuisance between draws. Generic augmentation and DSU do not.
- Note: this is augmentation and representation, not input cleaning. Check it against the "no input denoising" constraint before running.
- Expected gain: +.005 to +.015 if (a) says acquisition; about 0 if biology.
- Falsifier: (a) alone, 1-2 GPU-h. Background-crop draw AUC > .9 together with draw-logit vs residual correlation > .2 means go.
- Build: 3-4 days for a correct forward model.

### 4. Generative inversion: model x | m, nuisance and predict by posterior inference (CONTRADICTS: discriminative regression)
- Mechanism: train a conditional flow-matching/diffusion model of LF crops (or SSL embeddings, which is cheaper) given the marker vector, plus a draw/slide nuisance code. At test time, infer m by maximising likelihood or by sampling, with the nuisance marginalised.
- Why: a generative model separates "what the cell is" from "how it was imaged". Generative classifiers have been reported to degrade less under covariate shift [unverified for this domain]. It is also the cleanest form of "alignment of markers and images".
- Expected gain: highly uncertain, -.02 to +.02.
- Falsifier: do it in embedding space. Fit a conditional flow over 1024-d frozen N110 features given (m, slide). Run test inference on 20k cells. Cost: 6 GPU-h. Kill it if it does not beat the E14 single member.
- Build: 1 week.

### 5. Contrastive image<->marker-set alignment (CLIP with missing modalities) plus retrieval readout
- Mechanism: the marker encoder takes (marker id, value) tokens with masking, so it accepts single-stain cells and, if bridged, external joint profiles from idea 1. Train InfoNCE against the image encoder (initialised from SSL). Predict by soft-kNN over source cells' marker values in the joint space.
- Why: it shapes the representation (the lever that moves the goal), not the readout. Retrieval outputs stay on the empirical marker manifold. Note that N087's kNN ran on regressor features, not on an aligned space.
- Expected gain: +.0 to +.01.
- Falsifier: train a contrastive head on frozen features (2 GPU-h). If it shows signal, fine-tune it end to end (15 GPU-h).
- Build: 2 days.

### 6. Keep scaling the only lever that worked: SSL, with a scaling curve
- Mechanism: plot common-11 against SSL compute (B100/B200/B400 already exist, then B800) and model size (ConvNeXt-L -> XL or ViT-L MAE). Add every non-held-out BSCCM image to SSL: unlabelled cells and the BSCCM-coherent/NIST variants if they come from the same instrument family [unverified]. Then distil the ensemble into one large model.
- Expected gain: extrapolate the N085 -> N103 -> N110 slope. If the slope is about +.005 per doubling, one more doubling reaches about .708, which is borderline for the bar.
- Falsifier: 0 GPU-h, fit a log-linear curve to the existing points. Then one B800 run, about 40-80 GPU-h.
- Build: trivial.

### 7. In-domain joint labels, if any exist
- Mechanism: if any BSCCM slides are multi-stained (the "most slides single antibody" wording implies a few are not), use them to fit p(m) for idea 1 in-domain. In-domain beats the external bridge because it avoids the ADT->fluorescence mapping.
- Cost: 0 GPU-h to check.

## Priority
1. Run the zero-cost checks: 3a draw diagnosis (1-2 GPU-h), 2 leave-one-slide-out ranking (0), 6 scaling-curve fit (0), 7 multi-stain check (0).
2. Then run idea 1, the external joint-marker latent (4 GPU-h). This is the most direct answer to the user's "alignment + all datasets" request, and it does not repeat a refuted direction.
3. Idea 4 is the high-variance bet.

## Not recommended
- Another ImageStream/external image trunk: N081 found no transfer. External data should enter on the MARKER side, not the image side.
- Test-draw adaptation of any kind: it breaks the inductive constraint.

Sources: https://pubmed.ncbi.nlm.nih.gov/34062119/ ; https://waller-lab.github.io/BSCCM ; https://arxiv.org/abs/2402.06191
