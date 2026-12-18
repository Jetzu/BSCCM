"""Supervised LF -> markers (+ cell class) baseline on curated targets_v2 (N005/N006).
Masked MSE over 13 targets (8 single-antibody markers, 4 pooled 'all' groups, autofluorescence) + CE on cls3 (and cls10).
Protocols: fov (train split 0 / eval split 2, both batches) | b1to0 (train batch 1, eval batch-0 test FOVs) | b0to1.
Eval: per-target Pearson; within-class Pearson for the 4 pooled groups (batch-0 'all' cells have gates); class-oracle baseline
(r of the true per-class mean) so 'beyond cell type' signal is visible; cls3 accuracy.
usage: train_lf.py --out DIR [--protocol fov] [--channels all] [--phase 1] [--arch resnet18] [--epochs 8]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from bsccm.data import chan_list, W
from bsccm.gpu_norm import RawSet, GPUNorm
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--protocol', default='fov'); ap.add_argument('--channels', default='all')
ap.add_argument('--phase', type=int, default=1); ap.add_argument('--arch', default='resnet18'); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--bs', type=int, default=256); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--workers', type=int, default=15)
ap.add_argument('--max-train', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--w-cls', type=float, default=0.5); ap.add_argument('--include-gs', type=int, default=0)
ap.add_argument('--init-ssl', default=''); ap.add_argument('--tail-weight', type=float, default=0.0); ap.add_argument('--focal-c10', type=float, default=0.0); ap.add_argument('--targets', default='targets_v4.npz'); ap.add_argument('--dann', type=float, default=0.0)
ap.add_argument('--stem', default='std', choices=['std', 'nomaxpool']); ap.add_argument('--zoom', type=int, default=1)   # N026 resolution: centre crop 128/zoom -> upsample to 128
ap.add_argument('--phys-aug', type=float, default=0.0)   # N041: probability of raw-count instrument perturbation (off)
ap.add_argument('--consist', type=float, default=0.0)   # N041: MSE weight between independently perturbed prediction views (off)
ap.add_argument('--pseudo', default='')   # N040: comma-separated teacher train_preds.npz (P,G on TRAINING-draw rows), averaged; pseudo-label targets a cell lacks
ap.add_argument('--pseudo-w', type=float, default=0.3)   # N040: weight of the pseudo-label MSE (only used with --pseudo)
ap.add_argument('--dump-train-preds', type=int, default=0)   # N040: load the finished checkpoint, predict all training rows -> <out>/train_preds.npz, exit
ap.add_argument('--bottleneck', type=int, default=0)   # N087 D2: Linear(NF, k) + LayerNorm projection between the pooled features and all heads (0 = off)
ap.add_argument('--bottleneck-init', default='', choices=['', 'projector'])   # N087 D2: keep the pretrained SSL projector MLP (from <init-ssl dir>/ckpt.pt) as the projection
ap.add_argument('--field-balance', type=int, default=0)   # N100: equal total loss weight per (slide, FOV) per target on the training rows (mean weight 1 per target)
ap.add_argument('--dump-features', type=int, default=0)   # N087: load the finished checkpoint, write pooled features H (fp16) + P for train AND eval rows -> <out>/features.npz, exit
ap.add_argument('--lowpass', type=float, default=0.0)   # N042 probe: Gaussian low-pass (sigma px) on the normalised LF input, train AND eval (0 = off)
ap.add_argument('--dual-zoom', type=int, default=1)   # N026: shared encoder sees full view AND centre-zoom view; features concatenated
ap.add_argument('--adabn', type=int, default=0)   # N026: after training, recompute BN stats on N unlabelled target-batch images (split 0), evaluate again
ap.add_argument('--enc-lr-mult', type=float, default=1.0)   # N053: encoder lr = lr x this (pretrained ViTs: 0.1); heads keep lr
ap.add_argument('--drop-path', type=float, default=0.1)   # N053: stochastic depth of the pretrained ViT backbones (bsccm.encoders only)
# N060--N062: all new recipe options are inert/omitted from cfg at default.
ap.add_argument('--head', choices=['mse', 'hlgauss', 'twopart'], default='mse')
ap.add_argument('--hl-mse', type=float, default=0.1)
ap.add_argument('--gate-w', type=float, default=0.5)
ap.add_argument('--pos-q', type=float, default=0.98)
ap.add_argument('--fov-re', type=float, default=0.0)
ap.add_argument('--re-shrink', type=float, default=1.0)
ap.add_argument('--pair-loss', type=float, default=0.0)
ap.add_argument('--fov-batch', type=int, default=0)
ap.add_argument('--w-autofl', type=float, default=1.0)
ap.add_argument('--pearson-w', type=float, default=0.0)   # N060 (lit_noisy_ceiling): + w * mean over present targets of (1 - batch Pearson r)
ap.add_argument('--diag-aug', type=float, default=0.0)   # N068: p of the anti-diagonal reflection + LED swap (DF_xx_Bottom<->Right, DPC B<->R, T<->L; n066_d4_aniso)
ap.add_argument('--diag-tta', type=int, default=0)   # N068: eval prediction = mean over identity + anti-diagonal view
ap.add_argument('--drop-led', default='')   # N068: comma-separated LED names marked ABSENT (data 0, SSL presence plane 0) in every sample, e.g. LED119
ap.add_argument('--censor-loss', type=int, default=0)   # N073: clip-floor labels (targets 'censored') are upper bounds: no loss when prediction < label
# N074: optional training-only fluorescence decoder; defaults omitted from legacy cfg.
ap.add_argument('--dense-aux', default='')
ap.add_argument('--dense-w', type=float, default=0.5)
ap.add_argument('--dense-width', type=int, default=64)
ap.add_argument('--aux-label', default='')   # N075: targets npz (same rows/columns) of an ALTERNATIVE label version -> separate auxiliary head; eval uses the main head
ap.add_argument('--aux-w', type=float, default=1.0)
ap.add_argument('--morph-aux', default='', help='N101 training-draw Wright descriptors (G, Z, names)')
ap.add_argument('--morph-w', type=float, default=0.0, help='weight of the morphology loss (0 disables it)')
ap.add_argument('--init-full', default='')   # N076: ckpt.pt of a trained run -> load the FULL model state (encoder + heads) before training
ap.add_argument('--train-panel', default='')   # N076: comma-separated antibody conditions (bsccm_index 'antibodies'), e.g. all -> train only on those slides' cells
# N081: optional second source; every addition is inert when --ext-ifc is empty.
ap.add_argument('--ext-ifc', default='')
ap.add_argument('--ext-w', type=float, default=0.5)
ap.add_argument('--ext-train-donors', default='sample0,sample1,sample2')
ap.add_argument('--ext-test-donor', default='sample2')   # N128: 'none' = train on every listed donor, no IFC test donor
ap.add_argument('--decomp-sources', type=int, default=0, help='N128 (bsccm/decomp.py): shared head w0 + per-source delta heads + per-source FiLM; sources = BSCCM source-draw slides + S-BIAD452 samples; test cells = w0 + mean BSCCM FiLM (0 = off; needs --ext-ifc)')
ap.add_argument('--delta-l2', type=float, default=0.01, help='N128: L2 weight on the sum of squares of all per-source delta heads')
ap.add_argument('--panel-head', action='store_true')
ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
ap.add_argument('--dsu', type=float, default=0.0, help='N115: DSU feature-statistic perturbation (bsccm/dsu.py): probability per hooked --dsu-stages stage call per training forward (independent coins); training only (0 = off)')
ap.add_argument('--rnc', default='', help="N119: Rank-N-Contrast feature ordering (bsccm/rnc.py), 'w=W[,tau=T,dim=D,min_n=N]' (defaults tau 2, dim 128, min_n 8); training only ('' = off)")
ap.add_argument('--dsu-stages', default='3', help='N115: comma-separated timm ConvNeXt stage indices for --dsu')
ap.add_argument('--holdout-split', type=int, default=-1, help='N114: exclude SOURCE-draw rows of this split (0/1/2) from training and write their predictions to <out>/oof_preds.npz after training (-1 = off)')
ap.add_argument('--train-rows', default='', help='N116: .npy of global row indices; training rows = source rows in this set (lineage-specialist cascade); evaluation rows unchanged')
ap.add_argument('--shared-latent', default='', help='N131: masked marker autoencoder checkpoint (BSCCM_ae_cc.py) -> every target predicted as g(z_img), z_img = Linear(pooled features); + alignment to the frozen AE encoder ("" = off)')
ap.add_argument('--align-w', type=float, default=0.5, help='N131: weight of mean_d (z_img - stopgrad h(measured labels))^2 (cells with >= 1 measured AE input)')
ap.add_argument('--latent-dim', type=int, default=32, help='N131: latent dimension (must equal the AE checkpoint)')
ap.add_argument('--g-freeze-epochs', type=int, default=2, help='N131: decoder g (+ pooled-group read-out) frozen for the first N epochs')
ap.add_argument('--g-lr-mult', type=float, default=0.1, help='N131: decoder lr = lr x this once unfrozen')
ap.add_argument('--ext-cleanet', default='', help='N132: packed Cleanet A8 3-ch LF + 7-marker directory (bsccm/coexp.py; "" = off)')
ap.add_argument('--ext-cleanet-w', type=float, default=0.5, help='N132: loss weight of Cleanet A8 multi-instrument supervision')
ap.add_argument('--ext-cleanet-donors', default='HD PBMC,HD BM 1,HD BM 2', help='N132: comma-separated Cleanet donor names to train on')
ap.add_argument('--coexp-prior', default='', help='N132: frozen Cleanet within-lymphocyte co-expression prior JSON (bsccm/coexp.py; "" = off)')
ap.add_argument('--coexp-w', type=float, default=0.25, help='N132: weight of within-lymphocyte co-expression Pearson loss on unmeasured BSCCM targets')
ap.add_argument('--coexp-warmup', type=int, default=2, help='N132: epochs before enabling --coexp-prior loss')
ap.add_argument('--wf-gar', type=float, default=0.0, help='N134: within-FOV GAR centered MSE + cosine loss blend weight in [0,1] (requires --fov-batch > 0 and plain --head mse; 0 = off)')
ap.add_argument('--wf-cos', type=float, default=0.5, help='N137: cosine weight inside --wf-gar (0.0 = pure centered within-FOV MSE)')
ap.add_argument('--timm-drop-path', type=float, default=0.0, help='N137: stochastic depth drop_path_rate passed to timm.create_model (0.0 = off)')
ap.add_argument('--led-drop', type=float, default=0.0, help='N137: training-only random per-cell LED channel dropout prob in [0, 0.8), zeroing both data and SSL presence planes (0 = off)')
ap.add_argument('--ema', type=float, default=0.0, help='N134/N136: weight EMA decay in (0,1), evaluated and checkpointed (0 = off)')
ap.add_argument('--slide-coral', type=float, default=0.0, help='N136: within-draw multi-slide latent CORAL weight (0 = off)')
ap.add_argument('--fft-mix', type=float, default=0.0, help='N136: cross-slide low-frequency 2D-FFT amplitude mixing probability in [0,1] (0 = off)')
ap.add_argument('--fft-rad', type=int, default=12, help='N136: low-frequency radius (px in rfft2 grid) for --fft-mix')
ap.add_argument('--ht-tail', type=int, default=0, help='N136: unbiased Horvitz-Thompson upper-tail oversampling multiplier (>= 2; 0 = off)')
ap.add_argument('--lineage-w', type=float, default=0.0, help='N140: masked class-balanced binary focal BCE weight on 6-lineage head (0 = off)')
ap.add_argument('--lineage-auc-w', type=float, default=0.0, help='N140: within-slide pairwise AUROC surrogate loss weight on 6-lineage head (+reg mult) (0 = off)')
ap.add_argument('--ext-lin-w', type=float, default=0.0, help='N140: S-BIAD452 5-lineage mutually-exclusive CE weight on shared lineage head (requires --ext-ifc; 0 = off)')
ap.add_argument('--lin-compl-w', type=float, default=0.0, help='N142: 7-class (+Other/Eos) surrogate complementary softmax NLL weight on lineage head (0 = off)')
ap.add_argument('--lin-la-tau', type=float, default=0.0, help='N142: Menon logit-adjustment tau on source-draw lineage priors (0 = off)')
ap.add_argument('--lin-pos-w-cap', type=float, default=20.0, help='N142: max positive class weight cap on source lineage gates (default 20.0)')
ap.add_argument('--lin-reg-auc-mult', type=float, default=0.5, help='N142: multiplier on continuous reg within-slide AUROC loss relative to --lineage-auc-w (0.0 decouples reg)')
ap.add_argument('--head-mlp', type=int, default=0, help='N144: residual GELU-MLP hidden dim on shared latent reg and lin heads (0 = linear)')
ap.add_argument('--pair-mode', default='', choices=['', 'bag', 'b1_disjoint'], help='N145: bag/distribution matching mode on single-stain slides')
ap.add_argument('--pair-bag', default='1', choices=['1', '4', '16', 'fov', '64', '256', 'slide'], help='N145: bag size for --pair-mode bag')
ap.add_argument('--ext-lin-packs', default='', help='N146: comma-separated external lineage packs (bbbc045,guck) supervising shared lin head; empty = off')
ap.add_argument('--ext-lin-packs-w', type=float, default=0.0, help='N146: total loss weight across --ext-lin-packs (0 = off)')
ap.add_argument('--ext-cleanet-test-donors', default='', help='N149: comma-separated Cleanet held-out validation donors (never trained on)')
ap.add_argument('--ext-bbbc-val-donors', default='', help='N149: comma-separated BBBC045 held-out validation donors (excluded from training)')
ap.add_argument('--dataset-film', type=int, default=0, help='N149: per-dataset pooled-feature FiLM + lineage logit bias adapter (0 = off)')
ap.add_argument('--dataset-film-l2', type=float, default=1e-3, help='N149: L2 penalty weight on per-dataset FiLM gamma/beta parameters')
ap.add_argument('--ext-anneal', default='', choices=['', 'cosine'], help='N149: schedule multiplier for external dataset losses')
ap.add_argument('--ext-anneal-min', type=float, default=0.15, help='N149: final multiplier for --ext-anneal cosine')
ap.add_argument('--save-ext-eval', type=int, default=0, help='N149: evaluate and save held-out validation predictions across all external datasets')
ap.add_argument('--init-trunk-from', default='', help='N149: ckpt.pt from Stage-1 multi-corpus run -> load matching enc/reg/lin/c3/c10/dataset_adapter EMA weights')
ap.add_argument('--grad-ckpt', type=int, default=0, help='N151: enable gradient checkpointing on timm backbone (0 = off)')
ap.add_argument('--vit-img-size', type=int, default=0, help='N154: override native img_size for RoPE DINOv3/SuperBloom ViT backbones (0 = default)')
ap.add_argument('--wf-gar-targets', default='', help='N155: comma-separated target names to apply --wf-gar to ("" = all targets)')
ap.add_argument('--lin-consensus-gate', type=int, default=0, help='N159: marker-selective consensus FOV gate cleaning for sparse lymphocyte/baso markers (0 = off)')
ap.add_argument('--lin-reclaim-cd56', type=int, default=0, help='N160: reclaim CD56 within-FOV dim NK positives when --lin-consensus-gate 1 (0 = off)')
ap.add_argument('--lin-cosine-scale', type=float, default=0.0, help='N159: L2-normalized cosine classifier scale inside model[lin] only (0 = linear/ResMLP)')
ap.add_argument('--lin-hard-neg-tau', type=float, default=0.0, help='N159: temperature for hard-negative weighting inside within_slide_pairwise_auc_loss (0 = uniform)')
ap.add_argument('--lin-af-decorr', type=float, default=0.0, help='N159: weight on FOV-mean autofluorescence negative decorrelation loss for lymphocytes (0 = off)')
ap.add_argument('--lin-hier-w', type=float, default=0.0, help='N160: hierarchical coarse-to-fine HierLymphHead + external hierarchical CE weight (0 = off)')
ap.add_argument('--ext-cleanet-lin-w', type=float, default=0.0, help='N159: Cleanet A8 5-lineage mutually exclusive CE weight on model[lin] (requires --ext-cleanet; 0 = off)')
ap.add_argument('--lymph-supcon-w', type=float, default=0.0, help='N165: slide-safe multi-corpus lymphocyte SupCon weight (masks BSCCM-vs-BSCCM cross-class negatives; 0 = off)')
ap.add_argument('--lymph-ws-contrast-w', type=float, default=0.0, help='N165: within-slide hard-negative lymphocyte InfoNCE weight (0 = off)')
ap.add_argument('--lymph-con-tau', type=float, default=0.10, help='N165: cosine temperature tau for lymphocyte contrastive losses')
ap.add_argument('--lymph-queue-size', type=int, default=768, help='N165: ring buffer queue size for cross-batch lymphocyte contrastive anchors')
ap.add_argument('--reg-mask-only-glob', type=int, default=0, help='N168: mask ONLY_GLOB sparse-marker FOV spikes out of reg Mk during training (0 = off)')
ap.add_argument('--fov-re-targets', default='', help='N168: comma-separated target names to apply --fov-re to ("" = all targets)')
ap.add_argument('--lin-pseudo', default='', help='N169: comma-separated source-draw teacher npz (G, L) for KL distillation into model[lin] ("" = off)')
ap.add_argument('--lin-pseudo-w', type=float, default=0.35, help='N169: weight on teacher KL distillation into model[lin]')
ap.add_argument('--lin-pseudo-tau', type=float, default=2.0, help='N169: temperature for teacher-student KL distillation into model[lin]')
ap.add_argument('--vit-pool', default='', help='N170: override ViT global_pool (e.g. token for DINOv3/SuperBloom-L; "" = default)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
if not np.isfinite(a.morph_w) or a.morph_w < 0: ap.error('--morph-w must be finite and nonnegative')
MORPH = a.morph_w > 0
if MORPH and (not a.morph_aux or a.protocol not in ('b1to0', 'b0to1') or a.include_gs):
    ap.error('--morph-w > 0 requires --morph-aux FILE, a single training draw and --include-gs 0')
if not np.isfinite(a.phys_aug) or not 0 <= a.phys_aug <= 1: ap.error('--phys-aug must be in [0,1]')
if not np.isfinite(a.consist) or a.consist < 0: ap.error('--consist must be nonnegative')
if a.consist > 0 and a.phys_aug == 0: ap.error('--consist requires --phys-aug > 0')
for _key in ('hl_mse', 'gate_w', 'fov_re', 're_shrink', 'pair_loss', 'w_autofl'):
    if not np.isfinite(getattr(a, _key)) or getattr(a, _key) < 0: ap.error(f'--{_key.replace("_", "-")} must be finite and nonnegative')
if not np.isfinite(a.pos_q) or not 0 < a.pos_q < 1: ap.error('--pos-q must be in (0,1)')
if a.fov_batch < 0: ap.error('--fov-batch must be nonnegative')
if a.panel_head and a.head != 'mse': ap.error('--panel-head requires --head mse')
if a.head == 'hlgauss' and a.fov_re: ap.error('HL-Gauss and FOV readout adapters are separate arms; combine with pair loss instead')
NNEW = a.head != 'mse' or a.panel_head or a.fov_re > 0 or a.pair_loss > 0 or a.fov_batch > 0 or a.w_autofl != 1 or a.pearson_w > 0
if NNEW:
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('N060--N062 require a single training draw')
    if a.include_gs or a.dann > 0 or a.adabn: ap.error('N060--N062 source-only requires --include-gs 0 --dann 0 --adabn 0')
DENSE = bool(a.dense_aux)
if DENSE:
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('--dense-aux requires a single training draw: b1to0 or b0to1')
    if a.include_gs or a.dann > 0 or a.adabn: ap.error('--dense-aux source-only requires --include-gs 0 --dann 0 --adabn 0')
    if not np.isfinite(a.dense_w) or a.dense_w < 0: ap.error('--dense-w must be finite and nonnegative')
    if a.dense_width < 1: ap.error('--dense-width must be positive')
    if a.diag_aug > 0: ap.error('--dense-aux with --diag-aug: fluorescence crops are offset from LF by a per-channel instrument shift (N074 red-team MAJOR-1, reproduced) -> reflected views would get contradictory targets')
    if not (a.arch.startswith('resnet') or a.arch == 'cytoland'):
        ap.error('--dense-aux requires a supported NCHW pre-pool spatial map (resnet family or cytoland); token-only dinov3/dinobloom unsupported')
    from bsccm.dense_aux import DenseDecoder, DenseTargets, pooled_with_spatial, roll_batch, align_target, dense_mse
_EXT_VIT_ARCHS = ('superbloom_l', 'dinobloom_l')
EXT = bool(a.ext_ifc)
if EXT:
    if a.adabn: ap.error('--ext-ifc is incompatible with --adabn (source-specific BN statistics)')
    if not ((a.arch in ('resnet50', 'convnext_base', 'convnext_large') and a.init_ssl) or a.arch in _EXT_VIT_ARCHS) or a.channels != 'all' or a.phase != 1:   # N128/N132/N151
        ap.error('--ext-ifc requires --arch resnet50|convnext_base|convnext_large --init-ssl PATH (or superbloom_l|dinobloom_l) --channels all --phase 1')
    if a.head != 'mse' or a.panel_head:
        ap.error('--ext-ifc requires the unchanged linear --head mse without --panel-head')
    if not np.isfinite(a.ext_w) or a.ext_w < 0: ap.error('--ext-w must be finite and nonnegative')
EXT_CL = bool(a.ext_cleanet)   # N132
if EXT_CL:
    if a.adabn or a.include_gs or a.dann > 0 or a.decomp_sources or a.shared_latent:
        ap.error('--ext-cleanet is incompatible with --adabn/--include-gs/--dann/--decomp-sources/--shared-latent')
    if not ((a.arch in ('convnext_base', 'convnext_large') and a.init_ssl) or a.arch in _EXT_VIT_ARCHS) or a.channels != 'all' or a.phase != 1:
        ap.error('--ext-cleanet requires --arch convnext_base|convnext_large --init-ssl PATH (or superbloom_l|dinobloom_l) --channels all --phase 1')
    if a.head != 'mse' or a.panel_head:
        ap.error('--ext-cleanet requires plain linear or ResMLP --head mse without --panel-head')
    if not np.isfinite(a.ext_cleanet_w) or a.ext_cleanet_w < 0: ap.error('--ext-cleanet-w must be finite and nonnegative')
COEXP = bool(a.coexp_prior)   # N132
if COEXP:
    if a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn or a.shared_latent or a.decomp_sources:
        ap.error('--coexp-prior requires single-draw source-only plain recipe (b1to0|b0to1, no gs/dann/adabn/shared-latent/decomp)')
    if not np.isfinite(a.coexp_w) or a.coexp_w < 0: ap.error('--coexp-w must be finite and nonnegative')
    if a.coexp_warmup < 0: ap.error('--coexp-warmup must be nonnegative')
WF_GAR = a.wf_gar > 0   # N134
if WF_GAR:
    if not (np.isfinite(a.wf_gar) and 0.0 < a.wf_gar <= 1.0): ap.error('--wf-gar must be in (0, 1]')
    if not (np.isfinite(a.wf_cos) and a.wf_cos >= 0.0): ap.error('--wf-cos must be finite and nonnegative')
    if a.fov_batch <= 0 or a.head != 'mse' or a.panel_head or a.fov_re > 0:
        ap.error('--wf-gar requires --fov-batch > 0 and plain --head mse without --panel-head / --fov-re')
if a.wf_gar_targets and not WF_GAR:
    ap.error('--wf-gar-targets requires --wf-gar > 0')
if a.vit_img_size < 0:
    ap.error('--vit-img-size must be >= 0')
if a.vit_img_size > 0 and (a.arch not in ('superbloom_l', 'dinov3_s', 'dinov3_b') or a.vit_img_size % 16 != 0):
    ap.error('--vit-img-size > 0 requires superbloom_l|dinov3_s|dinov3_b and must be divisible by 16')
if not (np.isfinite(a.timm_drop_path) and 0.0 <= a.timm_drop_path < 1.0):
    ap.error('--timm-drop-path must be in [0, 1)')
if not (np.isfinite(a.led_drop) and 0.0 <= a.led_drop < 0.8):
    ap.error('--led-drop must be in [0, 0.8)')
if a.ema != 0.0 and not (np.isfinite(a.ema) and 0.0 < a.ema < 1.0):
    ap.error('--ema must be 0 (off) or in (0, 1)')
SLIDE_INV = (a.slide_coral > 0) or (a.fft_mix > 0)   # N136
if a.slide_coral < 0 or not np.isfinite(a.slide_coral): ap.error('--slide-coral must be finite and nonnegative')
if not (np.isfinite(a.fft_mix) and 0.0 <= a.fft_mix <= 1.0): ap.error('--fft-mix must be in [0, 1]')
if a.fft_rad < 1: ap.error('--fft-rad must be >= 1')
if a.ht_tail < 0 or a.ht_tail == 1: ap.error('--ht-tail must be 0 (off) or >= 2')
if SLIDE_INV or a.ht_tail > 0:
    if a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn:
        ap.error('--slide-coral / --fft-mix / --ht-tail require single-draw source-only protocol (b1to0|b0to1, no gs/dann/adabn)')
if a.ht_tail > 0 and (a.fov_batch > 0 or a.tail_weight > 0 or a.field_balance):
    ap.error('--ht-tail cannot be combined with --fov-batch / --tail-weight / --field-balance')
if WF_GAR or a.ema > 0 or SLIDE_INV or a.ht_tail > 0:
    from bsccm.n133_portfolio import within_fov_gar_loss, ModelEMA, slide_coral_loss, fft_style_mix, compute_ht_tail_mask, HorvitzThompsonTailSampler
LIN = (a.lineage_w > 0) or (a.lineage_auc_w > 0) or (a.lin_compl_w > 0)   # N140/N142
if a.lineage_w < 0 or not np.isfinite(a.lineage_w): ap.error('--lineage-w must be finite and nonnegative')
if a.lineage_auc_w < 0 or not np.isfinite(a.lineage_auc_w): ap.error('--lineage-auc-w must be finite and nonnegative')
if a.lin_compl_w < 0 or not np.isfinite(a.lin_compl_w): ap.error('--lin-compl-w must be finite and nonnegative')
if a.lin_la_tau < 0 or not np.isfinite(a.lin_la_tau): ap.error('--lin-la-tau must be finite and nonnegative')
if a.lin_pos_w_cap < 1.0 or not np.isfinite(a.lin_pos_w_cap): ap.error('--lin-pos-w-cap must be >= 1.0')
if a.lin_reg_auc_mult < 0 or not np.isfinite(a.lin_reg_auc_mult): ap.error('--lin-reg-auc-mult must be finite and nonnegative')
if a.ext_lin_w < 0 or not np.isfinite(a.ext_lin_w): ap.error('--ext-lin-w must be finite and nonnegative')
if a.ext_lin_w > 0 and (not EXT or not LIN): ap.error('--ext-lin-w > 0 requires --ext-ifc and lineage head active')
if a.ext_cleanet_lin_w < 0 or not np.isfinite(a.ext_cleanet_lin_w): ap.error('--ext-cleanet-lin-w must be finite and nonnegative')
if a.ext_cleanet_lin_w > 0 and (not EXT_CL or not LIN): ap.error('--ext-cleanet-lin-w > 0 requires --ext-cleanet and lineage head active')
for _lk in ('lin_cosine_scale', 'lin_hard_neg_tau', 'lin_af_decorr', 'lin_hier_w'):
    if getattr(a, _lk) < 0 or not np.isfinite(getattr(a, _lk)): ap.error(f'--{_lk.replace("_", "-")} must be finite and nonnegative')
if a.lin_hier_w > 0 and a.lin_compl_w > 0: ap.error('--lin-hier-w cannot be combined with --lin-compl-w')
if a.lin_hier_w > 0 and not LIN: ap.error('--lin-hier-w requires --lineage-w or --lineage-auc-w active')
if a.head_mlp < 0: ap.error('--head-mlp must be >= 0')
if a.head_mlp > 0 and (bool(a.decomp_sources) or a.head != 'mse' or a.panel_head):
    ap.error('--head-mlp requires --head mse without --panel-head / --decomp-sources')
if a.head_mlp > 0 or LIN:
    from bsccm.lineage import ResMLPHead
if a.vit_pool not in ('', 'token', 'avg'): ap.error('--vit-pool must be "", "token", or "avg"')
if a.reg_mask_only_glob and (not LIN or not a.lin_consensus_gate):
    ap.error('--reg-mask-only-glob requires --lin-consensus-gate 1 and active lineage head')
if a.fov_re_targets and a.fov_re <= 0:
    ap.error('--fov-re-targets requires --fov-re > 0')
if not np.isfinite(a.lin_pseudo_w) or a.lin_pseudo_w < 0: ap.error('--lin-pseudo-w must be finite and nonnegative')
if not np.isfinite(a.lin_pseudo_tau) or a.lin_pseudo_tau <= 0: ap.error('--lin-pseudo-tau must be > 0')
if a.lin_pseudo and (not LIN or a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn):
    ap.error('--lin-pseudo requires active lineage head and single-draw source-only protocol (b1to0|b0to1)')
if LIN:
    if a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn or a.head != 'mse' or a.panel_head:
        ap.error('--lineage-w / --lineage-auc-w / --lin-compl-w require single-draw source-only plain --head mse')
    from bsccm.lineage import (
        LINEAGE_NAMES, LINEAGE_MARKERS, compute_bsccm_lineage_gates, compute_ifc_lineage_labels,
        apply_ifc_lineage_labels, masked_focal_bce, within_slide_pairwise_auc_loss, ext_lineage_ce,
        multilabel_logit_adjusted_focal, complementary_lineage_nll,
        CosineResMLPHead, HierLymphHead, hier_ext_loss, neg_autofl_decorr_loss, compute_cleanet_lineage_labels,
    )
EXT_LP = bool(a.ext_lin_packs)   # N146 / N149
if not np.isfinite(a.ext_lin_packs_w) or a.ext_lin_packs_w < 0: ap.error('--ext-lin-packs-w must be finite and nonnegative')
if EXT_LP:
    if a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn or not LIN or a.decomp_sources or a.head != 'mse' or a.panel_head or not ((a.arch in ('convnext_base', 'convnext_large') and a.init_ssl) or a.arch in _EXT_VIT_ARCHS) or a.channels != 'all' or a.phase != 1:
        ap.error('--ext-lin-packs requires ConvNeXt+SSL or superbloom_l/dinobloom_l single-draw LIN recipe (no gs/dann/adabn/decomp-sources)')
    from bsccm.ext_lineage import PACK_SPECS, ExtLineagePack, prep_and_augment, masked_ext_lineage_ce
    if a.arch not in _EXT_VIT_ARCHS:
        from bsccm.decomp import convnext_ifc_stem, init_convnext_ifc_stem, convnext_ifc_features
if EXT_CL and a.ext_cleanet_lin_w > 0:
    from bsccm.ext_lineage import masked_ext_lineage_ce
if a.dataset_film:
    if a.decomp_sources or a.shared_latent or a.panel_head:
        ap.error('--dataset-film cannot be combined with --decomp-sources / --shared-latent / --panel-head')
    from bsccm.dataset_adapter import DatasetAdapter
LYMPH_CON = (a.lymph_supcon_w > 0) or (a.lymph_ws_contrast_w > 0)
if LYMPH_CON:
    if not LIN:
        ap.error('--lymph-supcon-w / --lymph-ws-contrast-w require --lineage-w / LIN recipe')
    if a.lymph_supcon_w > 0 and ((EXT and a.ext_lin_w <= 0) or (EXT_CL and a.ext_cleanet_lin_w <= 0)):
        ap.error('--lymph-supcon-w > 0 with external datasets requires --ext-lin-w > 0 and --ext-cleanet-lin-w > 0')
    from bsccm.lymph_contrast import (
        LymphProjHead, LymphFeatureQueue, cross_corpus_lymph_supcon, within_slide_lymph_contrast,
    )
DECOMP = bool(a.decomp_sources)   # N128 stage 2
if DECOMP:
    if not EXT or a.protocol not in ('b1to0', 'b0to1') or a.include_gs: ap.error('--decomp-sources requires --ext-ifc, a single source draw (b1to0/b0to1) and --include-gs 0')
    if getattr(a, 'shared_latent', ''): ap.error('--decomp-sources cannot be combined with --shared-latent (N131)')
    if NNEW or DENSE or MORPH or a.aux_label or a.pseudo or a.dann > 0 or a.rnc or a.dsu > 0 or a.consist > 0 or a.censor_loss or a.dual_zoom > 1 or a.init_full or a.bottleneck or a.bottleneck_init:
        ap.error('--decomp-sources: plain MSE + --ext-ifc recipe only (no N060-N062 heads, dense/morph/aux/pseudo/dann/rnc/dsu/consist/censor-loss/dual-zoom/init-full/bottleneck)')
    if a.decomp_sources != 1: ap.error('--decomp-sources must be 0 (off) or 1')
    if not (np.isfinite(a.delta_l2) and a.delta_l2 >= 0): ap.error('--delta-l2 must be finite and nonnegative')
elif a.delta_l2 != 0.01: ap.error('--delta-l2 requires --decomp-sources 1')
DEVICE = a.device
PHYS = a.phys_aug > 0
if PHYS:
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('N041 requires a single source draw: --protocol b1to0 or b0to1')
    if a.include_gs or a.dann > 0 or a.adabn: ap.error('N041 source-only requires --include-gs 0 --dann 0 --adabn 0')
T = np.load(os.path.join(W, a.targets)); names = list(T['names']); K = len(names)
Y, Mk, c3, c10, sp, b = T['Y'], T['mask'], T['cls3'], T['cls10'], T['split'], T['batch']
has = Mk.any(1) | (c3 >= 0)
if not a.include_gs: has &= T['hist_row'] < 0   # keep the 15,712 GS cells (label: autofl only) out of LF training -> clean GS autofl test
if a.protocol == 'fov': tr = (sp == 0) & has; ev = (sp == 2) & has
elif a.protocol == 'b1to0': tr = (b == 1) & has; ev = (b == 0) & (sp == 2) & has
elif a.protocol == 'b0to1': tr = (b == 0) & has; ev = (b == 1) & (sp == 2) & has
else: raise SystemExit('protocol?')
tr, ev = np.where(tr)[0], np.where(ev)[0]
if not (np.isfinite(a.dsu) and 0 <= a.dsu <= 1): ap.error('--dsu must be in [0, 1]')   # N114-N116 gate XF6
RNC = dict(w=0.0, tau=2.0, dim=128, min_n=8)   # N119
if a.rnc:
    for _kv in a.rnc.split(','):
        _k, _, _v = _kv.partition('=')
        if _k not in RNC or not _v: ap.error(f'--rnc: bad item {_kv!r} (keys w, tau, dim, min_n)')
        RNC[_k] = int(_v) if _k in ('dim', 'min_n') else float(_v)
    if not (np.isfinite(RNC['w']) and RNC['w'] > 0 and np.isfinite(RNC['tau']) and RNC['tau'] > 0 and RNC['dim'] >= 1 and RNC['min_n'] >= 2):
        ap.error(f'--rnc: need w > 0, tau > 0, dim >= 1, min_n >= 2 (got {RNC})')
if a.dsu > 0 or a.holdout_split >= 0 or a.train_rows or a.rnc:   # N114-N116 (+ N119 --rnc): single-source, plain supervised fine-tunes only (gate r1 XF3, r2 XF1/XF2/XF6/XF7)
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('--dsu / --holdout-split / --train-rows require a single source draw: b1to0 or b0to1')
    if a.include_gs or a.dann > 0 or a.adabn: ap.error('--dsu / --holdout-split / --train-rows are source-only: require --include-gs 0 --dann 0 --adabn 0')
    if a.init_full or a.morph_aux or a.dense_aux or a.ext_ifc or a.pseudo or a.phys_aug > 0 or a.aux_label:
        ap.error('--dsu / --holdout-split / --train-rows: no --init-full / --morph-aux / --dense-aux / --ext-ifc / --pseudo / --phys-aug / --aux-label')
if a.holdout_split >= 0 and a.diag_tta: ap.error('--holdout-split: OOF dump does not apply --diag-tta (gate AF2)')
if a.holdout_split not in (-1, 0, 1, 2): ap.error('--holdout-split must be -1 (off), 0, 1 or 2')
if a.holdout_split >= 0 and a.train_rows: ap.error('--holdout-split and --train-rows cannot be combined (a row manifest may depend on held-out labels; gate r3 XF3)')
if a.train_rows:   # N116: restrict training to a precomputed row subset (e.g. source cells gated as one predicted lineage)
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('--train-rows requires a single source draw: b1to0 or b0to1')
    _keep = np.load(a.train_rows); assert _keep.ndim == 1 and np.issubdtype(_keep.dtype, np.integer), 'train-rows: 1-d integer array'
    if np.isin(_keep, ev).any(): ap.error('--train-rows contains evaluation rows')
    _src = np.isin(_keep, tr)
    if not _src.all(): ap.error(f'--train-rows: {int((~_src).sum())} rows are not training-draw rows of this protocol')
    TRAIN_ROWS_SHA = __import__('hashlib').sha256(np.sort(_keep).astype(np.int64).tobytes()).hexdigest()
    tr = tr[np.isin(tr, _keep)]; print(f'N116 train rows {a.train_rows}: {len(tr)} training rows (sha {TRAIN_ROWS_SHA[:12]})', flush=True)
SHARED = bool(a.shared_latent)   # N131
if SHARED:
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('--shared-latent requires a single source draw: b1to0 or b0to1 (the AE saw that draw only)')
    if a.include_gs or a.dann > 0 or a.adabn: ap.error('--shared-latent is source-only: requires --include-gs 0 --dann 0 --adabn 0')
    if NNEW or DENSE or EXT or MORPH or a.aux_label or a.pseudo or a.phys_aug > 0 or a.consist > 0 or a.rnc or a.dsu > 0 or a.censor_loss:
        ap.error('--shared-latent: plain MSE recipe only (no --head/--panel-head/--fov-re/--pair-loss/--fov-batch/--w-autofl/--pearson-w, dense/ext/morph/aux/pseudo/phys-aug/consist/rnc/dsu/censor-loss)')
    if a.init_full or a.holdout_split >= 0 or a.train_rows or a.bottleneck or a.bottleneck_init or a.dual_zoom > 1 or a.enc_lr_mult != 1.0:
        ap.error('--shared-latent: no --init-full / --holdout-split / --train-rows / --bottleneck / --dual-zoom / --enc-lr-mult')
    if getattr(a, 'decomp_sources', ''): ap.error('--shared-latent cannot be combined with --decomp-sources (N128)')
    if not (np.isfinite(a.align_w) and a.align_w >= 0): ap.error('--align-w must be finite and nonnegative')
    if a.latent_dim < 1: ap.error('--latent-dim must be positive')
    if not 0 <= a.g_freeze_epochs <= a.epochs: ap.error('--g-freeze-epochs must be in [0, --epochs]')
    if not (np.isfinite(a.g_lr_mult) and a.g_lr_mult > 0): ap.error('--g-lr-mult must be finite and positive')
elif (a.align_w, a.latent_dim, a.g_freeze_epochs, a.g_lr_mult) != (0.5, 32, 2, 0.1):
    ap.error('--align-w / --latent-dim / --g-freeze-epochs / --g-lr-mult require --shared-latent')
OOF = None
if a.holdout_split >= 0:   # N114: source-draw out-of-fold rows for a source-fitted stacked readout (target draw untouched)
    if a.protocol not in ('b1to0', 'b0to1'): ap.error('--holdout-split requires a single source draw: b1to0 or b0to1')
    if a.train_panel or a.max_train or a.dump_train_preds or a.dump_features: ap.error('--holdout-split: no --train-panel / --max-train / dumps')
    OOF = tr[sp[tr] == a.holdout_split]; tr = tr[sp[tr] != a.holdout_split]
    assert len(np.intersect1d(OOF, tr)) == 0 and len(np.intersect1d(OOF, ev)) == 0
    if len(OOF) == 0 or len(tr) == 0: ap.error('--holdout-split leaves an empty OOF or training set (gate XF4)')
    print(f'N114 holdout split {a.holdout_split}: {len(OOF)} source rows held out', flush=True)
if a.train_panel:   # N076: multi-marker fine-tune = training-draw cells of the given antibody conditions only (evaluation rows unchanged)
    import pandas as _pd; _ab = _pd.read_parquet(os.path.join(W, 'bsccm_index.parquet'), columns=['antibodies']).antibodies.to_numpy()
    tr = tr[np.isin(_ab[tr], a.train_panel.split(','))]; print(f'N076 train panel {a.train_panel}: {len(tr)} training rows', flush=True)
PAIR_MODE = bool(a.pair_mode)
if PAIR_MODE:
    if a.protocol not in ('b1to0', 'b0to1') or a.include_gs or a.dann > 0 or a.adabn or a.head != 'mse' or a.panel_head:
        ap.error('--pair-mode requires single-draw source-only plain --head mse')
    if (NNEW or DENSE or EXT or EXT_CL or COEXP or WF_GAR or SLIDE_INV or a.ht_tail > 0 or LIN
            or DECOMP or MORPH or PHYS or a.consist > 0 or a.pseudo or a.aux_label or a.censor_loss
            or a.tail_weight > 0 or a.field_balance or a.rnc or a.dsu > 0 or a.holdout_split >= 0
            or a.train_rows or a.train_panel or a.max_train or a.shared_latent or a.head_mlp > 0):
        ap.error('--pair-mode supports only the plain recipe without auxiliary heads/losses/samplers')
if a.max_train: tr = np.random.default_rng(0).permutation(tr)[:a.max_train]
if DENSE:
    dense_targets = DenseTargets(a.dense_aux, tr, b, sp, os.path.join(W, 'bsccm_index.parquet'))
PAIR_PLAN = None; PAIR_TENSORS = None
if PAIR_MODE:
    from bsccm.pairing import build_bsccm_bags, BagBatchSampler, prepare_pairing_tensors, bag_ot_loss
    PAIR_PLAN = build_bsccm_bags(tr, Y, Mk, T['slide'], T['fov'], a.pair_mode, a.pair_bag, seed=a.seed, bs=a.bs)
    tr = PAIR_PLAN.train_rows
    PAIR_TENSORS = prepare_pairing_tensors(PAIR_PLAN, DEVICE)
    print('N145 pairing plan:', json.dumps(PAIR_PLAN.meta), flush=True)
print(f'train {len(tr)} eval {len(ev)} protocol {a.protocol}', flush=True)
if len(tr) < a.bs: ap.error('--max-train / source rows must supply at least one full batch')
from bsccm.heads import HLGauss, TwoPart, PanelHead, TrainAdapters, FOVBatchSampler, masked_mean, pair_difference_loss
SETUP = None
if NNEW:
    import hashlib
    if K != 13: ap.error('N060--N062 require 13 targets')
    # Only tr enters statistics, fingerprints, adapter tables, or FOV sampling.
    _source = hashlib.sha256()
    for _arr in (tr, Y[tr], Mk[tr], T['slide'][tr], T['fov'][tr]):
        _source.update(np.ascontiguousarray(_arr).tobytes())
    SETUP = {'version': 1, 'source_sha256': _source.hexdigest(),
             'counts': Mk[tr].sum(0).tolist(), 'names': [str(n) for n in names]}
    _, _fi = np.unique(np.stack([T['slide'][tr], T['fov'][tr]], 1), axis=0, return_inverse=True)
    FOV_INDEX = torch.full((len(Y),), -1, dtype=torch.long, device=DEVICE)
    FOV_INDEX[torch.as_tensor(tr, device=DEVICE)] = torch.as_tensor(_fi, device=DEVICE)
    TARGET_WEIGHT = torch.ones(K, device=DEVICE); TARGET_WEIGHT[names.index('autofl')] = a.w_autofl
WF_GAR_MASK = None
if WF_GAR and a.wf_gar_targets:
    _wft = [t.strip() for t in a.wf_gar_targets.split(',') if t.strip()]
    _unknown_wft = [t for t in _wft if t not in names]
    if _unknown_wft:
        ap.error(f'--wf-gar-targets unknown targets: {_unknown_wft}')
    WF_GAR_MASK = torch.tensor([n in _wft for n in names], dtype=torch.bool, device=DEVICE)
    print(f'N155 selective wf_gar targets: {_wft}', flush=True)
nin = len(chan_list(a.channels)) + a.phase
Wt_ = np.ones(Y.shape, np.float32)
if a.tail_weight > 0:   # fine-grained: up-weight rare marker values (density^-alpha in 60 bins over [-4, 4], per batch x target, clipped [.2, 10], mean 1)
    edges = np.linspace(-4, 4, 61)
    for j in range(K):
        for bb in (0, 1):
            m_tr = np.zeros(len(Y), bool); m_tr[tr] = True; sel = m_tr & Mk[:, j] & (b == bb)
            if sel.sum() < 100: continue
            h, _ = np.histogram(np.clip(Y[sel, j], -4, 4), edges); dens = (h + 1) / (h.sum() + len(h))
            allsel = Mk[:, j] & (b == bb); idx = np.clip(np.digitize(np.clip(Y[allsel, j], -4, 4), edges) - 1, 0, 59)
            w = np.clip(dens[idx] ** (-a.tail_weight), 0.2, 10.0); w = w / w[m_tr[allsel]].mean(); Wt_[allsel, j] = w
if a.field_balance:   # N100: w = N_j / (F_j * n_fj) for measured training cells (n_fj = measured cells of target j in the cell's field)
    if a.tail_weight > 0: ap.error('--field-balance is not combinable with --tail-weight')
    _fkey = T['slide'][tr].astype(np.int64) * 1_000_000 + T['fov'][tr].astype(np.int64)
    for j in range(K):
        _sel = Mk[tr, j]
        if not _sel.any(): continue
        _, _inv, _cnt = np.unique(_fkey[_sel], return_inverse=True, return_counts=True)
        _w = 1.0 / _cnt[_inv]; Wt_[tr[_sel], j] = (_w / _w.mean()).astype(np.float32)
    print('N100 field balance: weight range per target', [(names[j], round(float(Wt_[tr[Mk[tr, j]], j].min()), 3), round(float(Wt_[tr[Mk[tr, j]], j].max()), 3)) for j in range(K) if Mk[tr, j].any()], flush=True)
HT_TAIL_MASK = None; HT_ROW_W = None; HT_META = None
if a.ht_tail > 0:   # N136: unbiased Horvitz-Thompson upper-tail oversampling (strictly on tr)
    HT_TAIL_MASK, HT_META = compute_ht_tail_mask(Y, Mk, tr, names, q=0.98)
    Wt_[tr[HT_TAIL_MASK], :] *= (1.0 / float(a.ht_tail))
    HT_ROW_W = torch.ones(len(Y), dtype=torch.float32, device=DEVICE)
    HT_ROW_W[torch.as_tensor(tr[HT_TAIL_MASK], device=DEVICE)] = 1.0 / float(a.ht_tail)
    print(f'N136 HT-tail mult={a.ht_tail}: {int(HT_TAIL_MASK.sum())}/{len(tr)} ({HT_TAIL_MASK.mean():.2%}) source tail cells', flush=True)
SLIDE_INDEX_TR = None; FFT_GEN = None
if SLIDE_INV:   # N136: source-draw-only slide IDs for multi-slide CORAL and cross-slide 2D-FFT style mixing
    _us_tr, _si_tr = np.unique(T['slide'][tr], return_inverse=True)
    SLIDE_INDEX_TR = torch.full((len(Y),), -1, dtype=torch.long, device=DEVICE)
    SLIDE_INDEX_TR[torch.as_tensor(tr, device=DEVICE)] = torch.as_tensor(_si_tr, device=DEVICE)
    FFT_GEN = torch.Generator().manual_seed(a.seed + 13650)
    print(f'N136 slide invariance: {len(_us_tr)} source slides, slide_coral={a.slide_coral}, fft_mix={a.fft_mix} (rad={a.fft_rad})', flush=True)
LIN_Y = None; LIN_M = None; LIN_PW = None; LIN_PI = None; LIN_PI7 = None; LIN_REG_COLS = None; LIN_META = None; AF_FOV_TR = None; LIN_PY = None; LIN_PM = None
if LIN:   # N140/N142/N159/N168: strictly source-draw 6-lineage binary gates
    _gate_res = compute_bsccm_lineage_gates(
        Y, Mk, tr, names, seed=a.seed, pos_w_cap=a.lin_pos_w_cap,
        fov=T['fov'], consensus_fov_mask=bool(a.lin_consensus_gate), reclaim_cd56=bool(a.lin_reclaim_cd56),
        return_only_glob=bool(a.reg_mask_only_glob),
    )
    if a.reg_mask_only_glob:
        _ly, _lm, _lpw, _lcols, LIN_META, _og_mask = _gate_res
        Mk = Mk.copy()
        _og_cnts = {}
        for _ci, _jreg in enumerate(_lcols):
            if str(names[_jreg]) in ('single:CD3', 'single:CD19', 'single:CD56', 'single:CD123'):
                _og_rows = _og_mask[:, _ci]
                Mk[_og_rows, _jreg] = False
                _og_cnts[str(names[_jreg])] = int(_og_rows.sum())
        print('N168 reg_mask_only_glob masked source-draw spikes:', _og_cnts, flush=True)
    else:
        _ly, _lm, _lpw, _lcols, LIN_META = _gate_res
    LIN_Y = torch.as_tensor(_ly, dtype=torch.float32, device=DEVICE)
    LIN_M = torch.as_tensor(_lm, dtype=torch.bool, device=DEVICE)
    LIN_PW = torch.as_tensor(_lpw, dtype=torch.float32, device=DEVICE)
    _lpi = np.array([LIN_META[nm]['prev'] for nm in LINEAGE_NAMES], dtype=np.float32)
    LIN_PI = torch.as_tensor(_lpi, dtype=torch.float32, device=DEVICE)
    _denom = float(max(_lpi.sum() + 0.05, 1.05))
    _lpi7 = np.r_[_lpi / _denom, max(1.0 - float(_lpi.sum()) / _denom, 0.05 / _denom)].astype(np.float32)
    LIN_PI7 = torch.as_tensor(_lpi7, dtype=torch.float32, device=DEVICE)
    LIN_REG_COLS = torch.as_tensor(_lcols, dtype=torch.long, device=DEVICE)
    if a.lin_af_decorr > 0:
        import pandas as _pd
        _j_af = [str(n) for n in names].index('autofl')
        _af_fov = np.full(len(Y), np.nan, dtype=np.float32)
        _af_v = Mk[tr, _j_af] & np.isfinite(Y[tr, _j_af])
        _tr_af = tr[_af_v]
        _s_af = _pd.Series(Y[_tr_af, _j_af].astype(np.float64))
        _fov_af = T['fov'][_tr_af]
        _cnt_af = _s_af.groupby(_fov_af).transform('count').to_numpy()
        _mean_af = _s_af.groupby(_fov_af).transform('mean').to_numpy()
        _af_fov[_tr_af] = np.where(_cnt_af >= 3, _mean_af, Y[_tr_af, _j_af]).astype(np.float32)
        AF_FOV_TR = torch.as_tensor(_af_fov, dtype=torch.float32, device=DEVICE)
    print('N140/N142/N159 source lineage gates:', {k: (v['n_pos'], v['n_neg'], v.get('n_masked_only_glob', 0), v.get('n_masked_only_wf', 0), round(v['pos_weight'], 2), round(v['prev'], 3)) for k, v in LIN_META.items()}, flush=True)
    if a.lin_pseudo:   # N169: strictly source-draw teacher logit KL distillation into model['lin']
        _lps = [np.load(f) for f in a.lin_pseudo.split(',')]
        _lg0 = _lps[0]['G']
        for _q in _lps:
            if _q['G'].ndim != 1 or not np.issubdtype(_q['G'].dtype, np.integer) or len(np.unique(_q['G'])) != len(_q['G']) or _q['G'].min() < 0 or _q['G'].max() >= len(Y):
                raise SystemExit('lin-pseudo G invalid')
            if not np.array_equal(_q['G'], _lg0):
                raise SystemExit('lin-pseudo G sets differ')
            if _q['L'].shape != (len(_lg0), 6) or not np.isfinite(_q['L']).all():
                raise SystemExit('lin-pseudo L wrong shape or non-finite')
        if not (np.isin(tr, _lg0).all() and len(np.unique(b[_lg0])) == 1 and b[_lg0[0]] == b[tr[0]] and (T['hist_row'][_lg0] < 0).all()):
            raise SystemExit('lin-pseudo must cover tr, single source draw, no Giemsa')
        _lpy = np.zeros((len(Y), 6), dtype=np.float32)
        _lpy[_lg0] = np.mean([_q['L'].astype(np.float32) for _q in _lps], axis=0)
        _lpm = np.zeros(len(Y), dtype=bool); _lpm[_lg0] = True
        LIN_PY = torch.as_tensor(_lpy, dtype=torch.float32, device=DEVICE)
        LIN_PM = torch.as_tensor(_lpm, dtype=torch.bool, device=DEVICE)
        print(f'N169 lin_pseudo: {len(_lps)} teacher(s), {int(_lpm[tr].sum())}/{len(tr)} source rows covered, w={a.lin_pseudo_w}, tau={a.lin_pseudo_tau}', flush=True)
_Y_tr_lab = Y
if a.pair_mode == 'b1_disjoint':   # N145: wipe image-row labels in training tensor so only label-half quantiles can enter loss
    _Y_tr_lab = Y.copy(); _Y_tr_lab[tr] = 0.0
LAB = {'Y': _Y_tr_lab, 'M': Mk, 'c3': c3.astype(np.int64), 'c10': c10.astype(np.int64), 'W': Wt_}
if a.censor_loss:   # N073: carried as the first extra batch element (pz[0]); --pseudo also uses pz -> not combinable
    if a.pseudo: ap.error('--censor-loss is not combinable with --pseudo')
    LAB['C'] = T['censored'].astype(bool)
AUX = bool(a.aux_label)
if AUX:   # N075 label separation (Wei et al. 2023): appended after 'C' -> read as pz[-2], pz[-1]
    if a.pseudo: ap.error('--aux-label is not combinable with --pseudo')
    _T2 = np.load(os.path.join(W, a.aux_label)); assert [str(n) for n in _T2['names']] == [str(n) for n in names] and len(_T2['Y']) == len(Y), 'aux label layout'
    _Y2 = _T2['Y'].astype(np.float32); _M2 = _T2['mask'].astype(bool) & np.isfinite(_Y2) & Mk; _Y2 = np.where(_M2, _Y2, 0).astype(np.float32)
    LAB['Y2'] = _Y2; LAB['M2'] = _M2; print(f'N075 aux label {a.aux_label}: {int(_M2[tr].sum())} training cell x target entries', flush=True)
PSEUDO_ID = None
if a.pseudo:   # N040 noisy student: teacher predictions as extra targets ONLY where the cell has no real label; training draw only
    import hashlib
    if not np.isfinite(a.pseudo_w) or a.pseudo_w < 0: raise SystemExit('--pseudo-w must be finite and >= 0')
    _Ps = [np.load(f) for f in a.pseudo.split(',')]; _G0 = _Ps[0]['G']
    for q in _Ps:   # red-team N040 F4: integrity checks (explicit, not asserts)
        if q['G'].ndim != 1 or not np.issubdtype(q['G'].dtype, np.integer) or len(np.unique(q['G'])) != len(q['G']) or q['G'].min() < 0 or q['G'].max() >= len(Y): raise SystemExit('teacher G invalid')
        if not np.array_equal(q['G'], _G0): raise SystemExit('teacher row sets differ')
        if q['P'].shape != (len(_G0), K) or not np.isfinite(q['P']).all(): raise SystemExit('teacher P has wrong shape or non-finite values')
        if 'names' in q and [str(n) for n in q['names']] != [str(n) for n in names]: raise SystemExit('teacher target schema differs')
    if not (np.isin(tr, _G0).all() and len(np.unique(b[_G0])) == 1 and b[_G0[0]] == b[tr[0]] and (T['hist_row'][_G0] < 0).all()): raise SystemExit('pseudo rows must cover tr, one (training) draw, no Giemsa')
    _cols = np.array([(n.startswith('single:') or n.startswith('grp:')) and 'CD123/HLA' not in n for n in names]) & (Mk[tr].sum(0) >= 1000)   # F2: common-11 targets with real source support only
    PY = np.zeros(Y.shape, np.float32); PM = np.zeros(Y.shape, bool); PY[_G0] = np.mean([q['P'] for q in _Ps], 0); PM[_G0] = True; PM &= ~Mk; PM[:, ~_cols] = False
    PY[~PM] = 0.0   # F4: nothing but masked-in values can enter the loss
    PSEUDO_ID = dict(w=float(a.pseudo_w), cols=[names[k] for k in np.flatnonzero(_cols)],   # F3: pin teacher CONTENT, not paths
                     sha256=[hashlib.sha256(np.ascontiguousarray(q['P']).tobytes() + np.ascontiguousarray(q['G']).tobytes()).hexdigest() for q in _Ps])
    LAB['PY'] = PY; LAB['PM'] = PM; print(f'N040 pseudo labels: {len(_Ps)} teachers, cols {PSEUDO_ID["cols"]}, {int(PM[tr].sum())} cell x target entries on {len(tr)} training cells', flush=True)
def mk(rows, train):
    kw = dict(num_workers=a.workers, pin_memory=DEVICE == 'cuda')
    if a.workers: kw.update(persistent_workers=True, prefetch_factor=8)
    if train and PAIR_MODE:
        sampler = BagBatchSampler(PAIR_PLAN, a.bs, a.seed)
        return torch.utils.data.DataLoader(RawSet(rows, LAB), batch_sampler=sampler, **kw)
    if train and a.fov_batch:
        sampler = FOVBatchSampler(T['fov'][rows], T['slide'][rows], a.bs, a.fov_batch, a.seed)
        return torch.utils.data.DataLoader(RawSet(rows, LAB), batch_sampler=sampler, **kw)
    if train and a.ht_tail > 0:
        sampler = HorvitzThompsonTailSampler(HT_TAIL_MASK, a.ht_tail, a.bs, a.seed)
        return torch.utils.data.DataLoader(RawSet(rows, LAB), batch_sampler=sampler, **kw)
    return torch.utils.data.DataLoader(RawSet(rows, LAB), batch_size=a.bs, shuffle=train, drop_last=train, **kw)
phys_aug = None; phys_calibration = None
if PHYS:
    from bsccm.phys_aug import PhysAug, calibrate_source_borders
    _calf = a.out + '/phys_aug_calibration.json'
    if os.path.exists(_calf):   # red-team m4: a resumed run reuses its stored calibration (no float re-derivation on another CPU type)
        phys_calibration = json.load(open(_calf)); print('N041: reusing', _calf, flush=True)
    else:
        cal_rows = tr[(sp[tr] == 0) & (T['hist_row'][tr] < 0)]
        phys_calibration = calibrate_source_borders(np.load(W + '/pack/led_array.npy', mmap_mode='r'),
                                                   cal_rows, b, sp, T['hist_row'])
        from bsccm.phys_aug import family_gain_log_sd   # M1: brightness jitter sized from the source draw's normalised border variation
        _gn, _led, _dpc = GPUNorm('cpu'), np.load(W + '/pack/led_array.npy', mmap_mode='r'), np.load(W + '/pack/dpc.npy', mmap_mode='r')
        _rows = np.asarray(phys_calibration['rows']); _bm = np.ones((128, 128), bool); _bm[8:-8, 8:-8] = False; _dc = []
        for _ch in np.array_split(_rows, max(1, len(_rows) // 64)):
            _x = _gn(torch.from_numpy(np.stack([np.array(_led[i]).view(np.int16) for i in _ch])), torch.from_numpy(np.stack([np.array(_dpc[i]) for i in _ch])),
                     torch.from_numpy(_ch), 'all', False); _dc.append(_x[:, :, torch.from_numpy(_bm)].mean(-1).numpy())
        phys_calibration['gain_log_sd'] = family_gain_log_sd(np.concatenate(_dc), _gn.s_c.numpy(), mult=2.)
        phys_calibration['gain_log_sd_method'] = 'family MIN of 2 x robust sd of normalised 8-px border mean x s_c (source split-0 calibration rows)'
    phys_aug = PhysAug(a.phys_aug, phys_calibration['gain_adu_per_e'], phys_calibration['offset_sd_adu'], device=DEVICE,
                       gain_log_sd=phys_calibration['gain_log_sd'])
    print('N041 source-border calibration:', {k: phys_calibration[k] for k in ('source_draw', 'gain_adu_per_e', 'offset_sd_adu', 'gain_log_sd', 'rows_sha256')}, flush=True)
gnorm = GPUNorm(DEVICE); CH = chan_list(a.channels)
DIAG = None
if a.diag_aug > 0 or a.diag_tta:   # N068: the only exact symmetry of the acquired LED set (full rings are not sums of halves; no Top/Left halves)
    from bsccm.data import LED as _LED
    _sw = {f'DF_{k}_Bottom': f'DF_{k}_Right' for k in (50, 60, 70, 80)}; _sw.update({'DPC_Bottom': 'DPC_Right', 'DPC_Top': 'DPC_Left'}); _sw.update({v: k for k, v in list(_sw.items())})
    _nm = [_LED[c] for c in CH]
    if 'LED119' in _nm and 'LED119' not in a.drop_led.split(','): ap.error('--diag-aug/--diag-tta: LED119 has no anti-diagonal partner; drop it (--drop-led LED119 or --channels no119)')
    if any(_sw.get(n, n) not in _nm for n in _nm): ap.error('--diag-aug/--diag-tta: channel set not closed under the Bottom<->Right swap')
    DIAG = torch.tensor([_nm.index(_sw.get(n, n)) for n in _nm] + ([len(_nm)] if a.phase else []), device=DEVICE)
DROP = None
if a.drop_led:   # N068: absent channels = zero data + zero presence (the SSL encoders were pretrained with random channel dropout this way)
    from bsccm.data import LED as _LED2
    if 'PHASE' in a.drop_led.split(',') and not a.phase: ap.error('--drop-led PHASE needs --phase 1')
    # N104 (gate XF3/AF1): token PHASE masks the computed phase plane (input channel len(CH)) the same way as an absent LED
    DROP = torch.tensor([len(CH) if n == 'PHASE' else CH.index(_LED2.index(n)) for n in a.drop_led.split(',')], device=DEVICE)
def diag(x):   # anti-diagonal reflection x'[i,j] = x[W-1-j, H-1-i] (= np.rot90(x, 2).T), then channel k <- partner(k)
    return x.flip(-1).flip(-2).transpose(-1, -2)[:, DIAG]
_cnt = np.bincount(c10[tr][c10[tr] >= 0], minlength=10).astype(np.float32); C10W = torch.tensor(1 / np.sqrt(np.maximum(_cnt, 1)), device=DEVICE); C10W = C10W / C10W[_cnt > 0].mean()
def prep(raw, ph, g, train, dense_target=None):   # raw int16 records -> normalised LF on GPU (+-4 px translation when training)
    raw = raw.to(DEVICE, non_blocking=True)
    if train and phys_aug is not None: raw = phys_aug(raw)   # raw counts BEFORE flat-field/slide/log normalisation; phase untouched
    if dense_target is None:
        x = gnorm(raw, ph.to(DEVICE, non_blocking=True), g.to(DEVICE, non_blocking=True), CH, bool(a.phase), shift=4 if train else 0)
    else:
        if not train or not DENSE: raise AssertionError('dense target only permitted in source training prep')
        x = gnorm(raw, ph.to(DEVICE, non_blocking=True), g.to(DEVICE, non_blocking=True), CH, bool(a.phase), shift=0)
        # GPUNorm samples dy/dx on CPU and torch.roll AFTER normalisation. Reproduce exactly.
        shifts = torch.randint(-4, 5, (2, len(x))).T
        x = roll_batch(x, shifts)
        dense_sel = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    if a.lowpass > 0:   # depthwise separable Gaussian, reflect padding; applied before zoom
        r_ = int(np.ceil(3 * a.lowpass)); k_ = torch.exp(-0.5 * (torch.arange(-r_, r_ + 1, device=x.device, dtype=x.dtype) / a.lowpass) ** 2); k_ = k_ / k_.sum()
        c_ = x.shape[1]; x = F.pad(x, (r_, r_, r_, r_), mode='reflect')
        x = F.conv2d(x, k_.view(1, 1, 1, -1).repeat(c_, 1, 1, 1), groups=c_); x = F.conv2d(x, k_.view(1, 1, -1, 1).repeat(c_, 1, 1, 1), groups=c_)
    if a.zoom > 1:
        s_ = 128 // a.zoom; o = (128 - s_) // 2; x = F.interpolate(x[..., o:o + s_, o:o + s_], size=(128, 128), mode='bilinear', align_corners=False)
    if train and a.diag_aug > 0:
        sel = torch.rand(len(x), device=x.device) < a.diag_aug
        if sel.any(): x[sel] = diag(x[sel])
        if dense_target is not None: dense_sel = sel
    if train and a.fft_mix > 0:
        x = fft_style_mix(x, SLIDE_INDEX_TR[g.to(DEVICE)], p=a.fft_mix, rad=a.fft_rad, gen=FFT_GEN)
    if dense_target is not None:
        target, weights = align_target(dense_target, shifts, dense_sel, a.zoom)
        return x, target, weights
    return x
dtr, dev = mk(tr, True), mk(ev, False)
def load_morph_aux(path, hist_row, batch, draw, tr, ev):
    import hashlib, io
    with open(path, 'rb') as f: content = f.read()
    with np.load(io.BytesIO(content), allow_pickle=False) as z:
        rows, values = z['G'], z['Z']
        if z['names'].tolist() != ['nucleus_area_um2', 'nucleus_cell_ratio', 'nuclear_solidity', 'cyto_texture_energy']:
            raise ValueError('unexpected morphology descriptor schema')
    expected = np.flatnonzero((hist_row >= 0) & (batch == draw))
    if not len(expected) or rows.dtype.kind not in 'iu' or not np.array_equal(np.sort(rows), expected):
        raise ValueError('morphology rows must cover exactly the Wright-paired cells of the training draw')
    if np.intersect1d(rows, tr).size or np.intersect1d(rows, ev).size:
        raise ValueError('morphology rows overlap marker training or evaluation')
    if values.shape != (len(rows), 4) or values.dtype.kind != 'f' or np.isinf(values).any():
        raise ValueError('expected four float morphology descriptors per row, with NaN for missing values')
    # RawSet indexes every label array by global cell ID, including when shuffled.
    targets = np.full((len(batch), 4), np.nan, dtype=np.float32)
    targets[rows] = values
    return rows, targets, hashlib.sha256(content).hexdigest()

def morph_mse(pred, target):
    return masked_mean((pred - torch.nan_to_num(target)).square(), torch.isfinite(target), 1., 1.)

if MORPH:
    morph_rows, morph_z, morph_sha256 = load_morph_aux(a.morph_aux, T['hist_row'], b, int(a.protocol == 'b1to0'), tr, ev)
    morph_gen = torch.Generator()
    morph_loader = torch.utils.data.DataLoader(RawSet(morph_rows, {'Z': morph_z}), batch_size=64,
        shuffle=True, drop_last=len(morph_rows) >= 64, generator=morph_gen, num_workers=min(2, a.workers),
        pin_memory=DEVICE == 'cuda')
    def morph_batches():
        while True:
            yield from morph_loader
if a.dann > 0:
    assert a.protocol in ('b1to0', 'b0to1'), 'dann: batch hold-out protocols only'
    tb = 0 if a.protocol == 'b1to0' else 1; tgt = np.where((b == tb) & (sp == 0))[0]      # unlabelled target images, training FOVs only
    def _forever(dl):
        while True:
            for z in dl: yield z
    it_tgt = _forever(mk(tgt, True)); print(f'DANN: {len(tgt)} unlabelled target-batch images (split 0 only)', flush=True)
if EXT:
    import hashlib, re
    from contextlib import contextmanager
    def donor_name(run):
        match = re.match(r'^sample\d+', str(run))
        if match is None: raise ValueError(f'IFC invalid run name: {run!r}')
        return match.group(0)
    class IFCData:
        """Packed labels are already transformed. Only finite, optionally masked entries supervise."""
        def __init__(self, root, train_donors, test_donor):
            self.path = os.path.realpath(os.path.join(root, 'lf.npy'))
            label_path = os.path.join(root, 'labels.npz')
            with np.load(label_path, allow_pickle=False) as z:
                self.names = [str(n) for n in z['names']]
                expected = ['CD15', 'Siglec8', 'CD14', 'CD19', 'CD3', 'CD45', 'CD4', 'CD56', 'CD8']
                if len(self.names) != 9 or set(self.names) != set(expected): raise ValueError('IFC marker schema')
                self.sample = z['sample'].astype(str)
                self.donor = np.array([donor_name(run) for run in self.sample])
                y = z['Y'].astype(np.float32)
                self.scale = z['chan_scale'].astype(np.float32)
                self.mask = np.isfinite(y)
                if 'mask' in z:
                    if z['mask'].shape != y.shape: raise ValueError('IFC mask shape')
                    self.mask &= z['mask'].astype(bool)
            if y.shape != (len(self.sample), 9) or self.sample.ndim != 1: raise ValueError('IFC Y/sample shape')
            if self.scale.shape != (3,) or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
                raise ValueError('IFC chan_scale must contain three finite positive values')
            self.y = np.where(self.mask, y, 0).astype(np.float32)
            known = set(self.donor.tolist())
            requested = {d.strip() for d in train_donors.split(',') if d.strip()}
            if any(re.fullmatch(r'sample\d+', d) is None for d in requested | ({test_donor} - {'none'})):   # N128: 'none' = no IFC test donor
                raise ValueError('IFC donor arguments must be DONOR names (sample0, sample1, sample2), not run names')
            if test_donor != 'none' and (not test_donor or test_donor not in known): raise ValueError('IFC test donor missing')
            if requested - known: raise ValueError(f'IFC unknown train donors: {sorted(requested - known)}')
            self.test_donor = test_donor
            self.train_donors = sorted(requested - {test_donor})
            self.tr = np.flatnonzero(np.isin(self.donor, self.train_donors))
            self.ev = np.flatnonzero(self.donor == test_donor)
            if not len(self.tr) or not self.mask[self.tr].any(): raise ValueError('IFC training rows/labels empty after excluding test donor')
            if np.intersect1d(self.tr, self.ev).size or (self.donor[self.tr] == test_donor).any():
                raise AssertionError('IFC donor leakage')
            x = np.load(self.path, mmap_mode='r', allow_pickle=False)
            if x.shape != (len(y), 3, 128, 128) or x.dtype.kind != 'f': raise ValueError('IFC lf.npy shape/dtype')
            stat = os.stat(self.path)
            with open(label_path, 'rb') as f: _label_bytes = f.read()
            self.identity = dict(version=2, names=self.names, train_donors=self.train_donors, test_donor=test_donor,
                                 train_runs=sorted(set(self.sample[self.tr])), test_runs=sorted(set(self.sample[self.ev])),
                                 bn='separate running buffers; shared affine; IFC initial buffers cloned from SSL',
                                 n_train=len(self.tr), n_eval=len(self.ev), chan_scale=self.scale.tolist(),
                                 labels_sha256=hashlib.sha256(_label_bytes).hexdigest(),
                                 train_rows_sha256=hashlib.sha256(self.tr.astype('<i8').tobytes()).hexdigest(),
                                 eval_rows_sha256=hashlib.sha256(self.ev.astype('<i8').tobytes()).hexdigest(),
                                 lf=dict(path=self.path, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                         shape=list(x.shape), dtype=str(x.dtype)),
                                 stem_init='mean BSCCM Brightfield data-channel filters, copied to BF1/BF2/SSC without rescaling; no presence/phase/DF/DPC filters')

    class IFCSet(torch.utils.data.Dataset):
        def __init__(self, pack, train):
            self.pack, self.train = pack, train
            self.rows = pack.tr if train else pack.ev
            self.x = None
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            g = int(self.rows[i])
            # Enforce the boundary again immediately before touching the input or label row.
            if self.train and (self.pack.donor[g] == self.pack.test_donor or self.pack.donor[g] not in self.pack.train_donors):
                raise AssertionError('IFC test/non-training donor requested for training')
            if self.x is None: self.x = np.load(self.pack.path, mmap_mode='r', allow_pickle=False)
            x = np.array(self.x[g], dtype=np.float32)
            if not np.isfinite(x).all(): raise ValueError(f'IFC non-finite input row {g}')
            return torch.from_numpy(x), torch.from_numpy(self.pack.y[g]), torch.from_numpy(self.pack.mask[g]), g
        def __getstate__(self): return {**self.__dict__, 'x': None}

    ifc = IFCData(a.ext_ifc, a.ext_train_donors, a.ext_test_donor)
    if len(ifc.tr) < a.bs: ap.error('--ext-ifc training donors must supply at least --bs cells')
    _ext_gen = torch.Generator().manual_seed(a.seed + 8100)
    _ext_eval_gen = torch.Generator().manual_seed(a.seed + 8101)
    _ext_init_gen = torch.Generator().manual_seed(a.seed + 8102)
    _ext_aug_gen = torch.Generator().manual_seed(a.seed + 8103)
    _ext_kw = dict(num_workers=a.workers, pin_memory=DEVICE == 'cuda')
    if a.workers: _ext_kw.update(persistent_workers=True, prefetch_factor=2)
    ext_dtr = torch.utils.data.DataLoader(IFCSet(ifc, True), batch_size=a.bs, shuffle=True, drop_last=True, generator=_ext_gen, **_ext_kw)
    ext_dev = torch.utils.data.DataLoader(IFCSet(ifc, False), batch_size=a.bs, generator=_ext_eval_gen, **_ext_kw)
    ext_it = None
    def next_ext_batch():
        global ext_it
        if ext_it is None: ext_it = iter(ext_dtr)
        try: return next(ext_it)
        except StopIteration:
            ext_it = iter(ext_dtr)
            return next(ext_it)
    print(f'N081 IFC train {len(ifc.tr)} donors {ifc.train_donors}; test {len(ifc.ev)} donor {ifc.test_donor}', flush=True)
IFC_LIN_Y = None; IFC_LIN_W = None; IFC_LIN_META = None
if a.ext_lin_w > 0:   # N140: mutually exclusive 5-lineage S-BIAD452 labels (tr only)
    _iy, _iw, IFC_LIN_META = compute_ifc_lineage_labels(ifc.y, ifc.names, ifc.tr, seed=a.seed)
    IFC_LIN_Y = torch.as_tensor(_iy, dtype=torch.long, device=DEVICE)
    IFC_LIN_W = torch.as_tensor(_iw, dtype=torch.float32, device=DEVICE)
    print(f'N140 S-BIAD452 5-lineage labels: counts={IFC_LIN_META["counts"]} weights={[round(float(x), 3) for x in _iw]}', flush=True)
if EXT_CL:   # N132 / N149: Cleanet A8 3-ch LF + 7-marker loader with private RNG streams + optional held-out val donors
    from bsccm.coexp import CleanetData, CleanetSet, CLEANET_MARKERS
    cl_data = CleanetData(a.ext_cleanet, a.ext_cleanet_donors, test_donors=a.ext_cleanet_test_donors)
    if len(cl_data.tr) < a.bs: ap.error('--ext-cleanet donors must supply at least --bs cells')
    _cl_gen = torch.Generator().manual_seed(a.seed + 13200)
    _cl_eval_gen = torch.Generator().manual_seed(a.seed + 13203)
    _cl_init_gen = torch.Generator().manual_seed(a.seed + 13201)
    _cl_aug_gen = torch.Generator().manual_seed(a.seed + 13202)
    _cl_kw = dict(num_workers=min(4, a.workers), pin_memory=DEVICE == 'cuda')
    if min(4, a.workers): _cl_kw.update(persistent_workers=True, prefetch_factor=2)
    cl_dtr = torch.utils.data.DataLoader(CleanetSet(cl_data, train=True), batch_size=a.bs, shuffle=True, drop_last=True, generator=_cl_gen, **_cl_kw)
    cl_dev = torch.utils.data.DataLoader(CleanetSet(cl_data, train=False), batch_size=a.bs, generator=_cl_eval_gen, **_cl_kw) if len(cl_data.ev) else None
    cl_it = None
    def next_cl_batch():
        global cl_it
        if cl_it is None: cl_it = iter(cl_dtr)
        try: return next(cl_it)
        except StopIteration:
            cl_it = iter(cl_dtr)
            return next(cl_it)
    print(f'N132 Cleanet train {len(cl_data.tr)} donors {cl_data.train_donors}; test {len(cl_data.ev)} donors {cl_data.test_donors}', flush=True)
CL_LIN_Y = None; CL_LIN_COLS = None; CL_LIN_W = None; CL_LIN_META = None
if a.ext_cleanet_lin_w > 0:
    _cy, CL_LIN_COLS, _cw, CL_LIN_META = compute_cleanet_lineage_labels(cl_data.i_raw, cl_data.sample, cl_data.names, cl_data.tr, seed=a.seed)
    CL_LIN_Y = torch.as_tensor(_cy, dtype=torch.long, device=DEVICE)
    CL_LIN_W = torch.as_tensor(_cw, dtype=torch.float32, device=DEVICE)
    print(f'N159 Cleanet 5-lineage labels: counts={CL_LIN_META["counts"]} weights={[round(float(x), 3) for x in _cw]}', flush=True)
if COEXP:   # N132: frozen external Cleanet within-lymphocyte linear prior
    from bsccm.coexp import load_coexp_prior, coexp_loss
    COEXP_PRIOR = load_coexp_prior(a.coexp_prior, [str(n) for n in names], DEVICE)
    print(f'N132 coexp prior {a.coexp_prior} (sha {COEXP_PRIOR["sha256"][:12]}) targets={COEXP_PRIOR["targets"]} w={a.coexp_w} warmup={a.coexp_warmup}', flush=True)
SSL = bool(a.init_ssl)
from bsccm.encoders import ARCHS as _N053, LFBackbone
if a.arch in _N053:   # N053: pretrained ViT/ConvNeXt with a learned per-LED gate and a 24-channel patch embedding
    if SSL or a.stem != 'std' or a.adabn: ap.error('N053 archs: no --init-ssl / --stem / --adabn')
    net = LFBackbone(a.arch, nin, a.drop_path, img_size=a.vit_img_size, vit_pool=a.vit_pool)
else: net = timm.create_model(a.arch, pretrained=False, num_classes=0, in_chans=48 if SSL else nin, **({'drop_path_rate': a.timm_drop_path} if a.timm_drop_path > 0 else {}))
if SSL:
    assert a.channels == 'all' and a.phase == 1, 'SSL init expects all 23 LED + phase'
    net.load_state_dict(torch.load(a.init_ssl, map_location='cpu', weights_only=True), strict=True); print('init from SSL', a.init_ssl, flush=True)
if a.grad_ckpt:
    (net.net if a.arch in _N053 else net).set_grad_checkpointing(True); print('N151 grad_ckpt enabled', flush=True)
if a.stem == 'nomaxpool': net.maxpool = nn.Identity()   # stride 2 instead of 4 before layer1 (weights unchanged)
NF = net.num_features * (2 if a.dual_zoom > 1 else 1)
if a.bottleneck or a.bottleneck_init:   # N087 D2: low-dimensional projection layer before the heads
    if DENSE or EXT or a.arch in _N053 or a.dual_zoom > 1 or (a.bottleneck and a.bottleneck_init): ap.error('--bottleneck/--bottleneck-init: plain encoders only, one of the two')
    if a.bottleneck_init == 'projector':
        if not SSL: ap.error('--bottleneck-init projector needs --init-ssl')
        _ps = torch.load(os.path.join(os.path.dirname(a.init_ssl), 'ckpt.pt'), map_location='cpu', weights_only=False)['projector']
        _pd = _ps['6.weight'].shape[0]
        _proj = nn.Sequential(nn.Linear(NF, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, _pd))
        _proj.load_state_dict(_ps, strict=True); print('N087: pretrained SSL projector ->', _pd, 'dims', flush=True)
    else:
        _pd = a.bottleneck; _proj = nn.Sequential(nn.Linear(NF, _pd), nn.LayerNorm(_pd)) if _pd > 1 else nn.Linear(NF, _pd)   # red-team N087: LayerNorm of 1 dim is constant
    class _Bottleneck(nn.Module):
        def __init__(s, net, proj, nf): super().__init__(); s.net, s.proj, s.num_features = net, proj, nf
        def forward(s, x): return s.proj(s.net(x))
    net = _Bottleneck(net, _proj, _pd); NF = _pd
_reg_head = ResMLPHead(NF, K, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(NF, K)
model = nn.ModuleDict({'enc': net, 'reg': _reg_head, 'c3': nn.Linear(NF, 3), 'c10': nn.Linear(NF, 10),
                      'dom': nn.Sequential(nn.Linear(NF, 256), nn.ReLU(), nn.Linear(256, 1))}).to(DEVICE)
if LIN:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed + 140)
        _l_out = 7 if a.lin_compl_w > 0 else 6
        if a.lin_hier_w > 0:
            model['lin'] = HierLymphHead(NF, hidden=(a.head_mlp or 512), scale=(a.lin_cosine_scale or 12.0)).to(DEVICE)
        elif a.lin_cosine_scale > 0:
            model['lin'] = CosineResMLPHead(NF, _l_out, hidden=(a.head_mlp or 512), scale=a.lin_cosine_scale).to(DEVICE)
        else:
            model['lin'] = (ResMLPHead(NF, _l_out, hidden=a.head_mlp) if a.head_mlp > 0 else nn.Linear(NF, _l_out)).to(DEVICE)
if DENSE: model['dense'] = DenseDecoder(net.num_features, a.dense_width).to(DEVICE)
if AUX: model['reg2'] = nn.Linear(NF, K).to(DEVICE)   # N075: alternative-label head (training only)
if a.dsu > 0:   # N115: feature-statistic uncertainty hooks (training mode only; eval/dumps unaffected)
    if a.arch in _N053 or a.bottleneck or a.bottleneck_init or EXT or DENSE: ap.error('--dsu: plain timm ConvNeXt encoders only (no N053 / bottleneck / ext / dense)')
    from bsccm.dsu import attach_dsu
    DSU_HOOK, _dsu_handles = attach_dsu(net, a.dsu, a.dsu_stages, a.seed + 115); print(f'N115 DSU p={a.dsu} stages {a.dsu_stages}', flush=True)
if MORPH: model['morph'] = nn.Linear(NF, 4).to(DEVICE)
if EXT:
    # Constructors use a private CPU RNG state. IFC loaders and augmentation also
    # have private generators, preserving BSCCM shuffle and GPUNorm shift draws.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(_ext_init_gen.get_state())
        if a.arch == 'resnet50': model['ifc_stem'] = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False).to(DEVICE)
        elif a.arch in _EXT_VIT_ARCHS:
            model['ifc_stem'] = net.make_ext_patch_embed(3).to(DEVICE)
        else:   # N128: ConvNeXt patchify stem (bsccm/decomp.py)
            from bsccm.decomp import convnext_ifc_stem, init_convnext_ifc_stem, convnext_ifc_features
            model['ifc_stem'] = convnext_ifc_stem(net).to(DEVICE)
        model['ifc_only'] = nn.Linear(NF, 4).to(DEVICE)
        _ext_init_gen.set_state(torch.get_rng_state())
    # The 48-channel SSL stem has 24 data filters followed by 24 presence filters.
    # Only LED Brightfield (channel 0) is BF-like; directional DPC, phase, DF and presence are excluded.
    with torch.no_grad():
        _bf_rows = [i for i, c in enumerate(CH) if c == 0]
        if a.arch == 'resnet50': model['ifc_stem'].weight.copy_(net.conv1.weight[:, _bf_rows].mean(1, keepdim=True).expand(-1, 3, -1, -1))
        elif a.arch in _EXT_VIT_ARCHS:
            ifc.identity['stem_init'] = f'native pretrained 3-ch {a.arch} PatchEmbed (no rescaling)'
        else: init_convnext_ifc_stem(model['ifc_stem'], net, _bf_rows); ifc.identity['stem_init'] += '; ConvNeXt patchify conv: bias copied (N128)'
    IFC_SHARED = ['CD14', 'CD19', 'CD3', 'CD45', 'CD56']
    IFC_ONLY = ['CD15', 'Siglec8', 'CD4', 'CD8']
    IFC_REG_ROWS = [names.index('single:' + n) for n in IFC_SHARED]
    IFC_ORDER = [(IFC_SHARED + IFC_ONLY).index(n) for n in ifc.names]
    _affine_init = []
    for _marker, _j in zip(IFC_SHARED, IFC_REG_ROWS):
        _ij = ifc.names.index(_marker)
        _bs = Y[tr, _j][Mk[tr, _j] & np.isfinite(Y[tr, _j])].astype(np.float64)
        _iv = ifc.y[ifc.tr, _ij][ifc.mask[ifc.tr, _ij]].astype(np.float64)
        if len(_bs) < 2 or len(_iv) < 2 or _bs.std() <= 0 or _iv.std() <= 0:
            raise ValueError(f'IFC affine init needs positive training-label SD for {_marker}')
        _scale0 = float(_iv.std() / _bs.std()); _offset0 = float(_iv.mean() - _scale0 * _bs.mean())
        _affine_init.append(dict(marker=_marker, n_bsccm=len(_bs), n_ifc=len(_iv),
                                 mean_bsccm=float(_bs.mean()), sd_bsccm=float(_bs.std()),
                                 mean_ifc=float(_iv.mean()), sd_ifc=float(_iv.std()), scale=_scale0, offset=_offset0))
    model['ifc_affine'] = nn.ParameterDict({
        'scale': nn.Parameter(torch.tensor([s['scale'] for s in _affine_init], device=DEVICE)),
        'offset': nn.Parameter(torch.tensor([s['offset'] for s in _affine_init], device=DEVICE))})
    ifc.identity['affine_init'] = _affine_init
    print('N081 IFC affine init (masked training rows):', json.dumps(_affine_init), flush=True)
    # Canonical running_* always belong to BSCCM outside the IFC forward.
    # Registered IFC buffers make both domains mandatory in strict checkpoint loading.
    IFC_BNS = [m for m in model['enc'].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    BN_KEYS = ('running_mean', 'running_var', 'num_batches_tracked')
    for _bn in IFC_BNS:
        for _key in BN_KEYS: _bn.register_buffer('ifc_' + _key, getattr(_bn, _key).clone())

    @contextmanager
    def ifc_bn_buffers():
        # Swap references, never copy_ into buffers saved by a still-live BSCCM graph.
        # Restore on exceptions as well. BN weight/bias parameters are never swapped.
        for bn in IFC_BNS:
            for key in BN_KEYS:
                bn._buffers[key], bn._buffers['ifc_' + key] = bn._buffers['ifc_' + key], bn._buffers[key]
        try: yield
        finally:
            for bn in IFC_BNS:
                for key in BN_KEYS:
                    bn._buffers[key], bn._buffers['ifc_' + key] = bn._buffers['ifc_' + key], bn._buffers[key]
if EXT_CL:   # N132: Cleanet A8 3-ch stem (LightLoss, FSC, SSC) + 7-marker per-dataset affine on shared model['reg']
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(_cl_init_gen.get_state())
        if a.arch in _EXT_VIT_ARCHS:
            model['cleanet_stem'] = net.make_ext_patch_embed(3).to(DEVICE)
        else:
            from bsccm.decomp import convnext_ifc_stem, init_convnext_ifc_stem, convnext_ifc_features
            model['cleanet_stem'] = convnext_ifc_stem(net).to(DEVICE)
        _cl_init_gen.set_state(torch.get_rng_state())
    with torch.no_grad():
        if a.arch in _EXT_VIT_ARCHS:
            cl_data.identity['stem_init'] = f'native pretrained 3-ch {a.arch} PatchEmbed'
        else:
            _bf_rows_cl = [i for i, c in enumerate(CH) if c == 0]
            init_convnext_ifc_stem(model['cleanet_stem'], net, _bf_rows_cl)
    CL_REG_ROWS = [names.index('single:' + n) for n in CLEANET_MARKERS]
    _cl_affine = []
    for _ij, (_marker, _j) in enumerate(zip(CLEANET_MARKERS, CL_REG_ROWS)):
        _bs = Y[tr, _j][Mk[tr, _j] & np.isfinite(Y[tr, _j])].astype(np.float64)
        _cv = cl_data.y[cl_data.tr, _ij][cl_data.mask[cl_data.tr, _ij]].astype(np.float64)
        if len(_bs) < 2 or len(_cv) < 2 or _bs.std() <= 0 or _cv.std() <= 0:
            raise ValueError(f'Cleanet affine init needs positive SD for {_marker}')
        _s0 = float(_cv.std() / _bs.std()); _o0 = float(_cv.mean() - _s0 * _bs.mean())
        _cl_affine.append(dict(marker=_marker, scale=_s0, offset=_o0))
    model['cleanet_affine'] = nn.ParameterDict({
        'scale': nn.Parameter(torch.tensor([s['scale'] for s in _cl_affine], device=DEVICE)),
        'offset': nn.Parameter(torch.tensor([s['offset'] for s in _cl_affine], device=DEVICE))})
    cl_data.identity['affine_init'] = _cl_affine
    print('N132 Cleanet affine init:', json.dumps(_cl_affine), flush=True)
if EXT_LP:   # N146 / N149: external multi-donor lineage packs (e.g. bbbc045,guck) via per-pack 3-ch stems on shared trunk + model['lin']
    _extlp_names = [s.strip() for s in a.ext_lin_packs.split(',') if s.strip()]
    _bbbc_val_donors = [d.strip() for d in a.ext_bbbc_val_donors.split(',') if d.strip()]
    _extlp_packs = [ExtLineagePack(pn, exclude_donors=(_bbbc_val_donors if pn == 'bbbc045' and _bbbc_val_donors else None)) for pn in _extlp_names]
    _extlp_eval_packs = []
    if a.save_ext_eval:
        for pn in _extlp_names:
            if pn == 'bbbc045' and _bbbc_val_donors:
                _extlp_eval_packs.append(ExtLineagePack('bbbc045', only_donors=_bbbc_val_donors))
            elif PACK_SPECS[pn]['use_split']:
                _extlp_eval_packs.append(ExtLineagePack(pn, eval_split=True))
    _extlp_scales = {pk.name: pk.chan_scale.to(DEVICE) for pk in _extlp_packs}
    _extlp_init_gen = torch.Generator().manual_seed(a.seed + 14600)
    _extlp_aug_gen = torch.Generator().manual_seed(a.seed + 14601)
    _extlp_rngs = {pk.name: np.random.default_rng(a.seed + 14610 + idx) for idx, pk in enumerate(_extlp_packs)}
    _bf_rows_lp = [i for i, c in enumerate(CH) if c == 0]
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(_extlp_init_gen.get_state())
        for pk in _extlp_packs:
            _sk = f'extlp_stem_{pk.name}'
            if a.arch in _EXT_VIT_ARCHS:
                model[_sk] = net.make_ext_patch_embed(3).to(DEVICE)
            else:
                model[_sk] = convnext_ifc_stem(net).to(DEVICE)
                with torch.no_grad():
                    init_convnext_ifc_stem(model[_sk], net, _bf_rows_lp)
        _extlp_init_gen.set_state(torch.get_rng_state())
    print('N146/N149 ext lineage packs:', {pk.name: pk.class_counts for pk in _extlp_packs},
          'eval_packs:', {pk.name: len(pk.rows) for pk in _extlp_eval_packs}, flush=True)
if a.dataset_film:   # N149: per-dataset pooled-feature FiLM + lineage logit prior offset (one slot per dataset, zero slide/draw leakage)
    _ds_slots = ['bsccm', 'sbiad452', 'cleanet', 'bbbc045', 'guck']
    if EXT_LP:
        for _pn in _extlp_names:
            if _pn not in _ds_slots:
                _ds_slots.append(_pn)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed + 149)
        model['dataset_adapter'] = DatasetAdapter(NF, _ds_slots, n_lin=(7 if a.lin_compl_w > 0 else 6)).to(DEVICE)
    print(f'N149 dataset_adapter active ({len(_ds_slots)} datasets, zero init)', flush=True)
if LYMPH_CON:   # N165/N166: slide-safe lymphocyte contrastive head + feature queue (never modifies h for reg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed + 165)
        model['lymph_proj'] = LymphProjHead(NF, hidden=512, out_dim=128).to(DEVICE)
    LYMPH_Q = LymphFeatureQueue(a.lymph_queue_size, 128, device=DEVICE)
    print(f'N165 lymph_contrast active: supcon_w={a.lymph_supcon_w} ws_w={a.lymph_ws_contrast_w} tau={a.lymph_con_tau} q={a.lymph_queue_size}', flush=True)
if DECOMP:   # N128: sources = BSCCM source-draw slides of the training rows ('bs') + S-BIAD452 training samples ('ifc'); private RNG
    from bsccm.decomp import SourceDecomposed, bsccm_heads
    DEC_SLIDES = np.unique(T['slide'][tr]); DEC_SAMPLES = sorted(set(ifc.sample[ifc.tr]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed + 128); model['decomp'] = SourceDecomposed(NF, {'bs': (len(DEC_SLIDES), K), 'ifc': (len(DEC_SAMPLES), 9)}).to(DEVICE)
    SRC_OF_ROW = torch.full((len(Y),), -1, dtype=torch.long, device=DEVICE)   # evaluation (test-draw) rows stay -1 = unseen
    SRC_OF_ROW[torch.as_tensor(tr, device=DEVICE)] = torch.as_tensor(np.searchsorted(DEC_SLIDES, T['slide'][tr]), device=DEVICE)
    IFC_SRC_OF_ROW = torch.full((len(ifc.sample),), -1, dtype=torch.long)
    IFC_SRC_OF_ROW[torch.as_tensor(ifc.tr)] = torch.as_tensor([DEC_SAMPLES.index(s) for s in ifc.sample[ifc.tr]])
    DECOMP_ID = dict(bs_slides=[int(s) for s in DEC_SLIDES], ifc_samples=DEC_SAMPLES, delta_l2=a.delta_l2,
                     test='w0 + mean FiLM over the BSCCM sources', class_heads='raw pooled feature')
    print('N128 decomposed head:', json.dumps(DECOMP_ID), flush=True)
if a.init_full:   # N076: continue a trained model (same architecture/heads); strict so a recipe mismatch fails loudly
    model.load_state_dict(torch.load(a.init_full, map_location='cpu', weights_only=False)['m'], strict=True); print('init FULL from', a.init_full, flush=True)
if a.init_trunk_from:   # N149: warm-start Stage-2 BSCCM fine-tune from Stage-1 multi-corpus EMA checkpoint (strict inductive check)
    if a.init_full: ap.error('--init-trunk-from cannot be combined with --init-full')
    _tk = torch.load(a.init_trunk_from, map_location='cpu', weights_only=False)
    _tk_proto = _tk.get('cfg', {}).get('protocol')
    if _tk_proto is not None and _tk_proto != a.protocol:
        raise AssertionError(f'Inductive guard: Stage-1 checkpoint protocol {_tk_proto!r} != Stage-2 {a.protocol!r}')
    _tk_sd = _tk['ema']['shadow'] if ('ema' in _tk and isinstance(_tk['ema'], dict) and 'shadow' in _tk['ema']) else _tk['m']
    _msd = model.state_dict()
    _load = {}
    for k, v in _tk_sd.items():
        if not k.startswith(('enc.', 'reg.', 'lin.', 'c3.', 'c10.', 'dataset_adapter.', 'lymph_proj.')) or k not in _msd:
            continue
        if tuple(v.shape) == tuple(_msd[k].shape):
            _load[k] = v
        elif k.startswith('dataset_adapter.') and v.ndim == 2 and _msd[k].ndim == 2 and tuple(v.shape[1:]) == tuple(_msd[k].shape[1:]) and v.shape[0] >= _msd[k].shape[0]:
            _load[k] = v[:_msd[k].shape[0]]
    _loaded_prefixes = {k.split('.')[0] for k in _load}
    assert 'enc' in _loaded_prefixes and 'reg' in _loaded_prefixes, f'init-trunk-from missing core weights: {_loaded_prefixes}'
    if LIN: assert 'lin' in _loaded_prefixes, 'init-trunk-from missing lin head weights'
    if a.dataset_film: assert 'dataset_adapter' in _loaded_prefixes, 'init-trunk-from missing dataset_adapter weights'
    if LYMPH_CON: assert 'lymph_proj' in _loaded_prefixes, 'init-trunk-from missing lymph_proj weights'
    model.load_state_dict(_load, strict=False)
    print(f'N149 init-trunk-from {a.init_trunk_from}: loaded {len(_load)}/{len(_msd)} tensors (prefixes={sorted(_loaded_prefixes)})', flush=True)
if a.head == 'hlgauss': model['reg'] = HLGauss(NF, Y[tr], Mk[tr]).to(DEVICE)
elif a.head == 'twopart': model['reg'] = TwoPart(NF, names, Y[tr], Mk[tr], a.pos_q).to(DEVICE)
elif a.panel_head: model['reg'] = PanelHead(NF, names).to(DEVICE)
if a.fov_re or a.panel_head:
    _fov_re_cols = None
    if a.fov_re and a.fov_re_targets:
        _frt = [t.strip() for t in a.fov_re_targets.split(',') if t.strip()]
        _unk_frt = [t for t in _frt if t not in names]
        if _unk_frt: ap.error(f'--fov-re-targets unknown targets: {_unk_frt}')
        _fov_re_cols = np.array([str(n) in _frt for n in names], dtype=bool)
        print(f'N168 selective fov-re targets (wd=0.0): {_frt}', flush=True)
    model['readout'] = TrainAdapters(T['fov'][tr], T['slide'][tr], K, bool(a.fov_re), a.panel_head, active_cols=_fov_re_cols).to(DEVICE)
    SLIDE_INDEX = torch.full((len(Y),), -1, dtype=torch.long, device=DEVICE)
    SLIDE_INDEX[torch.as_tensor(tr, device=DEVICE)] = torch.as_tensor(model['readout'].si, device=DEVICE)
    assert np.array_equal(model['readout'].fi, _fi)
if a.rnc:   # N119: per-target RNC projections (training-only); a forked CPU RNG keeps the global stream (data order, augmentation) = the control's
    from bsccm.rnc import RNCHeads
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(a.seed + 119); model['rnc'] = RNCHeads(NF, K, RNC['dim'], RNC['tau'], RNC['min_n']).to(DEVICE)
    print(f'N119 RNC {RNC} on {NF}-d pooled features, {K} targets', flush=True)
if SHARED:   # N131: one latent -> all targets; model['reg'] becomes g(zproj(h)) so evaluation and dumps use the same path
    import hashlib
    from bsccm.shared_latent import SharedHead, MarkerEncoder, AE_INPUTS
    if a.arch in _N053: ap.error('--shared-latent: timm encoders only')
    with open(a.shared_latent, 'rb') as _f: _ae_bytes = _f.read()
    _ae = torch.load(a.shared_latent, map_location='cpu', weights_only=False)
    _src_draw = 1 if a.protocol == 'b1to0' else 0
    if _ae.get('bsccm_draw') != _src_draw: ap.error(f'--shared-latent: AE trained on BSCCM draw {_ae.get("bsccm_draw")}, this run trains on draw {_src_draw} (inductive guard)')
    if _ae.get('latent_dim') != a.latent_dim or list(_ae.get('ae_inputs', [])) != AE_INPUTS: ap.error('--shared-latent: latent dim / AE input schema mismatch')
    with torch.random.fork_rng(devices=[]):   # private RNG: the global stream (data order, augmentation) stays the control's
        torch.manual_seed(a.seed + 131); model['reg'] = SharedHead(NF, a.latent_dim, names, _ae['width']).to(DEVICE)
    model['reg'].dec.load_state_dict(_ae['dec'], strict=True)
    AE_H = MarkerEncoder(a.latent_dim, _ae['width']); AE_H.load_state_dict(_ae['enc'], strict=True); AE_H = AE_H.to(DEVICE).eval()
    for _q in AE_H.parameters(): _q.requires_grad_(False)
    AE_COLS = torch.tensor([names.index(n) for n in AE_INPUTS], device=DEVICE)
    SHARED_ID = dict(ae_sha256=hashlib.sha256(_ae_bytes).hexdigest(), bsccm_draw=_src_draw, width=_ae['width'])
    print(f'N131 shared latent: AE {a.shared_latent} (sha {SHARED_ID["ae_sha256"][:12]}), dim {a.latent_dim}, align_w {a.align_w}, '
          f'g frozen {a.g_freeze_epochs} ep then lr x {a.g_lr_mult}', flush=True)
if SETUP is not None:
    for _key in ('edges', 'thresholds', 'class_weight', 'gate_active', 'design'):
        if hasattr(model['reg'], _key): SETUP[_key] = getattr(model['reg'], _key).detach().cpu().tolist()
    print('N060--N062 source setup:', json.dumps({k: v for k, v in SETUP.items() if k != 'edges'}), flush=True)
EMA = ModelEMA(model, a.ema) if a.ema > 0 else None   # N134/N136
if EMA is not None: print(f'ModelEMA enabled decay={a.ema}', flush=True)
steps = a.epochs * len(dtr)
if EXT or EXT_CL or EXT_LP or a.dataset_film or a.fov_re > 0:
    # Separate stem/encoder LR multiplier and zero weight decay on affine/FiLM/FOV calibration adapters.
    _groups = {}
    for _name, _p in model.named_parameters():
        _lr = a.lr * a.enc_lr_mult if _name.startswith(('enc.', 'ifc_stem.', 'cleanet_stem.', 'extlp_stem_')) else a.lr
        _wd = 0.0 if _name.startswith(('ifc_affine.', 'cleanet_affine.', 'dataset_adapter.', 'readout.')) else 0.05
        _groups.setdefault((_lr, _wd), []).append(_p)
    opt = torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=wd) for (lr, wd), ps in _groups.items()])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr for lr, _ in _groups], total_steps=steps, pct_start=0.1)
elif SHARED:   # N131: decoder g (+ group read-out, AE-pretrained) at lr x g_lr_mult; everything else at lr
    _dec = list(model['reg'].dec.parameters()); _ids = {id(q) for q in _dec}; _rest = [q for q in model.parameters() if id(q) not in _ids]
    opt = torch.optim.AdamW([{'params': _rest, 'lr': a.lr}, {'params': _dec, 'lr': a.lr * a.g_lr_mult}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr * a.g_lr_mult], total_steps=steps, pct_start=0.1)
elif a.enc_lr_mult == 1.0:   # legacy single param group (older checkpoints resume / dump unchanged)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
else:   # N053: lower lr for the pretrained encoder
    _enc = list(model['enc'].parameters()); _ids = {id(q) for q in _enc}; _rest = [q for q in model.parameters() if id(q) not in _ids]
    opt = torch.optim.AdamW([{'params': _enc, 'lr': a.lr * a.enc_lr_mult}, {'params': _rest, 'lr': a.lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr * a.enc_lr_mult, a.lr], total_steps=steps, pct_start=0.1)
class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None
def encode(x, dense_features=None):
    pres = torch.ones_like(x)
    if model.training and a.led_drop > 0:   # N137: random per-cell LED dropout matching 48-ch SSL presence interface (keep >= 4 channels)
        _keep = torch.rand((x.shape[0], x.shape[1]), device=x.device) >= a.led_drop
        _keep = torch.where(_keep.sum(1, keepdim=True) < 4, torch.ones_like(_keep), _keep).to(dtype=x.dtype)[:, :, None, None]
        x = x * _keep; pres = pres * _keep
    if DROP is not None: x = x.index_fill(1, DROP, 0.0); pres = pres.index_fill(1, DROP, 0.0)
    if SSL: x = torch.cat([x, pres], 1)
    with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
        if dense_features is None:
            h = model['enc'](x.contiguous(memory_format=torch.channels_last))
        else:
            h, spatial = pooled_with_spatial(model['enc'], x.contiguous(memory_format=torch.channels_last))
            dense_features.append(spatial)   # original full/zoomed input view only; never an evaluation call
        if a.dual_zoom > 1:   # second view through the SAME encoder: centre crop 128/dual_zoom upsampled to 128
            s_ = 128 // a.dual_zoom; o = (128 - s_) // 2; xz = F.interpolate(x[..., o:o + s_, o:o + s_], size=(128, 128), mode='bilinear', align_corners=False)
            h = torch.cat([h, model['enc'](xz.contiguous(memory_format=torch.channels_last))], 1)
    return h.float()
def fwd(x, dense_features=None, src=None):
    h = encode(x, dense_features)
    if DECOMP: return bsccm_heads(model, h, src)   # N128: src None (evaluation / dumps) = unseen -> w0 + mean BSCCM FiLM
    if a.dataset_film: h = model['dataset_adapter'].film(h, 'bsccm')
    return model['reg'](h), model['c3'](h), model['c10'](h), h
if EXT:
    def prep_ifc(x, train):
        x = x.to(DEVICE, non_blocking=True) / torch.as_tensor(ifc.scale, device=DEVICE)[None, :, None, None]
        if train:
            # Per-cell D4 and +-4px translations; the three IFC channels have no directional LED semantics.
            shifts = torch.randint(-4, 5, (len(x), 2), generator=_ext_aug_gen)
            rotations = torch.randint(0, 4, (len(x),), generator=_ext_aug_gen)
            flips = torch.randint(0, 2, (len(x),), generator=_ext_aug_gen)
            transformed = torch.empty_like(x)
            codes = (rotations + 4 * flips).to(x.device)
            for code in range(8):
                sel = codes == code
                part = torch.rot90(x[sel], code % 4, (-2, -1))
                transformed[sel] = part.flip(-1) if code >= 4 else part
            # Batched circular roll with independent row/column indices per cell.
            h, w = x.shape[-2:]; shifts = shifts.to(x.device)
            iy = (torch.arange(h, device=x.device)[None, :] - shifts[:, :1]) % h
            ix = (torch.arange(w, device=x.device)[None, :] - shifts[:, 1:]) % w
            x = transformed.gather(2, iy[:, None, :, None].expand(-1, x.shape[1], -1, w))
            x = x.gather(3, ix[:, None, None, :].expand(-1, x.shape[1], h, -1))
        return x

    def fwd_ifc(x, src=None, return_h=False):   # N128/N140: src = IFC source ids (-1 / None = unseen sample)
        def features(xx):
            enc = model['enc']
            if a.arch in _EXT_VIT_ARCHS: return enc.forward_ext(xx, model['ifc_stem'])
            if a.arch != 'resnet50': return convnext_ifc_features(enc, model['ifc_stem'], xx)   # N128
            h = model['ifc_stem'](xx.contiguous(memory_format=torch.channels_last))
            h = enc.maxpool(enc.act1(enc.bn1(h)))
            h = enc.layer4(enc.layer3(enc.layer2(enc.layer1(h))))
            return enc.forward_head(h)
        with ifc_bn_buffers(), torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
            h = features(x)
            if a.dual_zoom > 1:
                s_ = 128 // a.dual_zoom; o = (128 - s_) // 2
                h = torch.cat([h, features(F.interpolate(x[..., o:o + s_, o:o + s_], size=(128, 128), mode='bilinear', align_corners=False))], 1)
        h = h.float()
        if DECOMP: h = model['decomp'].film(h, src, 'ifc')   # N128: per-sample FiLM (unseen sample: mean over the IFC samples)
        elif a.dataset_film: h = model['dataset_adapter'].film(h, 'sbiad452')
        # Select original reg rows (supports both nn.Linear and ResMLPHead).
        shared = (F.linear(h, model['reg'].weight[IFC_REG_ROWS], model['reg'].bias[IFC_REG_ROWS])
                  if isinstance(model['reg'], nn.Linear) else model['reg'](h)[:, IFC_REG_ROWS])
        shared = shared * model['ifc_affine']['scale'] + model['ifc_affine']['offset']
        out = torch.cat([shared, model['ifc_only'](h)], 1)[:, IFC_ORDER]
        if DECOMP: out = out + model['decomp'].delta_out(h, src, 'ifc')
        return (out, h) if return_h else out

    def ifc_mse(p, y, m):
        m = m.float()
        per_marker = ((p - y).square() * m).sum(0) / m.sum(0).clamp(min=1)
        return per_marker[m.any(0)].mean() if m.any() else p.sum() * 0

    def source_backward(bs_loss, ext_weighted_loss):
        """One backward traversal per source; norms precede the single joint clip."""
        params = [p for p in model.parameters() if p.requires_grad]
        def norm(grads):
            return float(torch.stack([g.detach().float().norm().square() for g in grads if g is not None]).sum().sqrt())
        bs_grads = torch.autograd.grad(bs_loss, params, allow_unused=True)
        bs_norm = norm(bs_grads)
        for p, grad in zip(params, bs_grads): p.grad = grad
        del bs_grads
        ext_grads = torch.autograd.grad(ext_weighted_loss, params, allow_unused=True)
        ext_norm = norm(ext_grads)
        for p, grad in zip(params, ext_grads):
            if grad is not None:
                if p.grad is None: p.grad = grad
                else: p.grad.add_(grad)
        return bs_norm, ext_norm

    @torch.no_grad()
    def evaluate_ifc(save=False):
        was_training = model.training
        if not len(ifc.ev): return dict(n_eval=0, test_donor=ifc.test_donor)   # N128: --ext-test-donor none
        model.eval(); preds, rows = [], []
        lin_preds = []
        _want_lin = bool(save and a.save_ext_eval and LIN)
        _lb_ifc = model['dataset_adapter'].lin_bias_for('sbiad452')[:6].detach() if (LIN and a.dataset_film) else 0
        for x, _y, _m, g in ext_dev:
            if _want_lin:
                p_b, h_b = fwd_ifc(prep_ifc(x, False), return_h=True)
                preds.append(p_b.cpu().numpy())
                lin_preds.append((model['lin'](h_b)[:, :6] + _lb_ifc).cpu().numpy())
            else:
                preds.append(fwd_ifc(prep_ifc(x, False)).cpu().numpy())
            rows.append(g.numpy())
        p, g = np.concatenate(preds), np.concatenate(rows)
        y, m = ifc.y[g], ifc.mask[g]
        metrics = dict(n_eval=len(g), test_donor=ifc.test_donor)
        for j, name in enumerate(ifc.names):
            v = m[:, j]; metrics['n/' + name] = int(v.sum())
            if v.any(): metrics['mse/' + name] = float(np.mean((p[v, j] - y[v, j]) ** 2))
            if v.sum() >= 2 and np.std(y[v, j]) > 0 and np.std(p[v, j]) > 0:
                metrics['r/' + name] = pearson(p[v, j], y[v, j])
        rs = [metrics['r/' + n] for n in ifc.names if 'r/' + n in metrics]
        overlap = [metrics['r/' + n] for n in IFC_SHARED if 'r/' + n in metrics]
        metrics['r_mean'] = float(np.mean(rs)) if rs else None
        metrics['r_overlap'] = float(np.mean(overlap)) if overlap else None
        mses = [metrics['mse/' + n] for n in ifc.names if 'mse/' + n in metrics]
        metrics['masked_mse'] = float(np.mean(mses)) if mses else None
        if _want_lin:
            lp = np.concatenate(lin_preds)
            _thr_meta = IFC_LIN_META if IFC_LIN_META is not None else compute_ifc_lineage_labels(ifc.y, ifc.names, ifc.tr, seed=a.seed)[2]
            _y_all = apply_ifc_lineage_labels(ifc.y, ifc.names, ifc.ev, _thr_meta)
            _y_ev = _y_all[g]
            if save:
                np.savez(a.out + '/eval_ifc_lin.npz', L_lin=lp, Y_lin=_y_ev, G=g, sample=ifc.sample[g])
            _val = _y_ev >= 0
            if _val.any():
                _s = _ext_cls_summary(lp[_val, :5], _y_ev[_val], 5)
                metrics['lin5_bal_acc'] = _s['bal_acc']; metrics['lin5_macro_prec'] = _s['macro_prec']; metrics['lin5_macro_prauc'] = _s['macro_prauc']
        if save: np.savez(a.out + '/eval_ifc.npz', P=p, Y=y, M=m, G=g, sample=ifc.sample[g], names=np.array(ifc.names))
        model.train(was_training)
        return metrics
def _ext_zoom_features(stem, xx):
    def _one(z_in):
        return model['enc'].forward_ext(z_in, stem) if a.arch in _EXT_VIT_ARCHS else convnext_ifc_features(model['enc'], stem, z_in)
    h = _one(xx)
    if a.dual_zoom > 1:
        sz = xx.shape[-1]; s_ = sz // a.dual_zoom; o = (sz - s_) // 2
        xz = F.interpolate(xx[..., o:o + s_, o:o + s_], size=(sz, sz), mode='bilinear', align_corners=False)
        h = torch.cat([h, _one(xz)], 1)
    return h


if EXT_CL:   # N132/N159/N160: Cleanet A8 prep + forward + masked MSE + optional 5-lineage supervision
    def prep_cleanet(x, train):
        x = x.to(DEVICE, non_blocking=True) / torch.as_tensor(cl_data.scale, device=DEVICE)[None, :, None, None]
        if train:
            shifts = torch.randint(-4, 5, (len(x), 2), generator=_cl_aug_gen)
            rotations = torch.randint(0, 4, (len(x),), generator=_cl_aug_gen)
            flips = torch.randint(0, 2, (len(x),), generator=_cl_aug_gen)
            transformed = torch.empty_like(x)
            codes = (rotations + 4 * flips).to(x.device)
            for code in range(8):
                sel = codes == code
                if sel.any():
                    part = torch.rot90(x[sel], code % 4, (-2, -1))
                    transformed[sel] = part.flip(-1) if code >= 4 else part
            h, w = x.shape[-2:]; shifts = shifts.to(x.device)
            iy = (torch.arange(h, device=x.device)[None, :] - shifts[:, :1]) % h
            ix = (torch.arange(w, device=x.device)[None, :] - shifts[:, 1:]) % w
            x = transformed.gather(2, iy[:, None, :, None].expand(-1, x.shape[1], -1, w))
            x = x.gather(3, ix[:, None, None, :].expand(-1, x.shape[1], h, -1))
        return x

    def fwd_cleanet(x, return_h=False):
        with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
            h = _ext_zoom_features(model['cleanet_stem'], x)
        h = h.float()
        if a.dataset_film: h = model['dataset_adapter'].film(h, 'cleanet')
        shared = (F.linear(h, model['reg'].weight[CL_REG_ROWS], model['reg'].bias[CL_REG_ROWS])
                  if isinstance(model['reg'], nn.Linear) else model['reg'](h)[:, CL_REG_ROWS])
        out = shared * model['cleanet_affine']['scale'] + model['cleanet_affine']['offset']
        return (out, h) if return_h else out

    def cleanet_mse(p, y, m):
        m = m.float()
        per_marker = ((p - y).square() * m).sum(0) / m.sum(0).clamp(min=1)
        return per_marker[m.any(0)].mean() if m.any() else p.sum() * 0

    @torch.no_grad()
    def evaluate_cleanet(save=False):
        if cl_dev is None or not len(cl_data.ev): return None
        was_training = model.training; model.eval(); preds, rows = [], []
        lin_preds = []
        _want_lin = bool(save and a.save_ext_eval and LIN)
        _lb_cl = model['dataset_adapter'].lin_bias_for('cleanet')[:6].detach() if (LIN and a.dataset_film) else 0
        for x, _y, _m, g in cl_dev:
            if _want_lin:
                p_b, h_b = fwd_cleanet(prep_cleanet(x, False), return_h=True)
                preds.append(p_b.cpu().numpy())
                lin_preds.append((model['lin'](h_b)[:, :6] + _lb_cl).cpu().numpy())
            else:
                preds.append(fwd_cleanet(prep_cleanet(x, False)).cpu().numpy())
            rows.append(g.numpy())
        p, g = np.concatenate(preds), np.concatenate(rows)
        y, m = cl_data.y[g], cl_data.mask[g]
        res = dict(n_eval=len(g), test_donors=cl_data.test_donors)
        for j, name in enumerate(cl_data.names):
            v = m[:, j]
            if v.sum() >= 2 and np.std(y[v, j]) > 0 and np.std(p[v, j]) > 0:
                res['r/' + name] = pearson(p[v, j], y[v, j])
        rs = [res['r/' + n] for n in cl_data.names if 'r/' + n in res]
        res['r_mean'] = float(np.mean(rs)) if rs else None
        if _want_lin:
            lp = np.concatenate(lin_preds)
            _cy_all, _c_cols, _, _ = compute_cleanet_lineage_labels(cl_data.i_raw, cl_data.sample, cl_data.names, cl_data.ev, seed=a.seed + 999)
            _y_ev = _cy_all[g]
            if save:
                np.savez(a.out + '/eval_cleanet_lin.npz', L_lin=lp, Y_lin=_y_ev, G=g, sample=cl_data.sample[g], active_cols=np.array(_c_cols))
            _val = _y_ev >= 0
            if _val.any():
                _lut = {c: i for i, c in enumerate(_c_cols)}
                _y_loc = np.array([_lut[int(c)] for c in _y_ev[_val]], dtype=np.int64)
                _s = _ext_cls_summary(lp[_val][:, _c_cols], _y_loc, len(_c_cols))
                res['lin5_bal_acc'] = _s['bal_acc']; res['lin5_macro_prec'] = _s['macro_prec']; res['lin5_macro_prauc'] = _s['macro_prauc']
        if save: np.savez(a.out + '/eval_cleanet.npz', P=p, Y=y, M=m, G=g, sample=cl_data.sample[g], names=np.array(cl_data.names))
        model.train(was_training); return res

def _ext_cls_summary(logits_sub, y_local, k):
    from sklearn.metrics import average_precision_score
    _e = logits_sub - logits_sub.max(1, keepdims=True)
    probs = np.exp(_e); probs /= probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    recs, precs, aps = [], [], []
    for c in range(k):
        yc = y_local == c
        if yc.any():
            recs.append(float((pred[yc] == c).mean()))
            pc = pred == c
            precs.append(float((yc[pc]).mean()) if pc.any() else 0.0)
            aps.append(float(average_precision_score(yc.astype(int), probs[:, c])))
    return dict(bal_acc=float(np.mean(recs)) if recs else 0.0,
                macro_prec=float(np.mean(precs)) if precs else 0.0,
                macro_prauc=float(np.mean(aps)) if aps else 0.0)

def pearson(p, y):
    p, y = p - p.mean(), y - y.mean(); return float((p * y).sum() / (np.sqrt((p * p).sum() * (y * y).sum()) + 1e-9))

@torch.no_grad()
def evaluate_lin_packs(save=False):
    if not (EXT_LP and _extlp_eval_packs): return {}
    was_training = model.training; model.eval(); out = {}
    for epk in _extlp_eval_packs:
        _stem = model[f'extlp_stem_{epk.name}']
        _sc = _extlp_scales[epk.name]
        _lb = model['dataset_adapter'].lin_bias_for(epk.name)[:6].detach() if a.dataset_film else 0
        lp_list, y_list, g_list = [], [], []
        for x_b, y_b, r_b in epk.iter_eval_batches(a.bs):
            xd = prep_and_augment(x_b.to(DEVICE, non_blocking=True), _sc, _extlp_aug_gen, train=False, target_size=128)
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
                hp = _ext_zoom_features(_stem, xd)
            hp = hp.float()
            if a.dataset_film: hp = model['dataset_adapter'].film(hp, epk.name)
            logits = model['lin'](hp)[:, :6] + _lb
            lp_list.append(logits.cpu().numpy()); y_list.append(y_b.numpy()); g_list.append(r_b)
        lp, yy, gg = np.concatenate(lp_list), np.concatenate(y_list), np.concatenate(g_list)
        if save:
            np.savez(a.out + f'/eval_{epk.name}.npz', L_lin=lp, Y=yy, G=gg, active_cols=np.array(epk.active_cols))
        lut = {c: i for i, c in enumerate(epk.active_cols)}
        y_loc = np.array([lut[int(c)] for c in yy], dtype=np.int64)
        s = _ext_cls_summary(lp[:, epk.active_cols], y_loc, len(epk.active_cols))
        out[epk.name] = dict(n_eval=len(yy), donors=epk.donor_names_used, active_cols=list(epk.active_cols), **s)
    model.train(was_training); return out
@torch.no_grad()
def evaluate(save=False, tag=''):
    model.eval(); P, C3, G = [], [], []
    C10 = []; L_lin = []
    for raw, ph, g, y, m, k3, k10, _w, *_ in dev:
        xx = prep(raw, ph, g, False); p, l3, l10, h = fwd(xx)
        if LIN: _lin = model['lin'](h) + (model['dataset_adapter'].lin_bias_for('bsccm') if a.dataset_film else 0)
        if a.diag_tta:
            p2, l32, l102, h2 = fwd(diag(xx)); p = (p + p2) / 2; l3 = (l3 + l32) / 2; l10 = (l10 + l102) / 2
            if LIN: _lin = (_lin + model['lin'](h2) + (model['dataset_adapter'].lin_bias_for('bsccm') if a.dataset_film else 0)) / 2
        P.append(p.cpu().numpy()); C3.append(l3.argmax(1).cpu().numpy()); C10.append(l10.argmax(1).cpu().numpy()); G.append(g.numpy())
        if LIN: L_lin.append(_lin.cpu().numpy())
    P, C3, G = np.concatenate(P), np.concatenate(C3), np.concatenate(G); Yt, Mt, k3 = Y[G], Mk[G], c3[G]; r = {}
    if LIN: L_lin = np.concatenate(L_lin)
    for j, n in enumerate(names):
        v = Mt[:, j]
        if v.sum() > 20: r[f'r/{n}'] = pearson(P[v, j], Yt[v, j]); r[f'n/{n}'] = int(v.sum())
    lab = k3 >= 0
    if lab.any():
        r['cls3_acc'] = float((C3[lab] == k3[lab]).mean())
        for j in range(8, 12):   # pooled groups on gated cells: within-class r + class-oracle baseline
            v = lab & Mt[:, j]
            if v.sum() < 50: continue
            mean_by = {k: Yt[v & (k3 == k), j].mean() for k in range(3)}; oracle = np.array([mean_by[k] for k in k3[v]])
            r[f'oracle_classmean_r/{names[j]}'] = pearson(oracle, Yt[v, j]); r[f'r_gated/{names[j]}'] = pearson(P[v, j], Yt[v, j])
            for k, kn in enumerate(['lym', 'gran', 'mono']):
                vk = v & (k3 == k)
                if vk.sum() > 30: r[f'r_within_{kn}/{names[j]}'] = pearson(P[vk, j], Yt[vk, j])
    r['r_mean_markers'] = float(np.mean([r[f'r/{n}'] for n in names[:12] if f'r/{n}' in r]))
    trained = Mk[tr].sum(0) >= 1000   # v5 QC masks can leave a target without training labels (grp:CD123/HLA-DR/CD14 when training on batch 1)
    r['r_mean_markers_valid'] = float(np.mean([r[f'r/{n}'] for j, n in enumerate(names[:12]) if f'r/{n}' in r and trained[j]]))
    r['n_markers_valid'] = int(sum(1 for j, n in enumerate(names[:12]) if f'r/{n}' in r and trained[j]))
    wv = [v for k, v in r.items() if k.startswith('r_within_')]
    if wv: r['fine/within_class_r_mean_grp'] = float(np.mean(wv))
    k10 = c10[G]; l10m = k10 >= 0
    if l10m.sum() > 100:
        C10 = np.concatenate(C10); acc = [(C10[l10m & (k10 == c)] == c).mean() for c in range(10) if (l10m & (k10 == c)).sum() > 5]
        r['fine/cls10_balanced_acc'] = float(np.mean(acc)); r['fine/cls10_recall'] = {int(c): float((C10[l10m & (k10 == c)] == c).mean()) for c in range(10) if (l10m & (k10 == c)).sum() > 5}
        gran = np.isin(k10, [1, 2, 3, 5]); jc = names.index('grp:CD16')
        if (gran & (k10 == 5)).sum() > 5:
            from sklearn.metrics import roc_auc_score
            r['fine/eos_gate_auroc_from_predCD16'] = float(roc_auc_score(k10[gran] == 5, -P[gran, jc]))
    if save:
        _ev_kw = dict(P=P, G=G, C3=C3)
        if LIN:
            _ev_kw['L'] = L_lin[:, :6]
            if L_lin.shape[1] == 7:
                _ev_kw['L7'] = L_lin
        np.savez(a.out + f'/eval_preds{tag}.npz', **_ev_kw)
    model.train(); return r
def _run_args():
    args = vars(a).copy()
    if not MORPH:
        for key in ('morph_aux', 'morph_w'): args.pop(key)
    if not EXT:
        for key in ('ext_ifc', 'ext_w', 'ext_train_donors', 'ext_test_donor'): args.pop(key)
    if not DENSE:
        for key in ('dense_aux', 'dense_w', 'dense_width'): args.pop(key)
    if not AUX:
        for key in ('aux_label', 'aux_w'): args.pop(key)
    if not SHARED:
        for key in ('shared_latent', 'align_w', 'latent_dim', 'g_freeze_epochs', 'g_lr_mult'): args.pop(key)
    if not DECOMP:   # N128
        for key in ('decomp_sources', 'delta_l2'): args.pop(key)
    if not EXT_CL:   # N132 / N149
        for key in ('ext_cleanet', 'ext_cleanet_w', 'ext_cleanet_donors', 'ext_cleanet_test_donors', 'ext_cleanet_lin_w'): args.pop(key)
    elif not a.ext_cleanet_test_donors:
        args.pop('ext_cleanet_test_donors')
    if not EXT_LP:
        for key in ('ext_lin_packs', 'ext_lin_packs_w', 'ext_bbbc_val_donors'): args.pop(key)
    elif not a.ext_bbbc_val_donors:
        args.pop('ext_bbbc_val_donors')
    if not a.dataset_film:
        for key in ('dataset_film', 'dataset_film_l2'): args.pop(key)
    if not a.ext_anneal:
        for key in ('ext_anneal', 'ext_anneal_min'): args.pop(key)
    if not a.save_ext_eval: args.pop('save_ext_eval')
    if not a.init_trunk_from: args.pop('init_trunk_from')
    if not a.grad_ckpt: args.pop('grad_ckpt')
    if not a.vit_img_size: args.pop('vit_img_size')
    if not a.vit_pool: args.pop('vit_pool')
    if not a.reg_mask_only_glob: args.pop('reg_mask_only_glob')
    if not a.fov_re_targets: args.pop('fov_re_targets')
    if not a.lin_pseudo:
        for key in ('lin_pseudo', 'lin_pseudo_w', 'lin_pseudo_tau'): args.pop(key)
    if not COEXP:   # N132
        for key in ('coexp_prior', 'coexp_w', 'coexp_warmup'): args.pop(key)
    if not WF_GAR:
        for key in ('wf_gar', 'wf_cos', 'wf_gar_targets'): args.pop(key)
    elif not a.wf_gar_targets:
        args.pop('wf_gar_targets')
    if a.timm_drop_path == 0.0: args.pop('timm_drop_path')
    if a.led_drop == 0.0: args.pop('led_drop')
    if a.ema == 0.0: args.pop('ema')
    if a.slide_coral == 0.0: args.pop('slide_coral')
    if a.fft_mix == 0.0:
        for key in ('fft_mix', 'fft_rad'): args.pop(key)
    if a.ht_tail == 0: args.pop('ht_tail')
    if not LIN:
        for key in ('lineage_w', 'lineage_auc_w', 'ext_lin_w', 'lin_compl_w', 'lin_la_tau', 'lin_pos_w_cap', 'lin_reg_auc_mult',
                    'lin_consensus_gate', 'lin_reclaim_cd56', 'lin_cosine_scale', 'lin_hard_neg_tau', 'lin_af_decorr', 'lin_hier_w', 'ext_cleanet_lin_w'):
            args.pop(key, None)
    if a.head_mlp == 0: args.pop('head_mlp')
    for key in ('init_full', 'train_panel'):
        if not getattr(a, key): args.pop(key)
    return args
try:
    if a.dump_train_preds or a.dump_features: raise RuntimeError('no wandb for a dump (would append to the finished run)')
    import wandb; run = wandb.init(project=os.environ.get('WANDB_PROJECT', 'BSCCM'), name=os.path.basename(a.out.rstrip('/')), id=os.path.basename(a.out.rstrip('/')), resume='allow', config=_run_args())
except Exception as e: print('wandb off:', e); run = None
_NEW_DEFAULTS = {'stem': 'std', 'zoom': 1, 'dual_zoom': 1, 'lowpass': 0.0, 'phys_aug': 0.0, 'consist': 0.0, 'pseudo': '', 'pseudo_w': 0.3, 'enc_lr_mult': 1.0, 'drop_path': 0.1}   # options added after older checkpoints were written: omitted at default so they still resume
_NEW_DEFAULTS.update(head='mse', hl_mse=0.1, gate_w=0.5, pos_q=0.98, fov_re=0.0,
                     re_shrink=1.0, pair_loss=0.0, fov_batch=0, w_autofl=1.0, panel_head=False, device='cuda', pearson_w=0.0, diag_aug=0.0, diag_tta=0, drop_led='', censor_loss=0)
_NEW_DEFAULTS.update(dense_aux='', dense_w=0.5, dense_width=64)
_NEW_DEFAULTS.update(aux_label='', aux_w=1.0)
_NEW_DEFAULTS.update(init_full='', train_panel='')
_NEW_DEFAULTS.update(ext_ifc='', ext_w=0.5, ext_train_donors='sample0,sample1,sample2', ext_test_donor='sample2')
_NEW_DEFAULTS.update(bottleneck=0, bottleneck_init='')
_NEW_DEFAULTS.update(field_balance=0)
_NEW_DEFAULTS.update(morph_aux='', morph_w=0.0)
_NEW_DEFAULTS.update(dsu=0.0, dsu_stages='3', holdout_split=-1, train_rows='')
_NEW_DEFAULTS.update(rnc='')
_NEW_DEFAULTS.update(shared_latent='', align_w=0.5, latent_dim=32, g_freeze_epochs=2, g_lr_mult=0.1)
_NEW_DEFAULTS.update(decomp_sources=0, delta_l2=0.01)   # N128
_NEW_DEFAULTS.update(ext_cleanet='', ext_cleanet_w=0.5, ext_cleanet_donors='HD PBMC,HD BM 1,HD BM 2')   # N132
_NEW_DEFAULTS.update(coexp_prior='', coexp_w=0.25, coexp_warmup=2)   # N132
_NEW_DEFAULTS.update(wf_gar=0.0, wf_cos=0.5, timm_drop_path=0.0, led_drop=0.0, ema=0.0, slide_coral=0.0, fft_mix=0.0, fft_rad=12, ht_tail=0)   # N134/N136/N137
_NEW_DEFAULTS.update(lineage_w=0.0, lineage_auc_w=0.0, ext_lin_w=0.0)   # N140
_NEW_DEFAULTS.update(lin_compl_w=0.0, lin_la_tau=0.0, lin_pos_w_cap=20.0, lin_reg_auc_mult=0.5)   # N142
_NEW_DEFAULTS.update(head_mlp=0)   # N144
_NEW_DEFAULTS.update(pair_mode='', pair_bag='1')   # N145
_NEW_DEFAULTS.update(ext_lin_packs='', ext_lin_packs_w=0.0)   # N146
_NEW_DEFAULTS.update(ext_cleanet_test_donors='', ext_bbbc_val_donors='', dataset_film=0, dataset_film_l2=1e-3,
                     ext_anneal='', ext_anneal_min=0.15, save_ext_eval=0, init_trunk_from='', grad_ckpt=0,
                     vit_img_size=0, wf_gar_targets='',
                     lin_consensus_gate=0, lin_reclaim_cd56=0, lin_cosine_scale=0.0, lin_hard_neg_tau=0.0,
                     lin_af_decorr=0.0, lin_hier_w=0.0, ext_cleanet_lin_w=0.0,
                     lymph_supcon_w=0.0, lymph_ws_contrast_w=0.0, lymph_con_tau=0.10, lymph_queue_size=768,
                     reg_mask_only_glob=0, fov_re_targets='', lin_pseudo='', lin_pseudo_w=0.35, lin_pseudo_tau=2.0, vit_pool='')   # N149/N151/N154/N155/N159/N160/N165/N168-N170
def _cfg():
    cfg = {k: v for k, v in _run_args().items() if k not in ('workers', 'out', 'adabn', 'dump_train_preds', 'dump_features') and not (k in _NEW_DEFAULTS and v == _NEW_DEFAULTS[k])}
    if EXT: cfg['ifc_setup'] = ifc.identity
    if EXT_CL: cfg['cleanet_setup'] = cl_data.identity   # N132
    if COEXP: cfg['coexp_sha256'] = COEXP_PRIOR['sha256']   # N132
    if MORPH: cfg['morph_sha256'] = morph_sha256
    if DENSE: cfg['dense_setup'] = dense_targets.identity
    if PHYS: cfg['phys_calibration'] = phys_calibration   # pin source row IDs, fitted gain/offsets and method on resume
    if PSEUDO_ID is not None: cfg['pseudo_id'] = PSEUDO_ID   # N040 F3
    if SETUP is not None: cfg['n060_062_setup'] = SETUP
    if a.train_rows: cfg['train_rows_sha'] = TRAIN_ROWS_SHA   # N116 gate XF4: same path, different content -> refuse resume
    if SHARED: cfg['shared_id'] = SHARED_ID   # N131: pin the AE content
    if DECOMP: cfg['decomp_id'] = DECOMP_ID   # N128
    if a.fft_mix > 0: cfg['fft_mix_rad'] = a.fft_rad
    if LIN: cfg['lin_gates'] = LIN_META   # N140
    if a.ext_lin_w > 0: cfg['ifc_lin_meta'] = IFC_LIN_META   # N140
    if a.ext_cleanet_lin_w > 0: cfg['cleanet_lin_meta'] = CL_LIN_META   # N159
    if OOF is not None: cfg['oof_rows_sha'] = __import__('hashlib').sha256(np.asarray(OOF, np.int64).tobytes()).hexdigest()
    if PAIR_MODE: cfg['pair_meta'] = PAIR_PLAN.meta
    if EXT_LP: cfg['ext_lin_packs_setup'] = {pk.name: dict(n=len(pk.rows), donors=pk.donor_names_used) for pk in _extlp_packs}
    return cfg
ck = a.out + '/ckpt.pt'; ep0 = 0; log = []
if os.path.exists(ck):
    s = torch.load(ck, map_location=DEVICE, weights_only=False)
    cfg = _cfg()
    if s.get('cfg') != cfg or not np.array_equal(s.get('tr'), tr) or not np.array_equal(s.get('ev'), ev):
        raise SystemExit(f'refusing to resume {ck}: config/rows differ from the checkpoint (red-team F3)')
    model.load_state_dict(s['m']); opt.load_state_dict(s['o']); sched.load_state_dict(s['s']); ep0, log = s['ep'], s['log']; print('resumed', ep0, flush=True)
    if EMA is not None and 'ema' in s: EMA.load_state_dict(s['ema'])
if SETUP is not None and not (a.dump_train_preds or a.dump_features):
    with open(a.out + '/head_setup.json', 'w') as f: json.dump(SETUP, f, indent=2)
if PHYS and not (a.dump_train_preds or a.dump_features):
    with open(a.out + '/phys_aug_calibration.json', 'w') as f: json.dump(phys_calibration, f, indent=2)
if a.dump_train_preds:   # N040 teacher pass: needs the finished checkpoint (resumed above); writes P,G (+L if LIN) for every training row, then exits
    if not os.path.exists(ck) or ep0 != a.epochs: raise SystemExit('dump-train-preds needs a FINISHED checkpoint in --out (nothing written)')
    model.eval(); _PP, _GG, _LL = [], [], []
    _ctx = EMA.apply_to(model) if EMA is not None else __import__('contextlib').nullcontext()
    with _ctx, torch.no_grad():
        for raw, ph, g, *_ in mk(tr, False):
            xx = prep(raw, ph, g, False)
            _p, _, _, _h = fwd(xx)
            if LIN:
                _lin = model['lin'](_h) + (model['dataset_adapter'].lin_bias_for('bsccm') if a.dataset_film else 0)
            if a.diag_tta:
                _p2, _, _, _h2 = fwd(diag(xx)); _p = (_p + _p2) / 2
                if LIN: _lin = (_lin + model['lin'](_h2) + (model['dataset_adapter'].lin_bias_for('bsccm') if a.dataset_film else 0)) / 2
            _PP.append(_p.float().cpu().numpy()); _GG.append(g.numpy())
            if LIN: _LL.append(_lin[:, :6].float().cpu().numpy())
    _tp_kw = dict(P=np.concatenate(_PP), G=np.concatenate(_GG), names=np.array([str(n) for n in names]))
    if LIN: _tp_kw['L'] = np.concatenate(_LL)
    np.savez(a.out + '/train_preds.npz', **_tp_kw); print('N040: wrote', a.out + '/train_preds.npz', len(tr), 'lin=' + str(LIN), flush=True); sys.exit(0)
if a.dump_features:   # N087: frozen pooled features of the finished model (decoder sweeps); train rows first, then eval rows
    if not os.path.exists(ck) or ep0 != a.epochs: raise SystemExit('dump-features needs a FINISHED checkpoint in --out (nothing written)')
    model.eval(); _HH, _PP, _GG, _SS = [], [], [], []
    _ctx = EMA.apply_to(model) if EMA is not None else __import__('contextlib').nullcontext()
    with _ctx, torch.no_grad():
        for _split, _rows in ((0, tr), (1, ev)):
            for raw, ph, g, *_ in mk(_rows, False):
                _p, _, _, _h = fwd(prep(raw, ph, g, False)); _HH.append(_h.half().cpu().numpy()); _PP.append(_p.float().cpu().numpy())
                _GG.append(g.numpy()); _SS.append(np.full(len(g), _split, np.int8))
    np.savez(a.out + '/features.npz', H=np.concatenate(_HH), P=np.concatenate(_PP), G=np.concatenate(_GG), is_eval=np.concatenate(_SS),
             names=np.array([str(n) for n in names])); print('N087: wrote', a.out + '/features.npz', len(tr), len(ev), flush=True); sys.exit(0)
t0 = time.time(); step = ep0 * len(dtr)
for ep in range(ep0, a.epochs):
    if a.dsu > 0: DSU_HOOK.coin.manual_seed(a.seed + 115 + 100003 * ep)   # gate XF5: per-epoch coin stream, identical after resume
    tl = n = 0; dl = 0.0; rl = 0.0; rk = 0
    dl2_sum = 0.0   # N128
    if SHARED:   # N131: g frozen (no grad, no weight decay) for the first g_freeze_epochs epochs
        for _q in model['reg'].dec.parameters(): _q.requires_grad_(ep >= a.g_freeze_epochs)
        al_sum = 0.0
    if MORPH:
        morph_gen.manual_seed(a.seed + 10100 + ep)
        morph_it = morph_batches()
    if EXT:
        el = gb_sum = gi_sum = gj_sum = 0.0; clip_count = 0
        ext_it = None; _ext_gen.manual_seed(a.seed + 8100 + ep)
        _ext_aug_gen.manual_seed(a.seed + 8103 + ep)
    if EXT_CL:
        cl_el = 0.0; cl_it = None
        _cl_gen.manual_seed(a.seed + 13200 + ep)
        _cl_aug_gen.manual_seed(a.seed + 13202 + ep)
    if COEXP:
        co_sum = 0.0; co_cnt = 0
    wf_sum = 0.0; sc_sum = 0.0; lin_sum = 0.0; el_lin = 0.0; lcon_sum = 0.0   # N134/N136/N140/N165
    if EXT_LP:
        _extlp_aug_gen.manual_seed(a.seed + 14601 + ep)
        _extlp_rngs = {pk.name: np.random.default_rng(a.seed + 14610 + idx + ep * 31) for idx, pk in enumerate(_extlp_packs)}
    if a.fov_batch: dtr.batch_sampler.epoch = ep
    if a.ht_tail > 0: dtr.batch_sampler.epoch = ep
    if PAIR_MODE: dtr.batch_sampler.epoch = ep
    if a.fft_mix > 0: FFT_GEN.manual_seed(a.seed + 13650 + ep)
    for raw, ph, g, y, m, k3, k10, wt, *pz in dtr:
        if a.consist > 0:   # transfer once; both prep calls independently sample raw-count nuisances and the existing translation
            raw, ph, g = raw.to(DEVICE, non_blocking=True), ph.to(DEVICE, non_blocking=True), g.to(DEVICE, non_blocking=True)
        if DENSE:
            dense_target, dense_panel = dense_targets.get(g, DEVICE)   # asserts tr membership AND source draw before reading pixels
            xx, dense_target, dense_weights = prep(raw, ph, g, True, dense_target)
            dense_features = []
            _last_h = fwd(xx, dense_features)
            dense_loss = dense_mse(model['dense'](dense_features[0], dense_panel), dense_target, dense_weights)
            del dense_features
            y, m, k3, k10, wt = y.to(DEVICE), m.to(DEVICE), k3.to(DEVICE), k10.to(DEVICE), wt.to(DEVICE); p, l3, l10, _ = _last_h
        else:
            y, m, k3, k10, wt = y.to(DEVICE), m.to(DEVICE), k3.to(DEVICE), k10.to(DEVICE), wt.to(DEVICE); _last_h = fwd(prep(raw, ph, g, True), src=SRC_OF_ROW[g.to(DEVICE)] if DECOMP else None); p, l3, l10, _ = _last_h
        if a.censor_loss:   # true value <= label on censored cells: replace the target by the (detached) prediction where it is already below
            cz = pz[0].to(DEVICE); y = torch.where(cz & (p.detach() < y), p.detach().to(y.dtype), y)
        if PAIR_MODE:
            reg = bag_ot_loss(p, g.to(DEVICE), y, PAIR_PLAN, PAIR_TENSORS)
        elif not NNEW:  # legacy arithmetic and model state layout remain unchanged at defaults
            # N100 (red-team #1, reproduced): with --field-balance divide by the number of measured cells, not the weight sum, so the
            # per-batch estimate is unbiased for the field-balanced objective (sum-normalisation halved singleton fields' share)
            _den = m.sum(0) if a.field_balance else (m * wt).sum(0)
            reg = (((p - y) ** 2) * m * wt).sum(0) / _den.clamp(min=1e-6); reg = reg[m.any(0)].mean()
        else:
            gg = g.to(DEVICE); fit_p = p
            if 'readout' in model: fit_p = model['readout'](p, l3, FOV_INDEX[gg], SLIDE_INDEX[gg])
            mse = (fit_p - y).square()
            value = model['reg'].cell_loss(_last_h[3], y) + a.hl_mse * mse if a.head == 'hlgauss' else mse
            if WF_GAR and WF_GAR_MASK is not None:   # N155: selective within-FOV GAR on noisy targets only; global MSE on clean targets
                _mw = m * wt
                _mse_k = (value * _mw).sum(0) / _mw.sum(0).clamp_min(1e-6)
                _wf_k, _wf_ok = within_fov_gar_loss(p, y, m, FOV_INDEX[gg], TARGET_WEIGHT, cos_w=a.wf_cos, return_per_target=True)
                _use_wf = WF_GAR_MASK & _wf_ok
                _comb_k = torch.where(_use_wf, (1.0 - a.wf_gar) * _mse_k + a.wf_gar * _wf_k, _mse_k)
                _act_w = m.any(0).to(p.dtype) * TARGET_WEIGHT.to(p.dtype)
                reg = (_comb_k * _act_w).sum() / _act_w.sum().clamp_min(1e-6)
                if _use_wf.any():
                    wf_sum += float(_wf_k[_use_wf].mean().detach())
            else:
                reg = masked_mean(value, m, wt, TARGET_WEIGHT)
                if WF_GAR:   # N134/N137: blend global MSE anchor with O(N) within-FOV GAR centered MSE (+ optional cosine)
                    _wf = within_fov_gar_loss(p, y, m, FOV_INDEX[gg], TARGET_WEIGHT, cos_w=a.wf_cos)
                    reg = (1.0 - a.wf_gar) * reg + a.wf_gar * _wf
                    wf_sum += float(_wf.detach())
            if a.head == 'twopart': reg = reg + a.gate_w * model['reg'].gate_loss(_last_h[3], y, m, wt, TARGET_WEIGHT)
            if 'readout' in model: reg = reg + model['readout'].penalty(a.fov_re, a.re_shrink, TARGET_WEIGHT)
            if a.pair_loss: reg = reg + a.pair_loss * pair_difference_loss(p, y, m, FOV_INDEX[gg], TARGET_WEIGHT, gg)
            if a.pearson_w > 0:   # per-target masked batch Pearson on the shared prediction (label units), targets weighted like the MSE
                mm = m.float() * wt; nn_ = mm.sum(0); ok = (nn_ >= 8) & (TARGET_WEIGHT > 0)
                pc = p - (p * mm).sum(0) / nn_.clamp(min=1); yc = y - (y * mm).sum(0) / nn_.clamp(min=1)
                rr = (pc * yc * mm).sum(0) / torch.sqrt((pc.square() * mm).sum(0) * (yc.square() * mm).sum(0) + 1e-6)   # eps inside sqrt: finite grad at zero variance
                if ok.any(): reg = reg + a.pearson_w * (1 - rr[ok]).mean()
        if (k3 >= 0).any():
            ce3 = F.cross_entropy(l3, k3, ignore_index=-1)
            if a.focal_c10 > 0:   # class-balanced focal loss on the 10 fine gates
                v10 = k10 >= 0; lp = F.log_softmax(l10[v10], 1); pt = lp.gather(1, k10[v10, None])[:, 0]
                ce10 = (-(C10W[k10[v10]]) * (1 - pt.exp()) ** a.focal_c10 * pt).mean() if v10.any() else p.sum() * 0
            else: ce10 = F.cross_entropy(l10, k10, ignore_index=-1)
            ce = ce3 + ce10
        else: ce = p.sum() * 0
        if a.dann > 0:
            rt, pt_, gt, *_ = next(it_tgt); _, _, _, ht = fwd(prep(rt, pt_, gt, True)); _, _, _, hs = _last_h
            hh = torch.cat([hs, ht]); dl_ = torch.cat([torch.zeros(len(hs)), torch.ones(len(ht))]).to(DEVICE)
            ce = ce + a.dann * F.binary_cross_entropy_with_logits(model['dom'](_GRL.apply(hh, 1.0))[:, 0], dl_)
        consistency = p.new_zeros(())
        if a.consist > 0:
            p2, _, _, _ = fwd(prep(raw, ph, g, True))
            consistency = F.mse_loss(p, p2)   # all K regression predictions; symmetric gradients, no labels or target-draw images
        loss = reg + a.w_cls * ce
        if SHARED:   # N131: z_img -> stopgrad h(measured labels), only cells with >= 1 measured AE input
            _mi = m.index_select(1, AE_COLS).bool(); _sel = _mi.any(1)
            with torch.no_grad(): _zt = AE_H(y.index_select(1, AE_COLS).float(), _mi)
            _zi = model['reg'].z(_last_h[3])
            _al = ((_zi - _zt) ** 2).mean(1)[_sel].mean() if _sel.any() else _zi.sum() * 0
            loss = loss + a.align_w * _al; al_sum += float(_al.detach())
        if a.rnc:   # N119: per-target Rank-N-Contrast on the pooled feature (labelled cells of each target only)
            rnc_l, rnc_k = model['rnc'](_last_h[3], y, m > 0); loss = loss + RNC['w'] * rnc_l; rl += float(rnc_l.detach()); rk += rnc_k
        if MORPH:
            mr, mph, mg, mz = next(morph_it)
            mh = encode(prep(mr, mph, mg, True))
            loss = loss + a.morph_w * morph_mse(model['morph'](mh), mz.to(DEVICE))
        if DENSE: loss = loss + a.dense_w * dense_loss
        if AUX:   # N075: masked MSE of the alternative-label head on the shared features
            y2, m2 = pz[-2].to(DEVICE), pz[-1].to(DEVICE).float(); p2a = model['reg2'](_last_h[3])
            r2 = ((p2a - y2) ** 2 * m2).sum(0) / m2.sum(0).clamp(min=1e-6); loss = loss + a.aux_w * (r2[m2.any(0)].mean() if m2.any() else p2a.sum() * 0)
        if a.pseudo:
            py, pm = pz[0].to(DEVICE), pz[1].to(DEVICE).float()
            preg = (((p.float() - py) ** 2) * pm).sum(0) / pm.sum(0).clamp(min=1e-6); loss = loss + a.pseudo_w * (preg[pm.any(0)].mean() if pm.any() else p.sum() * 0)
        if a.consist > 0: loss = loss + a.consist * consistency
        if COEXP and ep >= a.coexp_warmup:   # N132: within-lymphocyte Cleanet co-expression Pearson loss on unmeasured targets
            _col, _cok = coexp_loss(p, y, m, COEXP_PRIOR)
            if _cok > 0:
                loss = loss + a.coexp_w * _col; co_sum += float(_col.detach()); co_cnt += 1
        if a.slide_coral > 0:   # N136: within-draw multi-slide latent moment alignment
            _sw = HT_ROW_W[g.to(DEVICE)] if a.ht_tail > 0 else None
            _sc = slide_coral_loss(_last_h[3], SLIDE_INDEX_TR[g.to(DEVICE)], sample_weight=_sw)
            loss = loss + a.slide_coral * _sc; sc_sum += float(_sc.detach())
        if LIN:   # N140/N142/N149/N159/N160: multi-label logit-adjusted focal / hier / hard-neg AUROC / FOV-af decorr
            _gg_lin = g.to(DEVICE); _lyb, _lmb = LIN_Y[_gg_lin], LIN_M[_gg_lin]
            _lb_bs = model['dataset_adapter'].lin_bias_for('bsccm') if a.dataset_film else 0
            if a.lin_hier_w > 0:
                _llog6, _, _ = model['lin'].forward_parts(_last_h[3])
                _llog = _llog6 + (_lb_bs[:6] if a.dataset_film else 0)
                _llog6 = _llog
            else:
                _llog = model['lin'](_last_h[3]) + _lb_bs
                _llog6 = _llog[:, :6]
            _lloss = _llog.sum() * 0.0
            if a.lineage_w > 0:
                if a.lin_la_tau > 0:
                    _lloss = _lloss + a.lineage_w * multilabel_logit_adjusted_focal(_llog6, _lyb, _lmb, LIN_PW, LIN_PI, tau_la=a.lin_la_tau)
                else:
                    _lloss = _lloss + a.lineage_w * masked_focal_bce(_llog6, _lyb, _lmb, LIN_PW)
            if a.lin_compl_w > 0:
                _lloss = _lloss + a.lin_compl_w * complementary_lineage_nll(_llog, _lyb, _lmb, LIN_PW, LIN_PI7, tau_la=a.lin_la_tau)
            if a.lineage_auc_w > 0:
                _lloss = _lloss + a.lineage_auc_w * within_slide_pairwise_auc_loss(_llog6, _lyb, _lmb, hard_neg_tau=a.lin_hard_neg_tau)
                if a.lin_reg_auc_mult > 0:
                    _lloss = _lloss + (a.lineage_auc_w * a.lin_reg_auc_mult) * within_slide_pairwise_auc_loss(p[:, LIN_REG_COLS], _lyb, _lmb, hard_neg_tau=a.lin_hard_neg_tau)
            if a.lin_af_decorr > 0 and AF_FOV_TR is not None:
                _lloss = _lloss + a.lin_af_decorr * neg_autofl_decorr_loss(_llog6, _lyb, _lmb, AF_FOV_TR[_gg_lin])
            if LIN_PY is not None and a.lin_pseudo_w > 0:
                _lp_mask = LIN_PM[_gg_lin]
                if bool(_lp_mask.any().item()):
                    _tau_lp = float(a.lin_pseudo_tau)
                    with torch.no_grad():
                        _qt_lp = F.softmax(LIN_PY[_gg_lin][_lp_mask] / _tau_lp, dim=-1)
                    _lkl = F.kl_div(F.log_softmax(_llog6[_lp_mask] / _tau_lp, dim=-1), _qt_lp, reduction='batchmean') * (_tau_lp * _tau_lp)
                    _lloss = _lloss + a.lin_pseudo_w * _lkl
            _bs_con_z = _bs_con_y = None
            if LYMPH_CON:
                _z_bs = model['lymph_proj'](_last_h[3])
                _lcon = _z_bs.sum() * 0.0
                if a.lymph_ws_contrast_w > 0:
                    _lcon = _lcon + a.lymph_ws_contrast_w * within_slide_lymph_contrast(
                        _z_bs, _llog6, _lyb, _lmb, queue=LYMPH_Q, tau=a.lymph_con_tau,
                    )
                _bp_m = _lmb[:, :3] & (_lyb[:, :3] > 0.5)
                _bp_ok = _bp_m.sum(1) == 1
                if bool(_bp_ok.any().item()):
                    _bs_con_z = _z_bs[_bp_ok]
                    _bs_con_y = _bp_m[_bp_ok].to(dtype=torch.long).argmax(dim=1)
                    if a.lymph_supcon_w > 0:
                        _lcon = _lcon + a.lymph_supcon_w * cross_corpus_lymph_supcon(
                            _bs_con_z, _bs_con_y, True, queue=LYMPH_Q, tau=a.lymph_con_tau,
                        )
                _lloss = _lloss + _lcon
                lcon_sum += float(_lcon.detach())
            loss = loss + _lloss; lin_sum += float(_lloss.detach())
        if DECOMP: _dl2 = model['decomp'].l2(); loss = loss + a.delta_l2 * _dl2; dl2_sum += float(_dl2.detach())   # N128: all delta heads, in the BSCCM loss term
        if a.dataset_film: _dfl2 = model['dataset_adapter'].l2(); loss = loss + a.dataset_film_l2 * _dfl2; dl2_sum += float(_dfl2.detach())   # N149
        if EXT_CL or (EXT and EXT_LP):   # N132 / N149 / N159 / N160 / N165: sequential per-source backward keeps peak VRAM = 1 source
            _ext_mult = float(a.ext_anneal_min + 0.5 * (1.0 - a.ext_anneal_min) * (1.0 + np.cos(np.pi * ep / max(a.epochs - 1, 1)))) if a.ext_anneal == 'cosine' else 1.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if LYMPH_CON and _bs_con_z is not None:
                LYMPH_Q.enqueue(_bs_con_z, _bs_con_y, True)
            step_loss = float(loss.detach())
            if EXT:
                ext_x, ext_y, ext_m, ext_g = next_ext_batch()
                if a.ext_lin_w > 0:
                    ext_p, ext_h = fwd_ifc(prep_ifc(ext_x, True), src=None, return_h=True)
                    _ey_b = IFC_LIN_Y[ext_g.to(DEVICE)]
                    if a.lin_hier_w > 0:
                        _, _ec4, _ef3 = model['lin'].forward_parts(ext_h)
                        ext_lin_ce = a.lin_hier_w * hier_ext_loss(_ec4, _ef3, _ey_b, (0, 1, 2, 3, 4), IFC_LIN_W)
                    else:
                        _lin_ifc = model['lin'](ext_h)[:, :6] + (model['dataset_adapter'].lin_bias_for('sbiad452')[:6] if a.dataset_film else 0)
                        ext_lin_ce = ext_lineage_ce(_lin_ifc, _ey_b, IFC_LIN_W)
                    el_lin += float(ext_lin_ce.detach())
                    if LYMPH_CON and a.lymph_supcon_w > 0:
                        _ze_ifc = model['lymph_proj'](ext_h)
                        _sce_ifc = cross_corpus_lymph_supcon(_ze_ifc, _ey_b, False, queue=LYMPH_Q, tau=a.lymph_con_tau)
                        lcon_sum += float(_sce_ifc.detach())
                    else:
                        _ze_ifc = None; _sce_ifc = 0.0
                else:
                    ext_p = fwd_ifc(prep_ifc(ext_x, True), src=None)
                    ext_lin_ce = ext_p.sum() * 0.0; _ze_ifc = None; _sce_ifc = 0.0
                ext_loss = ifc_mse(ext_p, ext_y.to(DEVICE), ext_m.to(DEVICE))
                _ext_tot = _ext_mult * (a.ext_w * ext_loss + a.ext_lin_w * ext_lin_ce + (a.lymph_supcon_w * _sce_ifc if LYMPH_CON and a.lymph_supcon_w > 0 else 0.0))
                _ext_tot.backward()
                if LYMPH_CON and _ze_ifc is not None:
                    LYMPH_Q.enqueue(_ze_ifc, _ey_b, False)
                el += float(ext_loss.detach()); step_loss += float(_ext_tot.detach())
            if EXT_CL:
                cl_x, cl_y, cl_m, _cl_g = next_cl_batch()
                if a.ext_cleanet_lin_w > 0:
                    cl_p, cl_h = fwd_cleanet(prep_cleanet(cl_x, True), return_h=True)
                    _cy_b = CL_LIN_Y[_cl_g.to(DEVICE)]
                    if a.lin_hier_w > 0:
                        _, _cc4, _cf3 = model['lin'].forward_parts(cl_h)
                        cl_lin_ce = a.lin_hier_w * hier_ext_loss(_cc4, _cf3, _cy_b, CL_LIN_COLS, CL_LIN_W)
                    else:
                        _lin_cl = model['lin'](cl_h)[:, :6] + (model['dataset_adapter'].lin_bias_for('cleanet')[:6] if a.dataset_film else 0)
                        cl_lin_ce = masked_ext_lineage_ce(_lin_cl, _cy_b, CL_LIN_COLS, class_weights=CL_LIN_W)
                    el_lin += float(cl_lin_ce.detach())
                    if LYMPH_CON and a.lymph_supcon_w > 0:
                        _ze_cl = model['lymph_proj'](cl_h)
                        _sce_cl = cross_corpus_lymph_supcon(_ze_cl, _cy_b, False, queue=LYMPH_Q, tau=a.lymph_con_tau)
                        lcon_sum += float(_sce_cl.detach())
                    else:
                        _ze_cl = None; _sce_cl = 0.0
                else:
                    cl_p = fwd_cleanet(prep_cleanet(cl_x, True))
                    cl_lin_ce = cl_p.sum() * 0.0; _ze_cl = None; _sce_cl = 0.0
                cl_loss = cleanet_mse(cl_p, cl_y.to(DEVICE), cl_m.to(DEVICE))
                _cl_tot = _ext_mult * (a.ext_cleanet_w * cl_loss + a.ext_cleanet_lin_w * cl_lin_ce + (a.lymph_supcon_w * _sce_cl if LYMPH_CON and a.lymph_supcon_w > 0 else 0.0))
                _cl_tot.backward()
                if LYMPH_CON and _ze_cl is not None:
                    LYMPH_Q.enqueue(_ze_cl, _cy_b, False)
                cl_el += float(cl_loss.detach()); step_loss += float(_cl_tot.detach())
            if EXT_LP and a.ext_lin_packs_w > 0:
                _w_pk = float(_ext_mult * a.ext_lin_packs_w) / len(_extlp_packs)
                for pk in _extlp_packs:
                    _xp, _yp = pk.sample_batch(a.bs, _extlp_rngs[pk.name])
                    _xp_dev = prep_and_augment(_xp.to(DEVICE, non_blocking=True), _extlp_scales[pk.name], _extlp_aug_gen, train=True, target_size=128)
                    _yp_dev = _yp.to(DEVICE)
                    with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
                        _hp = _ext_zoom_features(model[f'extlp_stem_{pk.name}'], _xp_dev)
                    _hpf = _hp.float()
                    if a.dataset_film: _hpf = model['dataset_adapter'].film(_hpf, pk.name)
                    if a.lin_hier_w > 0:
                        _, _pc4, _pf3 = model['lin'].forward_parts(_hpf)
                        _lp_loss = a.lin_hier_w * hier_ext_loss(_pc4, _pf3, _yp_dev, pk.active_cols)
                    else:
                        _lb_pk = model['dataset_adapter'].lin_bias_for(pk.name)[:6] if a.dataset_film else 0
                        _lp_loss = masked_ext_lineage_ce(model['lin'](_hpf)[:, :6] + _lb_pk, _yp_dev, pk.active_cols)
                    _lp_tot = _w_pk * _lp_loss
                    if LYMPH_CON and a.lymph_supcon_w > 0:
                        _ze_pk = model['lymph_proj'](_hpf)
                        _sce_pk = cross_corpus_lymph_supcon(_ze_pk, _yp_dev, False, queue=LYMPH_Q, tau=a.lymph_con_tau)
                        _lp_tot = _lp_tot + float(_ext_mult * a.lymph_supcon_w) / len(_extlp_packs) * _sce_pk
                        lcon_sum += float(_sce_pk.detach())
                    else:
                        _ze_pk = None
                    _lp_tot.backward()
                    if LYMPH_CON and _ze_pk is not None:
                        LYMPH_Q.enqueue(_ze_pk, _yp_dev, False)
                    el_lin += float(_lp_loss.detach()); step_loss += float(_lp_tot.detach())
            gj = float(nn.utils.clip_grad_norm_(model.parameters(), 2.0))
            if EXT: gj_sum += gj; clip_count += int(gj > 2.0)
            opt.step(); sched.step()
            if EMA is not None: EMA.update(model)
            tl += step_loss; n += 1; step += 1
            if step % 200 == 0:
                print(f'ep {ep} step {step}/{steps} loss {tl/n:.4f} {time.time()-t0:.0f}s', flush=True)
                if run: run.log({'train/loss': tl / n}, step=step)
            continue
        if EXT:
            bs_loss = loss
            ext_x, ext_y, ext_m, ext_g = next_ext_batch()
            if a.ext_lin_w > 0:
                ext_p, ext_h = fwd_ifc(prep_ifc(ext_x, True), src=IFC_SRC_OF_ROW[ext_g].to(DEVICE) if DECOMP else None, return_h=True)
                ext_lin_ce = ext_lineage_ce(model['lin'](ext_h), IFC_LIN_Y[ext_g.to(DEVICE)], IFC_LIN_W)
                el_lin += float(ext_lin_ce.detach())
            else:
                ext_p = fwd_ifc(prep_ifc(ext_x, True), src=IFC_SRC_OF_ROW[ext_g].to(DEVICE) if DECOMP else None)
                ext_lin_ce = ext_p.sum() * 0.0
            ext_loss = ifc_mse(ext_p, ext_y.to(DEVICE), ext_m.to(DEVICE))
            ext_weighted = a.ext_w * ext_loss + a.ext_lin_w * ext_lin_ce
            loss = loss + ext_weighted
            el += float(ext_loss.detach())
        opt.zero_grad(set_to_none=True)
        if EXT:
            gb, gi = source_backward(bs_loss, ext_weighted)
            gj = float(nn.utils.clip_grad_norm_(model.parameters(), 2.0))
            gb_sum += gb; gi_sum += gi; gj_sum += gj; clip_count += int(gj > 2.0)
            if DENSE: dl += float(dense_loss.detach())
        else:
            loss.backward()
            if LYMPH_CON and LIN and _bs_con_z is not None:
                LYMPH_Q.enqueue(_bs_con_z, _bs_con_y, True)
        if DENSE and not EXT:   # N074 red-team MINOR-2: clip decoder separately so the scalar path keeps the control's effective step size
            nn.utils.clip_grad_norm_([q for k_, q in model.named_parameters() if not k_.startswith('dense.')], 2.0); nn.utils.clip_grad_norm_(model['dense'].parameters(), 2.0)
            dl += float(dense_loss.detach())
        elif EXT_LP and not EXT:
            if a.ext_lin_packs_w > 0:
                _w_pk = float(a.ext_lin_packs_w) / len(_extlp_packs)
                for pk in _extlp_packs:
                    _xp, _yp = pk.sample_batch(a.bs, _extlp_rngs[pk.name])
                    _xp_dev = prep_and_augment(_xp.to(DEVICE, non_blocking=True), _extlp_scales[pk.name], _extlp_aug_gen, train=True, target_size=128)
                    with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
                        _hp = _ext_zoom_features(model[f'extlp_stem_{pk.name}'], _xp_dev)
                    _hpf = _hp.float()
                    if a.dataset_film: _hpf = model['dataset_adapter'].film(_hpf, pk.name)
                    if a.lin_hier_w > 0:
                        _, _pc4, _pf3 = model['lin'].forward_parts(_hpf)
                        _lp_loss = a.lin_hier_w * hier_ext_loss(_pc4, _pf3, _yp.to(DEVICE), pk.active_cols)
                    else:
                        _lb_pk = model['dataset_adapter'].lin_bias_for(pk.name)[:6] if a.dataset_film else 0
                        _lp_loss = masked_ext_lineage_ce(model['lin'](_hpf)[:, :6] + _lb_pk, _yp.to(DEVICE), pk.active_cols)
                    (_w_pk * _lp_loss).backward()
                    el_lin += float(_lp_loss.detach())
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        elif not EXT: nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        if EMA is not None: EMA.update(model)
        tl += loss.item(); n += 1; step += 1
        if step % 200 == 0:
            print(f'ep {ep} step {step}/{steps} loss {tl/n:.4f} {time.time()-t0:.0f}s', flush=True)
            if run: run.log({'train/loss': tl / n}, step=step)
    _save_final = (ep + 1 == a.epochs)
    if EMA is not None:
        with EMA.apply_to(model):
            r = evaluate(save=_save_final)
            if EXT: r['ifc'] = evaluate_ifc(save=_save_final)
            if _save_final and a.save_ext_eval:
                if EXT_CL and cl_dev is not None: r['cleanet_eval'] = evaluate_cleanet(save=True)
                if EXT_LP and _extlp_eval_packs: r.update({f'{k}_eval': v for k, v in evaluate_lin_packs(save=True).items()})
    else:
        r = evaluate(save=_save_final)
        if EXT: r['ifc'] = evaluate_ifc(save=_save_final)
        if _save_final and a.save_ext_eval:
            if EXT_CL and cl_dev is not None: r['cleanet_eval'] = evaluate_cleanet(save=True)
            if EXT_LP and _extlp_eval_packs: r.update({f'{k}_eval': v for k, v in evaluate_lin_packs(save=True).items()})
    r.update(epoch=ep + 1, train_loss=tl / n, secs=time.time() - t0)
    if EXT:
        r['ifc_train_loss'] = el / max(n, 1)
        r.update(grad_norm_bsccm=gb_sum / n, grad_norm_ifc_weighted=gi_sum / n,
                 grad_norm_joint=gj_sum / n, clip_count=clip_count, clip_fraction=clip_count / n)
    if DENSE: r['dense_loss'] = dl / max(n, 1)
    if a.rnc: r.update(rnc_loss=rl / max(n, 1), rnc_targets_per_step=rk / max(n, 1))
    if SHARED: r.update(align_loss=al_sum / max(n, 1), g_trainable=bool(ep >= a.g_freeze_epochs))
    if DECOMP: r.update(decomp_delta_sq=dl2_sum / max(n, 1), decomp_film_gamma_rms=float(model['decomp'].gamma.detach().square().mean().sqrt()))   # N128
    if a.dataset_film: r.update(dataset_film_l2=dl2_sum / max(n, 1), dataset_film_gamma_rms=float(model['dataset_adapter'].gamma.detach().square().mean().sqrt()))   # N149
    if EXT_CL: r['cleanet_train_loss'] = cl_el / max(n, 1)
    if COEXP: r.update(coexp_loss=co_sum / max(co_cnt, 1), coexp_steps=co_cnt)
    if WF_GAR: r['wf_gar_loss'] = wf_sum / max(n, 1)
    if a.slide_coral > 0: r['slide_coral_loss'] = sc_sum / max(n, 1)
    if LIN: r['lin_loss'] = lin_sum / max(n, 1)
    if LYMPH_CON: r['lymph_con_loss'] = lcon_sum / max(n, 1)
    if a.ext_lin_w > 0 or a.ext_cleanet_lin_w > 0 or EXT_LP: r['ext_lin_ce'] = el_lin / max(n, 1)
    log.append(r); print(json.dumps(r, default=float), flush=True)
    if run: run.log({f'eval/{k}': v for k, v in r.items() if not isinstance(v, dict)}, step=step)
    _ckpt = {'m': model.state_dict(), 'o': opt.state_dict(), 's': sched.state_dict(), 'ep': ep + 1, 'log': log, 'tr': tr, 'ev': ev, 'cfg': _cfg()}
    if EMA is not None: _ckpt['ema'] = EMA.state_dict()
    torch.save(_ckpt, ck + '.tmp'); os.replace(ck + '.tmp', ck)
if a.adabn:   # unsupervised test-time BN recalibration on target-batch images from TRAINING FOVs (split 0; labels never read)
    assert a.protocol in ('b1to0', 'b0to1'), 'adabn: batch hold-out protocols only'
    tb = 0 if a.protocol == 'b1to0' else 1; tgt = np.random.default_rng(0).permutation(np.where((b == tb) & (sp == 0) & has)[0])[:a.adabn]
    for m_ in model['enc'].modules():
        if isinstance(m_, nn.modules.batchnorm._BatchNorm): m_.reset_running_stats(); m_.momentum = None
    model.train()
    with torch.no_grad():
        for raw, ph, g, *_ in mk(tgt, False): fwd(prep(raw, ph, g, False))
    ra = evaluate(save=True, tag='_adabn'); print('ADABN', json.dumps(ra, default=float), flush=True)
    json.dump({'args': _run_args(), 'n_adabn': len(tgt), 'final': ra}, open(a.out + '/result_adabn.json', 'w'), indent=1, default=float)
if OOF is not None:   # N114: predictions for the held-out SOURCE rows (never trained on), written before result.json
    model.eval(); _PP, _GG = [], []
    _ema_ctx = EMA.apply_to(model) if EMA is not None else __import__('contextlib').nullcontext()
    with _ema_ctx, torch.no_grad():
        for raw, ph, g, *_ in mk(OOF, False): _p = fwd(prep(raw, ph, g, False))[0]; _PP.append(_p.float().cpu().numpy()); _GG.append(g.numpy())
    _GG = np.concatenate(_GG); assert np.array_equal(np.sort(_GG), np.sort(OOF))
    np.savez(a.out + '/oof_preds.npz', P=np.concatenate(_PP), G=_GG, names=np.array([str(n) for n in names]), split=a.holdout_split); print('N114: wrote', a.out + '/oof_preds.npz', len(OOF), flush=True)
if a.dsu > 0: print(f'N115 DSU applied {DSU_HOOK.applied}/{DSU_HOOK.calls} hook calls', flush=True)
if run: run.finish()
_extra = {'led_weights': model['enc'].led_weights(), 'led_channels': CH + (['phase'] if a.phase else [])} if a.arch in _N053 else {}   # N053
json.dump({'args': _run_args(), 'final': log[-1], 'log': log, 'n_train': len(tr), 'n_eval': len(ev), 'targets': names, **_extra}, open(a.out + '/result.json', 'w'), indent=1, default=float)
