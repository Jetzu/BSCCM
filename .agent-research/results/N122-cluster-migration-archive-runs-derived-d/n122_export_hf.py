"""N122: weights-only HF export of the E12 ensemble members and SSL encoders not yet released (N103 ConvNeXt-B, N110 ConvNeXt-L, N110 B400),
plus one tar of the predictions of ALL runs (result.json, eval_preds*.npz, train_preds.npz, test_preds.npz, oof_preds.npz; no labels,
no checkpoints). Same per-model format as scripts/export_hf.py (N089): weights.safetensors (fp32 model state dict) + config.json
(source run, epochs, train config, final log entry) + eval_preds.npz + result.json; SSL: encoder.safetensors (+ projector.safetensors) +
config.json. Optimizer/scheduler/RNG states and row lists are NOT exported.
usage: python3 -I n122_export_hf.py STAGE_DIR"""
import sys, os, json, shutil, glob, tarfile, torch
from safetensors.torch import save_file
RUNS = '/hnvme/workspace/v181bb10-bsccm/runs'
FT = {   # HF path -> run prefix (+ _b10 = trained on draw 1, tested on draw 0; _b01 the reverse)
    'ensemble_E12/convnext_b_plain/seed0': 'n103_cnxb_plain_s0', 'ensemble_E12/convnext_b_plain/seed1': 'n103_cnxb_plain_s1',
    'ensemble_E12/convnext_b_composite/twopart_fovre': 'n103_cnxb_tpfov_s0', 'ensemble_E12/convnext_b_composite/panel': 'n103_cnxb_panel_s0',
    'ensemble_E12/convnext_l_plain/seed0': 'n110_cnxl_plain_s0', 'ensemble_E12/convnext_l_plain/seed1': 'n110_cnxl_plain_s1',
    'ensemble_E12/convnext_l_composite/twopart_fovre': 'n110_cnxl_tpfov_s0', 'ensemble_E12/convnext_l_composite/panel': 'n110_cnxl_panel_s0'}
SSL = {   # exN = draw N excluded from SSL pre-training
    'ssl_encoders/convnext_b_ssl200_trained_on_draw1': 'n103_ssl_cnxb_200_ex0', 'ssl_encoders/convnext_b_ssl200_trained_on_draw0': 'n103_ssl_cnxb_200_ex1',
    'ssl_encoders/convnext_l_ssl200_trained_on_draw1': 'n110_ssl_cnxl_200_ex0', 'ssl_encoders/convnext_l_ssl200_trained_on_draw0': 'n110_ssl_cnxl_200_ex1',
    'ssl_encoders/convnext_b_ssl400_trained_on_draw1': 'n110_ssl_cnxb_400_ex0', 'ssl_encoders/convnext_b_ssl400_trained_on_draw0': 'n110_ssl_cnxb_400_ex1'}
PRED = ('result.json', 'eval_preds.npz', 'eval_preds_adabn.npz', 'train_preds.npz', 'test_preds.npz', 'oof_preds.npz')


def clean(sd): return {k: v.detach().float().contiguous().clone() for k, v in sd.items() if torch.is_tensor(v)}


def ft(dst, run):   # writes into dst.part, renamed to dst only when complete (gate 37d5b52f XF2: a retry never skips a partial model)
    fin, dst = dst, dst + '.part'; shutil.rmtree(dst, ignore_errors=True)
    s = torch.load(f'{RUNS}/{run}/ckpt.pt', map_location='cpu', weights_only=False); os.makedirs(dst)
    save_file(clean(s['m']), f'{dst}/weights.safetensors')
    json.dump(dict(source_run=run, epochs_done=s.get('ep'), train_config=s.get('cfg'), final_log=(s.get('log') or [None])[-1]),
              open(f'{dst}/config.json', 'w'), indent=1, default=str)
    for f in ('eval_preds.npz', 'result.json'):
        if os.path.exists(f'{RUNS}/{run}/{f}'): shutil.copy(f'{RUNS}/{run}/{f}', f'{dst}/{f}')
    os.replace(dst, fin)


def ssl(fin, run):   # same .part -> rename scheme
    dst = fin + '.part'; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
    save_file(clean(torch.load(f'{RUNS}/{run}/encoder_final.pt', map_location='cpu', weights_only=True)), f'{dst}/encoder.safetensors')
    cfg = dict(source_run=run)
    if os.path.exists(f'{RUNS}/{run}/ckpt.pt'):
        c = torch.load(f'{RUNS}/{run}/ckpt.pt', map_location='cpu', weights_only=False)
        if 'projector' in c: save_file(clean(c['projector']), f'{dst}/projector.safetensors')
        cfg.update(config=c.get('config'), epoch=c.get('epoch'))
    json.dump(cfg, open(f'{dst}/config.json', 'w'), indent=1, default=str); os.replace(dst, fin)


if __name__ == '__main__':   # importable: n122_hf_check.py reuses RUNS / FT / SSL / PRED / clean
    OUT = sys.argv[1]
    for name, run in FT.items():
        for d, lab in (('b10', 'draw1_to_draw0'), ('b01', 'draw0_to_draw1')):
            if os.path.isdir(f'{OUT}/{name}/{lab}'): continue   # complete dirs only (renamed from .part)
            os.makedirs(f'{OUT}/{name}', exist_ok=True); ft(f'{OUT}/{name}/{lab}', f'{run}_{d}'); print('ok', name, d, flush=True)
    for name, run in SSL.items():
        if os.path.isdir(f'{OUT}/{name}'): continue
        os.makedirs(os.path.dirname(f'{OUT}/{name}'), exist_ok=True); ssl(f'{OUT}/{name}', run); print('ok', name, flush=True)
    os.makedirs(f'{OUT}/predictions', exist_ok=True); tp = f'{OUT}/predictions/all_runs_predictions_2026-12-08.tar'; n = 0
    with tarfile.open(tp + '.part', 'w') as t:
        for p in sorted(glob.glob(f'{RUNS}/**/*', recursive=True)):
            if os.path.isfile(p) and os.path.basename(p) in PRED: t.add(p, arcname=os.path.relpath(p, RUNS)); n += 1
    os.replace(tp + '.part', tp); print('ok predictions tar', n, 'files', os.path.getsize(tp), 'bytes', flush=True)
