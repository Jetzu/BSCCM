"""N107: strictly source-only LED normalisation. For a direction with test draw t: test-draw slides get the MEAN slide_scale of the
source-draw slides (no per-slide calibration from test pixels); s_c is recomputed on 2000 random SOURCE-draw cells with the N005 code
path (scripts/led_norm_stats.py). Writes led_norm_src<s>.npz (s = source draw) next to this file."""
import numpy as np, pandas as pd, os
W = '/hnvme/workspace/v181bb10-bsccm'; HERE = os.path.dirname(os.path.abspath(__file__))
orig = np.load(W + '/led_norm.npz', allow_pickle=True); meta = np.load(W + '/cellmeta.npz', allow_pickle=True)
idx = pd.read_parquet(W + '/bsccm_index.parquet'); led = np.load(W + '/pack/led_array.npy', mmap_mode='r'); bg = np.load(W + '/backgrounds_p50.npy', mmap_mode='r')
py, px, slide = meta['pos_y'].astype(int), meta['pos_x'].astype(int), meta['slide'].astype(int)
T = np.load(W + '/targets_v5cx_v10.npz', allow_pickle=True); batch = T['batch']
snames = [str(s) for s in orig['slide_names']]; sbatch = np.array([0 if 'batch_0' in s else 1 for s in snames])
assert all(np.unique(batch[slide == k]).tolist() == [sbatch[k]] for k in range(len(snames)) if (slide == k).any())
def bgcrop(g):
    y0, x0 = py[g] - 64, px[g] - 64; H = bg.shape[1]
    ys = np.clip(np.arange(y0, y0 + 128), 0, H - 1); xs = np.clip(np.arange(x0, x0 + 128), 0, H - 1)
    return np.asarray(bg[:, ys][:, :, xs])
for src in (0, 1):
    scale = orig['slide_scale'].copy(); test = sbatch != src
    scale[test] = orig['slide_scale'][~test].mean(0)
    rng = np.random.default_rng(0); feats = []
    for g in rng.choice(np.where(batch == src)[0], 2000, replace=False):
        x = led[g].astype(np.float32); b = bgcrop(g)
        feats.append(np.log(np.clip((x - 30) / (b - 30) / scale[slide[g]][:, None, None], 1e-3, None)).std(axis=(1, 2)))
    s_c = np.median(np.stack(feats), 0).astype(orig['s_c'].dtype)
    np.savez(f'{HERE}/led_norm_src{src}.npz', slide_scale=scale.astype(orig['slide_scale'].dtype), s_c=s_c, slide_names=orig['slide_names'])
    print('src', src, 'test slides replaced', int(test.sum()), 'max |s_c - orig|/orig', float(np.max(np.abs(s_c - orig['s_c']) / orig['s_c'])),
          'max |scale ratio - 1| on test slides', float(np.max(np.abs(scale[test] / orig['slide_scale'][test] - 1))))
