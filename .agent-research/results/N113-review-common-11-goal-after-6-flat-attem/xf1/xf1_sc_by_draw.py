"""Gate XF1 sizing (CPU): s_c (led_norm_stats.py: median per-channel std of log(flat-fielded ratio / slide scale) over 2,000 random cells of
BOTH draws) vs the same statistic from 2,000 cells of draw 0 only / draw 1 only. Ratio ~1 -> the shared input scale carries ~no draw info."""
import numpy as np, pandas as pd
W = '/hnvme/workspace/v181bb10-bsccm'
idx = pd.read_parquet(W + '/bsccm_index.parquet', columns=['batch', 'position_in_fov_y_pix', 'position_in_fov_x_pix'])
led = np.load(W + '/pack/led_array.npy', mmap_mode='r'); bg = np.load(W + '/backgrounds_p50.npy', mmap_mode='r'); n = np.load(W + '/led_norm.npz')
meta = np.load(W + '/cellmeta.npz'); slide = meta['slide']; py, px = meta['pos_y'], meta['pos_x']; H = bg.shape[1]
def feat(g):
    ys = np.clip(np.arange(py[g] - 64, py[g] + 64), 0, H - 1); xs = np.clip(np.arange(px[g] - 64, px[g] + 64), 0, H - 1)
    b = np.asarray(bg[:, ys][:, :, xs]); x = led[g].astype(np.float32)
    return np.log(np.clip((x - 30) / (b - 30) / n['slide_scale'][slide[g]][:, None, None], 1e-3, None)).std(axis=(1, 2))
rng = np.random.default_rng(1); b = idx.batch.to_numpy(); out = {'stored_s_c': n['s_c']}
for d in (0, 1): out[f'draw{d}'] = np.median(np.stack([feat(g) for g in rng.choice(np.where(b == d)[0], 2000, replace=False)]), 0)
df = pd.DataFrame(out); df['ratio_d0'] = df.draw0 / df.stored_s_c; df['ratio_d1'] = df.draw1 / df.stored_s_c
df.to_csv('xf1_sc_by_draw.csv', index=False); print(df.round(4).to_string()); print('max |ratio-1|: d0 %.4f d1 %.4f' % ((df.ratio_d0 - 1).abs().max(), (df.ratio_d1 - 1).abs().max()))
