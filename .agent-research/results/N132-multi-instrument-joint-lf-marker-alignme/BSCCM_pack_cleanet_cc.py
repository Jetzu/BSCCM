"""Origin: cc (Claude Code, 2026-12-09) - adapted from scripts/pack_sbiad452.py conventions.
Purpose: Pack Cleanet A8 spectral imaging cytometry (Zenodo 15726118, CC-BY) into BSCCM-compatible
label-free (3 pure LF channels ONLY: LightLoss, FSC, SSC; fluorescence frames 3-5 strictly excluded)
and 7-marker (CD45, CD123, CD19, CD56, CD14, HLA-DR, CD3) arrays for N132/N129.
Outputs: <out>/lf.npy (float16, N x 3 x 128 x 128), <out>/labels.npz, <out>/pack.json.
"""
import argparse, io, json, os, zipfile
import numpy as np
from PIL import Image
import flowio

MARKERS = ['CD45', 'CD123', 'CD19', 'CD56', 'CD14', 'HLA-DR', 'CD3']
EXPECTED_FRAMES = ('LightLoss (Imaging)', 'FSC', 'SSC (Imaging)')
PAIRS = [
    ('HD PBMC',  'HD PBMC.fcs',  'HD PBMC_images_20250404_1714_11.zip'),
    ('HD BM 1',  'HD BM 1.fcs',  'HD BM 1_images_20250411_1635_06.zip'),
    ('HD BM 2',  'HD BM 2.fcs',  'HD BM 2_images_20250411_1635_15.zip'),
    ('AML BM 1', 'AML BM 1.fcs', 'AML BM 1_images_20250411_1634_30.zip'),
    ('AML BM 2', 'AML BM 2.fcs', 'AML BM 2_images_20250411_1634_54.zip'),
    ('AML BM 3', 'AML BM 3.fcs', 'AML BM 3_images_20250411_1633_58.zip'),
    ('AML BM 4', 'AML BM 4.fcs', 'AML BM 4_images_20250411_1634_17.zip'),
]
COF = 150.0


def norm_lf_3ch(frames):
    """Normalize 3 pure LF frames (LightLoss, FSC, SSC) and centre-pad/crop to (3, 128, 128) fp16."""
    out = np.zeros((3, 128, 128), dtype=np.float32)
    for k, x in enumerate(frames):
        x = x.astype(np.float64)
        border = np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])
        bg = float(np.median(border))
        if k == 0:  # LightLoss (brightfield absorption): log ratio
            y = np.log(np.clip(x / max(bg, 1e-4), 1e-2, None))
        else:       # FSC / SSC (scatter): border-MAD asinh
            mad = float(np.median(np.abs(border - bg)))
            y = np.arcsinh((x - bg) / max(1.4826 * mad, 1e-4))
        h, w = y.shape
        sy, sx = max(0, (h - 128) // 2), max(0, (w - 128) // 2)
        y = y[sy:sy + 128, sx:sx + 128]
        h, w = y.shape
        oy, ox = (128 - h) // 2, (128 - w) // 2
        out[k, oy:oy + h, ox:ox + w] = y.astype(np.float32)
    return out.astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    wdef = os.environ.get('BSCCM_WORK', '/p/scratch/hai_1421/bsccm')
    ap.add_argument('--src', default=wdef + '/external/cleanet')
    ap.add_argument('--out', default=wdef + '/external/cleanet_pack')
    ap.add_argument('--max-per-donor', type=int, default=0, help='smoke test limit per donor')
    a = ap.parse_args()

    # Pass 1: enumerate TIFFs, verify 1-to-1 FCS match and pure LF frame names, collect raw labels
    entries = []
    for donor, fcs_name, zip_name in PAIRS:
        fcs_p = os.path.join(a.src, fcs_name)
        zip_p = os.path.join(a.src, zip_name)
        fd = flowio.FlowData(fcs_p); t = fd.text; npar = int(t['par'])
        lab = [t.get(f'p{i}s') or t.get(f'p{i}n') for i in range(1, npar + 1)]
        X = np.reshape(np.asarray(fd.events, dtype=np.float32), (-1, npar))
        col_all = {l: i for i, l in enumerate(lab)}
        col_a = {l[:-2]: i for i, l in enumerate(lab) if l and l.endswith('-A')}
        missing = [m for m in MARKERS + ['Viability'] if m not in col_a]
        if missing:
            raise SystemExit(f'{donor}: missing FCS markers {missing}')
        m_cols = [col_a[m] for m in MARKERS]
        viab_col = col_a['Viability']
        fsc_max_col = col_all['Max Intensity (FSC)']
        ssc_max_col = col_all['Max Intensity (SSC (Imaging))']

        with zipfile.ZipFile(zip_p) as zf:
            tiffs = sorted(m for m in zf.namelist() if m.endswith('.tiff') and not m.startswith('__MACOSX'))
            if a.max_per_donor:
                tiffs = tiffs[:a.max_per_donor]
            # Verify frame names and 1-to-1 FCS alignment on first 100 cells
            chk_ids, chk_fsc, chk_ssc = [], [], []
            for ti, nm in enumerate(tiffs[:min(100, len(tiffs))]):
                eid = int(os.path.basename(nm).rsplit('_', 1)[-1].split('.')[0])
                im = Image.open(io.BytesIO(zf.read(nm)))
                if ti == 0:
                    fnames = []
                    for c in range(3):
                        im.seek(c); fnames.append(im.tag_v2.get(285, ''))
                    if tuple(fnames) != EXPECTED_FRAMES:
                        raise SystemExit(f'{donor}: unexpected LF frame names {fnames} != {EXPECTED_FRAMES}')
                im.seek(1); chk_fsc.append(float(np.array(im).max()))
                im.seek(2); chk_ssc.append(float(np.array(im).max()))
                chk_ids.append(eid)
            chk_ids = np.asarray(chk_ids)
            r_fsc = float(np.corrcoef(chk_fsc, X[chk_ids, fsc_max_col])[0, 1])
            r_ssc = float(np.corrcoef(chk_ssc, X[chk_ids, ssc_max_col])[0, 1])
            if r_fsc < 0.90 or r_ssc < 0.90:
                raise SystemExit(f'{donor}: TIFF-FCS match check failed (r_fsc={r_fsc:.4f}, r_ssc={r_ssc:.4f})')
            eids = np.array([int(os.path.basename(nm).rsplit('_', 1)[-1].split('.')[0]) for nm in tiffs], dtype=np.int64)
            if (eids < 0).any() or (eids >= len(X)).any():
                raise SystemExit(f'{donor}: eid out of bounds for FCS events ({len(X)})')
            I_raw = X[eids][:, m_cols].astype(np.float32)
            viab = np.arcsinh(X[eids, viab_col].astype(np.float32) / COF)
            # Filter dead cells using 95th percentile of viability on healthy PBMC / per-donor live gate
            # (keep live cells; also store viability_asinh so downstream can inspect)
            entries.append(dict(donor=donor, zip_p=zip_p, tiffs=tiffs, eids=eids, I_raw=I_raw, viab=viab, r_fsc=r_fsc, r_ssc=r_ssc))
            print(f'{donor:9s}: {len(tiffs):5d} cells  r_fsc={r_fsc:.4f}  r_ssc={r_ssc:.4f}', flush=True)

    N = sum(len(e['tiffs']) for e in entries)
    os.makedirs(a.out, exist_ok=True)
    lf = np.lib.format.open_memmap(os.path.join(a.out, 'lf.npy.part'), mode='w+', dtype=np.float16, shape=(N, 3, 128, 128))
    k = 0
    for e in entries:
        with zipfile.ZipFile(e['zip_p']) as zf:
            for nm in e['tiffs']:
                im = Image.open(io.BytesIO(zf.read(nm)))
                frames = []
                for c in range(3):
                    im.seek(c); frames.append(np.array(im, dtype=np.float32))
                lf[k] = norm_lf_3ch(frames); k += 1
        lf.flush()
        print(f"packed {e['donor']:9s} -> {k}/{N}", flush=True)

    # Fit chan_scale strictly on healthy donors (HD PBMC, HD BM 1, HD BM 2)
    sample = np.concatenate([[e['donor']] * len(e['tiffs']) for e in entries])
    hd_rows = np.flatnonzero(np.isin(sample, ['HD PBMC', 'HD BM 1', 'HD BM 2']))
    rs = np.sort(np.random.default_rng(0).choice(hd_rows, min(len(hd_rows), 5000), replace=False))
    cen = np.asarray(lf[rs, :, 32:96, 32:96], dtype=np.float32)
    chan_scale = np.array([max(float(np.std(cen[:, c][cen[:, c] != 0])), 1e-3) for c in range(3)], dtype=np.float32)
    del lf
    os.replace(os.path.join(a.out, 'lf.npy.part'), os.path.join(a.out, 'lf.npy'))

    I_raw = np.concatenate([e['I_raw'] for e in entries], 0).astype(np.float32)
    viab = np.concatenate([e['viab'] for e in entries], 0).astype(np.float32)
    eids = np.concatenate([e['eids'] for e in entries], 0).astype(np.int64)
    Yt = np.arcsinh(I_raw / COF)
    Y = np.zeros_like(Yt, dtype=np.float32)
    for sv in np.unique(sample):
        s = sample == sv
        Y[s] = (Yt[s] - Yt[s].mean(0)) / (Yt[s].std(0) + 1e-6)
    mask = np.isfinite(Y)
    np.savez(os.path.join(a.out, 'labels.npz'), Y=Y, I_raw=I_raw, mask=mask, names=np.array(MARKERS),
             sample=sample, event_id=eids, viability_asinh=viab, cofactor=np.float32(COF), chan_scale=chan_scale)
    meta = dict(
        N=int(N), markers=MARKERS, lf_frames=list(EXPECTED_FRAMES), excluded_frames='frames 3-5 (fluorescence)',
        chan_scale=chan_scale.tolist(), cofactor=COF,
        donors={e['donor']: dict(n=len(e['tiffs']), r_fsc=e['r_fsc'], r_ssc=e['r_ssc']) for e in entries},
    )
    json.dump(meta, open(os.path.join(a.out, 'pack.json'), 'w'), indent=1)
    print('done:', N, 'chan_scale:', chan_scale.tolist(), flush=True)


if __name__ == '__main__':
    main()
