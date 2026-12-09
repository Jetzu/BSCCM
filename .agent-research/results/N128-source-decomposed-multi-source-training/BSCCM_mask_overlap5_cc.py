# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N128 stage 2 pre-registration "Overlap markers supervised from S-BIAD452: CD14, CD19, CD3, CD45, CD56 (others masked)":
#   derived pack = the stage-1 pack with labels.npz + mask (finite AND overlap marker); lf.npy is a symlink (train_lf resolves realpath,
#   so the input identity is the stage-1 file). Labels Y are byte-identical; only the 'mask' key is added.
# usage: python3 -I BSCCM_mask_overlap5_cc.py SRC_PACK DST_PACK
import os, sys, json, hashlib, numpy as np
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
OVERLAP = ['CD14', 'CD19', 'CD3', 'CD45', 'CD56']
with np.load(os.path.join(src, 'labels.npz'), allow_pickle=False) as z: d = {k: z[k] for k in z.files}
assert 'mask' not in d
names = [str(n) for n in d['names']]; keep = np.array([n in OVERLAP for n in names])
d['mask'] = np.isfinite(d['Y']) & keep[None, :]
np.savez(os.path.join(dst, 'labels.npz'), **d)
lf = os.path.join(dst, 'lf.npy')
if not os.path.lexists(lf): os.symlink(os.path.realpath(os.path.join(src, 'lf.npy')), lf)
info = dict(source_pack=os.path.realpath(src), overlap=OVERLAP, supervised_entries_per_marker={n: int(d['mask'][:, j].sum()) for j, n in enumerate(names)},
            labels_sha256_src=hashlib.sha256(open(os.path.join(src, 'labels.npz'), 'rb').read()).hexdigest())
json.dump(info, open(os.path.join(dst, 'mask_overlap5.json'), 'w'), indent=1); print(json.dumps(info))
