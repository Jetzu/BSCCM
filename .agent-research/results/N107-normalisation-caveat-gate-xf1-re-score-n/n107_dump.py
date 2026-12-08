"""Run train_lf.py --dump-features on a COPY of a finished run with GPUNorm's slide_scale/s_c replaced by an alternative file.
usage: n107_dump.py ALT_NPZ -- <train_lf.py args incl. --out COPY_DIR --dump-features 1>"""
import sys, runpy, numpy as np, torch
alt = sys.argv[1]; args = sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, '/home/hpc/v181bb/v181bb10/BSCCM'); import bsccm.gpu_norm as gn
_init = gn.GPUNorm.__init__
def patched(s, device='cuda'):
    _init(s, device); z = np.load(alt)
    s.scale = torch.tensor(z['slide_scale'], device=device); s.s_c = torch.tensor(z['s_c'], device=device); print('N107 alt norm', alt, flush=True)
gn.GPUNorm.__init__ = patched
sys.argv = args; runpy.run_path(args[0], run_name='__main__')
