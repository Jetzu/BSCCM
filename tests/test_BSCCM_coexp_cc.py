"""Origin: cc (Claude Code, 2026-12-09) - N132 tests.
Purpose: Unit tests for bsccm/coexp.py (CleanetData, CleanetSet, load_coexp_prior, coexp_loss)
and N132 CLI option guards in scripts/train_lf.py.
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch

from bsccm.coexp import CLEANET_MARKERS, CleanetData, CleanetSet, load_coexp_prior, coexp_loss

NAMES_13 = [
    'single:CD45', 'single:CD123', 'single:CD19', 'single:CD56',
    'single:CD14', 'single:CD16', 'single:HLA-DR', 'single:CD3',
    'grp:CD45', 'grp:CD16', 'grp:CD3/CD19/CD56', 'grp:CD123/HLA-DR/CD14', 'autofl',
]


def _make_prior(tmp_path):
    spec = {
        'models': {
            'single:HLA-DR': {
                'features': ['single:CD19', 'single:CD3', 'single:CD56', 'single:CD45', 'single:CD14', 'single:CD123'],
                'beta': [0.6, -0.3, -0.2, 0.1, 0.05, 0.1],
            },
            'single:CD19': {
                'features': ['single:CD3', 'single:CD56', 'single:CD45', 'single:CD14', 'single:CD123'],
                'beta': [-0.4, -0.3, 0.1, 0.1, 0.2],
            },
        }
    }
    p = tmp_path / 'prior.json'
    p.write_text(json.dumps(spec))
    return load_coexp_prior(str(p), NAMES_13, torch.device('cpu'))


def test_coexp_loss_gradients_and_invariance(tmp_path):
    prior = _make_prior(tmp_path)
    torch.manual_seed(0)
    B = 96
    p = torch.randn(B, 13, requires_grad=True)
    # Force first 64 cells to be predicted lymphocytes (grp:CD3/CD19/CD56 highest), last 32 granulocytes
    with torch.no_grad():
        p[:64, NAMES_13.index('grp:CD3/CD19/CD56')] = 3.0
        p[:64, NAMES_13.index('grp:CD16')] = -1.0
        p[:64, NAMES_13.index('single:CD14')] = -1.0
        p[64:, NAMES_13.index('grp:CD16')] = 3.0
        p[64:, NAMES_13.index('grp:CD3/CD19/CD56')] = -1.0
    y = torch.randn(B, 13)
    m = torch.zeros(B, 13, dtype=torch.bool)
    # Mark first 20 cells as measured on HLA-DR (should get ZERO grad on HLA-DR) and cells 20..40 measured on CD19
    j_hla = NAMES_13.index('single:HLA-DR')
    j_cd19 = NAMES_13.index('single:CD19')
    j_cd3 = NAMES_13.index('single:CD3')
    m[:20, j_hla] = True
    m[20:40, j_cd19] = True

    loss, k = coexp_loss(p, y, m, prior, min_n=16)
    assert k == 2
    assert torch.isfinite(loss)
    loss.backward()
    g = p.grad
    # Non-lymphocytes must have strictly zero gradient
    assert (g[64:] == 0).all()
    # Predictor-only columns (e.g. CD3) must have strictly zero gradient (detached conditioning)
    assert (g[:, j_cd3] == 0).all()
    # Measured HLA-DR cells must have strictly zero gradient on HLA-DR; unmeasured lymph HLA-DR cells have nonzero grad
    assert (g[:20, j_hla] == 0).all()
    assert g[20:64, j_hla].abs().sum() > 0
    # Measured CD19 cells must have strictly zero gradient on CD19; unmeasured lymph CD19 cells have nonzero grad
    assert (g[20:40, j_cd19] == 0).all()
    assert g[:20, j_cd19].abs().sum() > 0

    # Scale/offset invariance of loss value on target columns (affine applied consistently to target prediction + its label)
    p2 = p.detach().clone()
    y2 = y.clone()
    p2[:, j_hla] = p2[:, j_hla] * 2.5 - 1.3
    p2[:, j_cd19] = p2[:, j_cd19] * 0.7 + 0.9
    y2[:, j_cd19] = y2[:, j_cd19] * 0.7 + 0.9
    loss2, k2 = coexp_loss(p2, y2, m, prior, min_n=16)
    assert k2 == 2
    assert abs(float(loss.detach()) - float(loss2)) < 1e-4

    # Real measured CD19 label on cells 20..40 actually affects the HLA-DR target
    y_flip = y.clone()
    y_flip[20:40, j_cd19] = -y_flip[20:40, j_cd19] * 5.0
    loss3, _ = coexp_loss(p.detach(), y_flip, m, prior, min_n=16)
    assert abs(float(loss) - float(loss3)) > 1e-3


def test_cleanet_pack_loader(tmp_path):
    N = 20
    lf = np.zeros((N, 3, 128, 128), dtype=np.float16)
    np.save(tmp_path / 'lf.npy', lf)
    Y = np.random.default_rng(0).standard_normal((N, len(CLEANET_MARKERS))).astype(np.float32)
    sample = np.array(['HD PBMC'] * 10 + ['HD BM 1'] * 6 + ['AML BM 1'] * 4)
    np.savez(tmp_path / 'labels.npz', Y=Y, mask=np.ones_like(Y, dtype=bool),
             names=np.array(CLEANET_MARKERS), sample=sample, chan_scale=np.array([0.1, 0.5, 0.5], dtype=np.float32))
    cd = CleanetData(str(tmp_path), 'HD PBMC,HD BM 1')
    assert len(cd.tr) == 16
    assert cd.train_donors == ['HD BM 1', 'HD PBMC']
    ds = CleanetSet(cd)
    x, y, m, g = ds[0]
    assert x.shape == (3, 128, 128) and y.shape == (7,) and m.shape == (7,)
    with pytest.raises(ValueError):
        CleanetData(str(tmp_path), 'NONEXISTENT')


def test_cli_guards(tmp_path):
    # --ext-cleanet refuses --shared-latent / --decomp-sources / resnet50
    cmd = [sys.executable, '-I', 'scripts/train_lf.py', '--out', str(tmp_path / 'o'),
           '--protocol', 'b1to0', '--arch', 'resnet50', '--ext-cleanet', str(tmp_path), '--init-ssl', 'x']
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and '--ext-cleanet requires' in r.stderr
