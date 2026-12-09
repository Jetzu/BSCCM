# Origin: cc (Claude Code, 2026-12-09) - no upstream.
# Purpose: N128 unit tests of the decomposed head in BSCCM_train_ifc_decomp_cc.py (shapes; unseen-source inference = w0 + mean FiLM
#   only, independent of every delta head; seen-source routing; zero init; L2 term) + a CPU CLI smoke (pooled and decomposed) on a
#   synthetic 5-sample pack. Run: python3 -I BSCCM_test_decomp_head_cc.py <scratch dir>
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('n128', HERE / 'BSCCM_train_ifc_decomp_cc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def test_shapes_and_zero_init():
    torch.manual_seed(0)
    h = T.DecomposedHead(16, 3)
    f = torch.randn(10, 16)
    src = torch.tensor([0, 1, 2, -1, 0, 1, 2, -1, -1, 0])
    out = h(f, src)
    assert out.shape == (10, 9)
    assert float(h.delta_l2()) == 0.0
    # zero-initialised deltas and FiLM -> every source equals the shared head on the raw feature
    assert torch.allclose(out, h.w0(f), atol=1e-6)


def test_unseen_uses_w0_and_mean_film_only():
    torch.manual_seed(1)
    h = T.DecomposedHead(16, 2)
    with torch.no_grad():
        for p in list(h.delta.parameters()) + [h.gamma, h.beta]:
            p.normal_(0, 1)
    f = torch.randn(7, 16)
    unseen = torch.full((7,), -1)
    out = h(f, unseen)
    expect = h.w0(f * (1 + h.gamma.mean(0)) + h.beta.mean(0))
    assert torch.allclose(out, expect, atol=1e-5)
    with torch.no_grad():   # changing every delta head must not move unseen predictions
        for p in h.delta.parameters():
            p.add_(torch.randn_like(p) * 10)
    assert torch.allclose(h(f, unseen), out, atol=1e-5)
    # the delta heads receive no gradient from unseen cells
    h.zero_grad()
    h(f, unseen).sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in h.delta.parameters())


def test_seen_routing_and_l2():
    torch.manual_seed(2)
    h = T.DecomposedHead(16, 2)
    with torch.no_grad():
        for p in list(h.delta.parameters()) + [h.gamma, h.beta]:
            p.normal_(0, 1)
    f = torch.randn(6, 16)
    src = torch.tensor([0, 1, 0, 1, -1, 1])
    out = h(f, src)
    for i, s in enumerate(src.tolist()):
        if s < 0:
            hh = f[i] * (1 + h.gamma.mean(0)) + h.beta.mean(0)
            e = h.w0(hh)
        else:
            hh = f[i] * (1 + h.gamma[s]) + h.beta[s]
            e = h.w0(hh) + h.delta[s](hh)
        assert torch.allclose(out[i], e, atol=1e-5)
    l2 = sum(float(p.square().sum()) for p in h.delta.parameters())
    assert abs(float(h.delta_l2()) - l2) < 1e-3


def test_sandbox_model_tiny():
    m = T.SandboxModel(tiny=True, n_sources=2)
    x = torch.randn(4, 3, 128, 128)
    mu, _, _, f = m(x, torch.tensor([0, 1, -1, -1]))
    assert mu.shape == (4, 9) and f.shape == (4, 8)
    assert m.mean is None
    try:
        m(x)
        raise AssertionError('missing src must raise')
    except ValueError:
        pass
    p = T.SandboxModel(tiny=True)
    assert p.decomp is None and p(x)[0].shape == (4, 9)


def make_pack(path):
    rng = np.random.default_rng(13)
    samples = np.array(['sample0'] * 60 + ['sample1_early'] * 60 + ['sample1_late'] * 40 + ['sample2_early'] * 40 + ['sample2_late'] * 40)
    y = rng.normal(size=(len(samples), 9)).astype(np.float32)
    raw = (50 * np.sinh(.5 * y + 1)).astype(np.float32)
    images = np.lib.format.open_memmap(path / 'lf.npy', mode='w+', dtype=np.float16, shape=(len(y), 3, 128, 128))
    for i in range(len(y)):
        images[i] = rng.normal(0, .1, (3, 128, 128)) + y[i, :3, None, None] * .1
    images.flush()
    np.savez(path / 'labels.npz', Y=y, I_raw=raw, names=T.MARKERS, sample=samples, chan_scale=np.array([.2, .3, .4]),
             part=np.repeat('part0', len(y)), object_number=np.arange(len(y)))


def test_cli_smoke(tmp):
    pack = tmp / 'pack'
    pack.mkdir()
    make_pack(pack)
    for arm, extra in (('pooled', []), ('decomposed', ['--decomp'])):
        out = tmp / arm
        rc = T.main(['--pack', str(pack), '--out', str(out), '--regime', 'full', '--train-samples', 'sample0,sample1_early',
                     '--test-samples', 'sample2_early,sample2_late', '--epochs', '2', '--bs', '16', '--device', 'cpu',
                     '--workers', '0', '--threads', '1', '--smoke-tiny-model', '--knn-impute', '0', '--seed', '0'] + extra)
        assert rc == 0
        lines = (out / 'r_per_marker.csv').read_text().strip().split('\n')
        sets = {l.split(',')[3] for l in lines[1:]}
        assert sets == {'heldout:sample0', 'heldout:sample1_early', 'heldout:all', 'test:sample2_early', 'test:sample2_late', 'test:all'}, sets
        d = np.load(out / 'eval_preds.npz')
        assert d['heldout'].sum() == 24 and (~d['heldout']).sum() == 80   # 20 % of 60 + 60; all 80 test cells
        if arm == 'decomposed':
            assert set(d['src'][~d['heldout']].tolist()) == {-1} and set(d['src'][d['heldout']].tolist()) == {0, 1}
    # the in-session split is name-keyed: identical held-out rows when sample1_early trains alone
    out = tmp / 'single'
    T.main(['--pack', str(pack), '--out', str(out), '--regime', 'full', '--train-samples', 'sample1_early', '--test-samples',
            'sample0,sample1_late', '--epochs', '1', '--bs', '16', '--device', 'cpu', '--workers', '0', '--threads', '1',
            '--smoke-tiny-model', '--knn-impute', '0'])
    a, b = np.load(out / 'eval_preds.npz'), np.load(tmp / 'pooled' / 'eval_preds.npz')
    ra = a['rows'][a['heldout']]
    rb = b['rows'][b['heldout'] & (b['sample'] == 'sample1_early')]
    assert np.array_equal(np.sort(ra), np.sort(rb))


if __name__ == '__main__':
    tmp = Path(tempfile.mkdtemp(dir=sys.argv[1] if len(sys.argv) > 1 else None))
    tests = [test_shapes_and_zero_init, test_unseen_uses_w0_and_mean_film_only, test_seen_routing_and_l2, test_sandbox_model_tiny]
    for t in tests:
        t()
        print('PASS', t.__name__, flush=True)
    test_cli_smoke(tmp)
    print('PASS test_cli_smoke', flush=True)
    print(f'ALL {len(tests) + 1} PASS')
