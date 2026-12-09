"""N128 stage 2: source-decomposed head (bsccm/decomp.py) and its train_lf.py options. CPU.
Run: python -m unittest tests/test_decomp.py"""
import os, sys, re, tempfile, unittest
import torch, torch.nn as nn, timm
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from bsccm.decomp import SourceDecomposed, bsccm_heads, convnext_ifc_stem, init_convnext_ifc_stem, convnext_ifc_features

SRC = open(os.path.join(ROOT, 'scripts', 'train_lf.py')).read()


def parse_head(argv):
    """Execute train_lf.py up to (not including) 'DEVICE = a.device': argument parsing + every option guard before it."""
    stop = SRC.index('\nDEVICE = a.device')
    ns = {'__file__': os.path.join(ROOT, 'scripts', 'train_lf.py'), '__name__': 'train_lf_head'}
    old = sys.argv
    try:
        sys.argv = ['train_lf.py', '--out', tempfile.mkdtemp()] + argv
        exec(compile(SRC[:stop], 'train_lf_head', 'exec'), ns)
    finally: sys.argv = old
    return ns


def randomise(dec):
    with torch.no_grad():
        for p in dec.parameters(): p.normal_(0, 1)


class DefaultsTest(unittest.TestCase):
    def test_defaults_off_and_omitted_from_cfg(self):
        ns = parse_head([])
        a = ns['a']
        self.assertEqual((a.decomp_sources, a.delta_l2, a.ext_test_donor), (0, 0.01, 'sample2'))
        self.assertFalse(ns['DECOMP']); self.assertFalse(ns['EXT'])
        # off-defaults are dropped from the resume cfg and popped from result.json args -> legacy runs unchanged
        self.assertIn('_NEW_DEFAULTS.update(decomp_sources=0, delta_l2=0.01)', SRC)
        self.assertRegex(SRC, r"if not DECOMP:.*\n\s+for key in \('decomp_sources', 'delta_l2'\): args.pop\(key\)")

    def test_refusals(self):
        for argv in (['--decomp-sources', '1'],                                         # needs --ext-ifc
                     ['--delta-l2', '0.1'],                                              # needs --decomp-sources
                     ['--decomp-sources', '1', '--ext-ifc', '/x', '--arch', 'convnext_large', '--init-ssl', '/x', '--protocol', 'b1to0',
                      '--shared-latent', '/ae.pt'],                                      # N131 combination refused
                     ['--decomp-sources', '1', '--ext-ifc', '/x', '--arch', 'convnext_large', '--init-ssl', '/x', '--protocol', 'fov'],
                     ['--ext-ifc', '/x', '--arch', 'resnet18', '--init-ssl', '/x']):  # only resnet50 / convnext_base / convnext_large stems
            with self.assertRaises(SystemExit, msg=str(argv)): parse_head(argv)

    def test_accepts_stage2_recipe(self):
        ns = parse_head(['--decomp-sources', '1', '--ext-ifc', '/x', '--arch', 'convnext_large', '--init-ssl', '/x',
                         '--protocol', 'b0to1', '--w-cls', '0', '--ext-test-donor', 'none'])
        self.assertTrue(ns['DECOMP'] and ns['EXT'])


class HeadTest(unittest.TestCase):
    G = {'bs': (3, 13), 'ifc': (2, 9)}

    def test_shapes_and_zero_init(self):
        torch.manual_seed(0); dec = SourceDecomposed(16, self.G); f = torch.randn(10, 16)
        src = torch.tensor([0, 1, 2, -1, 0, 1, 2, -1, -1, 0])
        h = dec.film(f, src, 'bs'); d = dec.delta_out(h, src, 'bs')
        self.assertEqual((h.shape, d.shape, dec.n_sources), ((10, 16), (10, 13), 5))
        self.assertEqual(dec.delta_out(f[:4], torch.tensor([0, 1, -1, 1]), 'ifc').shape, (4, 9))
        self.assertTrue(torch.equal(h, f) and float(d.abs().sum()) == 0 and float(dec.l2()) == 0)
        with self.assertRaises(ValueError): dec.film(f, torch.full((10,), 3), 'bs')   # out of range source id

    def test_unseen_is_w0_plus_group_mean_film(self):
        torch.manual_seed(1); dec = SourceDecomposed(16, self.G); randomise(dec); w0 = nn.Linear(16, 13)
        model = nn.ModuleDict({'decomp': dec, 'reg': w0, 'c3': nn.Linear(16, 3), 'c10': nn.Linear(16, 10)})
        f = torch.randn(7, 16)
        p, l3, l10, hh = bsccm_heads(model, f, None)   # evaluation call: no source ids
        gb, bb = dec.gamma[:3].mean(0), dec.beta[:3].mean(0)   # BSCCM sources only (not the IFC samples)
        self.assertTrue(torch.allclose(p, w0(f * (1 + gb) + bb), atol=1e-5))
        self.assertTrue(torch.allclose(p, bsccm_heads(model, f, torch.full((7,), -1))[0]))
        self.assertTrue(torch.equal(l3, model['c3'](f)) and torch.equal(hh, f))          # class heads see the raw feature
        hi = dec.film(f, None, 'ifc')
        self.assertTrue(torch.allclose(hi, f * (1 + dec.gamma[3:].mean(0)) + dec.beta[3:].mean(0), atol=1e-5))
        with torch.no_grad():   # unseen predictions are invariant to every delta head
            for q in dec.delta.parameters(): q.add_(torch.randn_like(q) * 10)
        self.assertTrue(torch.allclose(bsccm_heads(model, f, None)[0], p, atol=1e-5))

    def test_no_gradient_into_delta_at_inference(self):
        torch.manual_seed(2); dec = SourceDecomposed(16, self.G); randomise(dec)
        model = nn.ModuleDict({'decomp': dec, 'reg': nn.Linear(16, 13), 'c3': nn.Linear(16, 3), 'c10': nn.Linear(16, 10)})
        bsccm_heads(model, torch.randn(5, 16), None)[0].sum().backward()
        self.assertTrue(all(q.grad is None or float(q.grad.abs().sum()) == 0 for q in dec.delta.parameters()))
        self.assertGreater(float(dec.gamma.grad[:3].abs().sum()), 0); self.assertEqual(float(dec.gamma.grad[3:].abs().sum()), 0)

    def test_seen_routing_and_l2(self):
        torch.manual_seed(3); dec = SourceDecomposed(16, self.G); randomise(dec); f = torch.randn(6, 16)
        src = torch.tensor([0, 1, 0, 1, -1, 1])
        h = dec.film(f, src, 'ifc'); d = dec.delta_out(h, src, 'ifc')
        for i, s in enumerate(src.tolist()):
            if s < 0: self.assertEqual(float(d[i].abs().sum()), 0); continue
            self.assertTrue(torch.allclose(h[i], f[i] * (1 + dec.gamma[3 + s]) + dec.beta[3 + s], atol=1e-5))
            self.assertTrue(torch.allclose(d[i], dec.delta['ifc'][s](h[i]), atol=1e-5))
        ref = sum(float(q.square().sum()) for q in dec.delta.parameters())
        self.assertAlmostEqual(float(dec.l2()), ref, places=2)


class ConvNeXtStemTest(unittest.TestCase):
    def test_ifc_stem_init_and_features(self):
        torch.manual_seed(0); net = timm.create_model('convnext_atto', pretrained=False, num_classes=0, in_chans=48)
        stem = convnext_ifc_stem(net); init_convnext_ifc_stem(stem, net, [0])
        self.assertEqual(stem.weight.shape, (net.stem[0].out_channels, 3, 4, 4))
        for c in range(3): self.assertTrue(torch.equal(stem.weight[:, c], net.stem[0].weight[:, 0]))
        self.assertTrue(torch.equal(stem.bias, net.stem[0].bias))
        x = torch.randn(2, 3, 128, 128); h = convnext_ifc_features(net, stem, x)
        self.assertEqual(h.shape, (2, net.num_features))
        # same trunk as the BSCCM path: an IFC image placed in the BF data channel (other inputs 0) gives the same feature when the
        # IFC channels are identical, up to the 3x filter sum (stem is not rescaled, as N081)
        xb = torch.zeros(2, 48, 128, 128); xb[:, 0] = 3 * x[:, 0]
        xi = x[:, :1].expand(-1, 3, -1, -1)
        self.assertTrue(torch.allclose(convnext_ifc_features(net, stem, xi), net(xb), atol=1e-4))


if __name__ == '__main__': unittest.main()
