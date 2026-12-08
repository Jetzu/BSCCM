"""N119: Rank-N-Contrast loss tests (CPU). Run: python -m unittest tests/test_rnc.py"""
import os, sys, unittest, math
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsccm.rnc import rnc_loss, RNCHeads


def ref_loss(z, y, tau):   # literal double loop over the paper's definition
    n = len(y); s = -torch.cdist(z, z) / tau; tot = 0.
    for i in range(n):
        for j in range(n):
            if i == j: continue
            den = [s[i, k] for k in range(n) if k != i and abs(y[i] - y[k]) >= abs(y[i] - y[j])]
            tot += -(s[i, j] - torch.logsumexp(torch.stack(den), 0))
    return tot / (n * (n - 1))


class RNCTest(unittest.TestCase):
    def test_matches_reference_incl_ties_and_chunks(self):
        g = torch.Generator().manual_seed(0); z = torch.randn(13, 5, generator=g); y = torch.randn(13, generator=g)
        y[:4] = 0.   # ties (clip floor)
        r = ref_loss(z, y, 2.)
        for c in (1, 4, 64): self.assertAlmostEqual(float(rnc_loss(z, y, 2., chunk=c)), float(r), places=5)

    def test_ordered_embedding_has_lower_loss(self):
        y = torch.linspace(0, 1, 20); good = torch.stack([y * 10, torch.zeros(20)], 1)
        bad = good[torch.randperm(20, generator=torch.Generator().manual_seed(1))]
        self.assertLess(float(rnc_loss(good, y)), float(rnc_loss(bad, y)))

    def test_gradient_orders_features(self):   # optimising z alone recovers the label order
        torch.manual_seed(0); y = torch.rand(24); z = torch.randn(24, 2, requires_grad=True); opt = torch.optim.Adam([z], 0.05)
        for _ in range(400): opt.zero_grad(); l = rnc_loss(z, y); l.backward(); opt.step()
        # first principal direction of z is (rank-)monotone in y
        zc = z.detach() - z.detach().mean(0); u = torch.linalg.svd(zc, full_matrices=False).Vh[0]; p = zc @ u
        rk = lambda v: v.argsort().argsort().float()
        self.assertGreater(abs(float(torch.corrcoef(torch.stack([rk(p), rk(y)]))[0, 1])), .9)

    def test_heads_mask_min_n_and_empty(self):
        torch.manual_seed(0); h = RNCHeads(8, 3, dim=4, min_n=5); f = torch.randn(10, 8, requires_grad=True)
        Y = torch.randn(10, 3); M = torch.zeros(10, 3, dtype=torch.bool); M[:6, 0] = True; M[:3, 1] = True
        l, k = h(f, Y, M); self.assertEqual(k, 1); l.backward(); self.assertTrue(f.grad[6:].abs().sum() == 0)   # only labelled cells get grad
        self.assertTrue(float(f.grad[:6].abs().sum()) > 0)
        l0, k0 = h(f, Y, torch.zeros_like(M)); self.assertEqual(k0, 0); self.assertEqual(float(l0), 0.)

    def test_single_and_pair(self):
        self.assertEqual(float(rnc_loss(torch.randn(1, 3), torch.randn(1))), 0.)
        self.assertAlmostEqual(float(rnc_loss(torch.randn(2, 3), torch.randn(2))), 0., places=6)   # one candidate in each denominator


if __name__ == '__main__':
    unittest.main()
