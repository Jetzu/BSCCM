"""N115: DSU hook tests (CPU, tiny timm ConvNeXt). Run: python -m unittest tests/test_dsu.py"""
import os, sys, unittest
import torch, timm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsccm.dsu import DSUHook, attach_dsu


def net():
    torch.manual_seed(0)
    return timm.create_model('convnext_atto', pretrained=False, num_classes=0, in_chans=4)


class DSUTest(unittest.TestCase):
    def test_eval_and_p0_are_identity(self):
        m = net(); x = torch.randn(4, 4, 64, 64)
        m.eval(); ref = m(x)
        hook, hs = attach_dsu(m, 1.0, '3', 0)
        self.assertTrue(torch.equal(m(x), ref)); self.assertEqual(hook.calls, 0)   # eval mode: untouched
        for h in hs: h.remove()
        m.train(); torch.manual_seed(1); ref_t = m(x)
        hook, hs = attach_dsu(m, 0.0, '3', 0); torch.manual_seed(1)
        self.assertTrue(torch.allclose(m(x), ref_t))

    def test_train_p1_perturbs_channelwise_affine(self):
        h = DSUHook(1.0, 0); x = torch.randn(6, 8, 5, 5) * 3 + 1
        torch.manual_seed(0); y = h.perturb(x)
        self.assertEqual(y.shape, x.shape); self.assertFalse(torch.allclose(x, y))
        for b in range(6):   # each (sample, channel) map is an increasing affine map of the input map
            for c in range(8):
                a, bb = x[b, c].flatten(), y[b, c].flatten()
                r = torch.corrcoef(torch.stack([a, bb]))[0, 1]
                self.assertGreater(float(r), 0.9999)

    def test_coin_rate_and_private_stream(self):
        m = net(); m.train()
        hook, _ = attach_dsu(m, 0.5, '2,3', 7)
        torch.manual_seed(3); s0 = torch.rand(1); torch.manual_seed(3)
        for _ in range(50): torch.rand(1, generator=hook.coin)   # the coin stream is private
        self.assertEqual(float(torch.rand(1)), float(s0))
        for _ in range(200): hook(m.stages[3], None, torch.randn(4, 3, 2, 2))
        self.assertEqual(hook.calls, 200); self.assertTrue(70 < hook.applied < 130)
        self.assertEqual(hook(m.stages[3], None, torch.randn(1, 3, 2, 2)).shape[0], 1); self.assertEqual(hook.calls, 200)   # B=1 skipped

    def test_live_hooks_change_training_forward(self):   # gate XF9: hooks are registered and act through the real model
        m = net(); m.train(); x = torch.randn(4, 4, 64, 64)
        torch.manual_seed(5); ref = m(x)
        hook, hs = attach_dsu(m, 1.0, '1,3', 0); torch.manual_seed(5); out = m(x)
        self.assertEqual(hook.calls, 2); self.assertEqual(hook.applied, 2); self.assertFalse(torch.allclose(out, ref))
        for h in hs: h.remove()
        torch.manual_seed(5); self.assertTrue(torch.allclose(m(x), ref))   # removable, no residual state

    def test_perturbation_scales_with_batch_statistic_spread(self):   # gate XF9: noise is driven by the batch sd of the statistics
        h = DSUHook(1.0, 0); x = torch.randn(1, 8, 5, 5).repeat(6, 1, 1, 1)   # identical samples -> zero spread -> ~identity
        torch.manual_seed(0); self.assertTrue(torch.allclose(h.perturb(x), x, atol=1e-2))
        base = torch.randn(6, 8, 5, 5); d = []
        for k in (.1, 1., 10.):   # wider spread of per-sample channel means -> larger mean shift (same Gaussian draws)
            xs = base + k * torch.randn(6, 8, 1, 1, generator=torch.Generator().manual_seed(1))
            torch.manual_seed(0); d.append(float((h.perturb(xs) - xs).mean((2, 3)).abs().mean()))
        self.assertLess(d[0], d[1]); self.assertLess(d[1], d[2])
        z = torch.randn(6, 8, 5, 5); z = (z - z.mean((2, 3), keepdim=True)) / z.std((2, 3), keepdim=True)   # identical means (0)
        xs = z * (1 + 3 * torch.rand(6, 8, 1, 1, generator=torch.Generator().manual_seed(2)))   # per-sample stds differ, means do not
        torch.manual_seed(0); y = h.perturb(xs)
        rel = ((y.std((2, 3)) - xs.std((2, 3))).abs() / xs.std((2, 3))).mean()
        self.assertGreater(float(rel), .05)   # a mean-only implementation leaves every per-map std unchanged (gate r3 XF5 / r4 XF1)

    def test_rejects_non_convnext(self):   # gate XF7
        with self.assertRaises(ValueError): attach_dsu(timm.create_model('resnet18', pretrained=False, num_classes=0), 0.5, '1', 0)

    def test_bad_stage_and_bad_p(self):
        with self.assertRaises(ValueError): attach_dsu(net(), 0.5, '7', 0)
        with self.assertRaises(ValueError): DSUHook(1.5, 0)


if __name__ == '__main__':
    unittest.main()
