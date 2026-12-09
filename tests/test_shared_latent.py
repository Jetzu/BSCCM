"""N131: shared LF-marker latent tests (CPU). Run: python -m pytest -q tests/test_shared_latent.py"""
import ast, os, sys, unittest
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from bsccm.shared_latent import SharedHead, MarkerEncoder, MarkerDecoder, hide_mask, AE_INPUTS, SINGLES, GROUPS

NAMES = SINGLES + GROUPS + ['autofl']   # the trainer's targets_v5cx_v10 column order
TRAIN = REPO / 'scripts/train_lf.py'; SRC = TRAIN.read_text(); TREE = ast.parse(SRC)
NEW = {'shared_latent': '', 'align_w': 0.5, 'latent_dim': 32, 'g_freeze_epochs': 2, 'g_lr_mult': 0.1}


class SharedLatentTest(unittest.TestCase):
    def test_shapes(self):
        torch.manual_seed(0); h = MarkerEncoder(32, 64); g = MarkerDecoder(32, 64)
        v = torch.randn(5, 12); m = torch.rand(5, 12) > .5; v[~m] = float('nan')
        z = h(v, m); self.assertEqual(tuple(z.shape), (5, 32)); self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(tuple(g(z).shape), (5, 12))
        head = SharedHead(1024, 32, NAMES, 64); p = head(torch.randn(7, 1024))
        self.assertEqual(tuple(p.shape), (7, 13)); self.assertEqual(tuple(head.z(torch.randn(7, 1024)).shape), (7, 32))

    def test_unmeasured_values_do_not_matter(self):
        h = MarkerEncoder(8, 32); v = torch.randn(4, 12); m = torch.zeros(4, 12, dtype=torch.bool); m[:, 2] = True
        v2 = v.clone(); v2[:, 5] = 1e6; v2[:, 7] = float('nan')
        self.assertTrue(torch.equal(h(v, m), h(v2, m)))

    def test_prediction_path_uses_g(self):
        torch.manual_seed(0); head = SharedHead(16, 8, NAMES, 32); x = torch.randn(6, 16); p = head(x)
        s = head.dec.g(head.zproj(x))
        for j, n in enumerate(SINGLES): self.assertTrue(torch.allclose(p[:, NAMES.index(n)], s[:, j]))
        grp = head.dec.ro(s)
        for j, n in enumerate(GROUPS): self.assertTrue(torch.allclose(p[:, NAMES.index(n)], grp[:, j], atol=1e-6))
        self.assertTrue(torch.allclose(p[:, NAMES.index('autofl')], head.autofl(s)[:, 0], atol=1e-6))
        with torch.no_grad(): head.dec.g[-1].bias += 1.0   # changing g changes EVERY output column
        self.assertTrue(((head(x) - p).abs() > 1e-6).all(0).all())

    def test_column_permutation(self):
        names = list(reversed(NAMES)); torch.manual_seed(0); a = SharedHead(16, 8, NAMES, 32)
        b = SharedHead(16, 8, names, 32); b.load_state_dict(a.state_dict()); x = torch.randn(3, 16)
        self.assertTrue(torch.allclose(b(x), a(x).flip(1)))
        with self.assertRaises(ValueError): SharedHead(16, 8, NAMES[:-1], 32)

    def test_hide_mask(self):
        g = torch.Generator().manual_seed(0); m = torch.rand(2000, 12, generator=g) > .4; m[:5] = False; m[5:10] = False; m[5:10, 3] = True
        vis = hide_mask(m, g); self.assertFalse((vis & ~m).any())
        k = m.sum(1); hid = (m & ~vis).sum(1)
        self.assertTrue(((hid >= 1) | (k == 0)).all()); self.assertTrue((hid <= k).all())
        self.assertTrue((vis[5:10].sum(1) == 0).all())   # one measured marker -> always hidden (1..k with k = 1)
        self.assertGreater(int((vis.sum(1) > 0).sum()), 500)

    def test_defaults_leave_trainer_unchanged(self):
        # parser defaults of the new options == checkpoint-cfg defaults (old checkpoints resume) and off by default
        dflt = {}
        for n in ast.walk(TREE):
            if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'add_argument' and n.args and isinstance(n.args[0], ast.Constant):
                k = n.args[0].value.lstrip('-').replace('-', '_')
                if k in NEW: dflt[k] = next(ast.literal_eval(kw.value) for kw in n.keywords if kw.arg == 'default')
        self.assertEqual(dflt, NEW)
        nd = {}
        for n in TREE.body:
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, 'attr', '') == 'update' \
                    and getattr(n.value.func.value, 'id', '') == '_NEW_DEFAULTS':
                nd.update({kw.arg: ast.literal_eval(kw.value) for kw in n.value.keywords})
        for k, v in NEW.items(): self.assertEqual(nd.get(k), v, k)
        self.assertIn("SHARED = bool(a.shared_latent)", SRC)
        # every N131 statement in the model/optimiser/loss path is behind SHARED
        for frag in ("model['reg'] = SharedHead", "AE_H(", "requires_grad_(ep >= a.g_freeze_epochs)", "a.align_w * _al"):
            i = SRC.index(frag); blk = SRC[:i].rsplit('\nif SHARED', 1)[-1] if '\nif SHARED' in SRC[:i] else ''
            guard = SRC[:i].rfind('if SHARED') ; self.assertGreater(guard, 0, frag)
            self.assertLess(SRC[guard:i].count('\n'), 25, frag)
        self.assertIn("for key in ('shared_latent', 'align_w', 'latent_dim', 'g_freeze_epochs', 'g_lr_mult'): args.pop(key)", SRC)


if __name__ == '__main__':
    unittest.main()
