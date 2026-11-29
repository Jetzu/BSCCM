"""No-training unit checks for the N101 builder and the two trainer helpers."""
import ast
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from n101_make_aux import DESCRIPTORS, build_aux
from n101_common import REPO
sys.path.insert(0, str(REPO))
from bsccm.heads import masked_mean


# The trainer parses CLI arguments and starts training at import time. Load only
# its pure helper definitions to exercise the shipped code without images or a job.
def trainer_helpers():
    path = HERE / 'train_lf.py'
    module = ast.parse(path.read_text())
    module.body = [f for f in module.body if isinstance(f, ast.FunctionDef)
                   and f.name in ('load_morph_aux', 'morph_mse')]
    scope = dict(np=np, torch=torch, masked_mean=masked_mean)
    exec(compile(module, str(path), 'exec'), scope)
    return scope['load_morph_aux'], scope['morph_mse']


load_morph_aux, morph_mse = trainer_helpers()


class TestMorphology(unittest.TestCase):
    def test_draw_and_scaling(self):
        # Each draw has three paired cells and a non-GS outlier. Scramble G.
        g = np.array([4, 1, 3, 0, 7, 2, 5, 6])
        batch = np.array([0, 1, 1, 0, 0, 0, 1, 1])
        hist = np.array([-1, 0, 1, 2, 3, 4, -1, 5])
        frame = pd.DataFrame(dict(G=g, batch=batch[g], hist_row=hist[g]))
        rank = np.array([2., 0., 1., 50., 1., 2., 0., 50.])
        for j, name in enumerate(DESCRIPTORS):
            x = rank + 5 * batch[g]
            frame[name] = np.exp(x) if j in (0, 3) else x
        frame.loc[frame.G.isin([3, 7]), DESCRIPTORS[3]] = np.nan
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'aux.npz'
            for draw in (0, 1):
                aux = build_aux(frame, draw)
                np.savez(path, **aux)
                tr, ev = ([0], [6]) if draw == 0 else ([6], [0])
                rows, z, digest = load_morph_aux(path, hist, batch, draw, tr, ev)
                order = [5, 3, 4] if draw == 0 else [1, 7, 2]
                np.testing.assert_array_equal(np.sort(rows), sorted(order))
                expected = np.repeat(np.array([[-1.], [0.], [1.]]) * np.sqrt(1.5), 4, axis=1)
                expected[:, 3] = [-1., np.nan, 1.]
                np.testing.assert_allclose(z[order], expected, atol=1e-6)
                self.assertTrue(np.isnan(z[np.r_[tr, ev]]).all())
                self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
                for bad_draw, bad_tr, bad_ev in [(1-draw, tr, ev), (draw, [rows[0]], ev), (draw, tr, [rows[0]])]:
                    with self.assertRaises(ValueError):
                        load_morph_aux(path, hist, batch, bad_draw, bad_tr, bad_ev)
                for bad_g in ([rows[0]] * 3, [*rows[:-1], tr[0]], rows[:-1]):
                    np.savez(path, **{**aux, 'G': bad_g})
                    with self.assertRaises(ValueError):
                        load_morph_aux(path, hist, batch, draw, tr, ev)

    def test_masked_mse(self):
        nan = float('nan')
        y = torch.tensor([[1., 4., nan, nan], [3., nan, nan, nan]])
        pred = torch.zeros_like(y, requires_grad=True)
        loss = morph_mse(pred, y)
        self.assertEqual(loss.item(), (5 + 16) / 2)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[-.5, -4., 0., 0.], [-1.5, 0., 0., 0.]]))
        pred.grad = None
        empty = morph_mse(pred, torch.full_like(y, nan))
        self.assertEqual(empty.item(), 0.)
        empty.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(y))


if __name__ == '__main__':
    unittest.main()
