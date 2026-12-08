"""N119: Rank-N-Contrast (Zha et al., NeurIPS 2023, arXiv 2210.01189) for multi-target regression with missing labels.

For each target t, the cells of the batch labelled for t form a set S_t (|S_t| >= min_n, else t is skipped). A per-target linear projection
z = proj_t(features) is ordered by the label: for anchor i and positive j (j != i),
    l_ij = -log( exp(s_ij / tau) / sum_{k != i, |y_i - y_k| >= |y_i - y_j|} exp(s_ik / tau) ),   s = -||z_i - z_j||_2
and the target loss is the mean over all (i, j) pairs (the official defaults: L2 feature similarity, L1 label distance, tau = 2).
Ties in the label (clip floors) are handled exactly by the >= rule. The loss of a batch is the mean over the evaluated targets.
Memory is O(n^2) per anchor chunk (n^3 / chunk overall); n <= a few hundred per target at the batch sizes used."""
import torch
import torch.nn as nn


def rnc_loss(z, y, tau=2.0, chunk=64):
    """z (n, d) features, y (n,) labels -> scalar RNC loss (mean over the n (n - 1) anchor/positive pairs)."""
    n = z.shape[0]
    if n < 2: return z.sum() * 0
    s = -torch.cdist(z.float(), z.float(), p=2) / tau                     # (n, n) similarities
    dy = (y.float()[:, None] - y.float()[None, :]).abs()                  # (n, n) label distances
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    tot = s.new_zeros(())
    for a in range(0, n, chunk):
        sa, da, ea = s[a:a + chunk], dy[a:a + chunk], eye[a:a + chunk]   # anchors a..a+chunk
        # denominator set for (i, j): k != i and d_ik >= d_ij  -> mask (c, n_j, n_k)
        m = (da[:, None, :] >= da[:, :, None]) & ~ea[:, None, :]
        logden = torch.logsumexp(sa[:, None, :].expand(-1, n, -1).masked_fill(~m, float('-inf')), dim=2)   # (c, n_j)
        l = (logden - sa).masked_fill(ea, 0.)                             # positives j != i
        tot = tot + l.sum()
    return tot / (n * (n - 1))


class RNCHeads(nn.Module):
    """One linear projection per target (features -> dim) + rnc_loss over each target's labelled cells."""
    def __init__(self, in_dim, n_targets, dim=128, tau=2.0, min_n=16):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(in_dim, dim) for _ in range(n_targets)]); self.tau, self.min_n = tau, min_n

    def forward(self, feat, Y, M, targets=None):
        """feat (B, in_dim); Y (B, T) labels; M (B, T) bool label mask; targets: iterable of target indices (default all).
        Returns (loss, n_targets_used); loss = 0 (with grad graph) when no target has >= min_n labelled cells."""
        ls = []
        for t in (range(len(self.proj)) if targets is None else targets):
            k = M[:, t]
            if int(k.sum()) < self.min_n: continue
            ls.append(rnc_loss(self.proj[t](feat[k]), Y[k, t], self.tau))
        if not ls: return feat.sum() * 0, 0
        return torch.stack(ls).mean(), len(ls)
