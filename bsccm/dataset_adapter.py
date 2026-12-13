"""Origin: cc (Claude Code, 2026-12-13) - N149 lightweight per-dataset FiLM + lineage logit-bias adapter.
Purpose: Absorb microscope- and cohort-level contrast/staining offsets and cell-type prior shifts
across heterogeneous label-free WBC datasets (`bsccm`, `sbiad452`, `cleanet`, `bbbc045`, `guck`)
using ONE adapter slot per dataset (never per slide or per blood draw -> zero draw/slide leakage).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DatasetAdapter(nn.Module):
    """Per-dataset pooled-feature FiLM (`h * (1 + gamma_d) + beta_d`) + optional lineage logit bias."""

    def __init__(self, nf: int, dataset_names: list[str] | tuple[str, ...], n_lin: int = 6):
        super().__init__()
        if not dataset_names:
            raise ValueError("dataset_names must be non-empty")
        self.dataset_names = tuple(str(n) for n in dataset_names)
        self.name_to_idx = {n: i for i, n in enumerate(self.dataset_names)}
        self.gamma = nn.Parameter(torch.zeros(len(self.dataset_names), int(nf)))
        self.beta = nn.Parameter(torch.zeros(len(self.dataset_names), int(nf)))
        self.lin_bias = nn.Parameter(torch.zeros(len(self.dataset_names), int(n_lin)))

    def _idx(self, name: str) -> int:
        if name not in self.name_to_idx:
            raise KeyError(f"Unknown dataset adapter slot {name!r}; expected one of {self.dataset_names}")
        return self.name_to_idx[name]

    def film(self, h: torch.Tensor, name: str) -> torch.Tensor:
        """Apply dataset-level feature affine calibration on pooled features `h`."""
        i = self._idx(name)
        hf = h.float()
        return hf * (1.0 + self.gamma[i].unsqueeze(0)) + self.beta[i].unsqueeze(0)

    def lin_bias_for(self, name: str) -> torch.Tensor:
        """Return dataset-level lineage logit prior offset vector `(n_lin,)`."""
        return self.lin_bias[self._idx(name)]

    def l2(self) -> torch.Tensor:
        """Mean squared norm per dataset of FiLM gamma and beta parameters."""
        n = float(len(self.dataset_names))
        return (self.gamma.float().square().sum() + self.beta.float().square().sum()) / n
