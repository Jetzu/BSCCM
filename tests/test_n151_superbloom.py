"""Unit tests for N151 SuperBloom-L and DinoBloom-L backbones and 3-ch external PatchEmbed stems."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
import torch.nn.functional as F

from bsccm.encoders import ARCHS, LFBackbone, SUPERBLOOM_L_CKPT, DINOBLOOM_L_CKPT


@pytest.mark.parametrize('arch,ckpt', [('superbloom_l', SUPERBLOOM_L_CKPT), ('dinobloom_l', DINOBLOOM_L_CKPT)])
def test_hematology_vit_large_load_and_forward(arch, ckpt):
    assert arch in ARCHS
    assert os.path.exists(ckpt), f'Missing checkpoint: {ckpt}'
    torch.manual_seed(0)
    net = LFBackbone(arch, in_chans=24, drop_path=0.0).eval()
    assert net.num_features == 1024

    x = torch.randn(2, 24, 128, 128)
    with torch.no_grad():
        h = net(x.contiguous(memory_format=torch.channels_last))
    assert h.shape == (2, 1024)
    assert torch.isfinite(h).all()

    lw = net.led_weights()
    assert len(lw) == 24
    assert all(isinstance(v, float) and v > 0.0 and torch.isfinite(torch.tensor(v)) for v in lw)


@pytest.mark.parametrize('arch', ['superbloom_l', 'dinobloom_l'])
def test_forward_ext_matches_net_and_grad_ckpt(arch):
    torch.manual_seed(1)
    net = LFBackbone(arch, in_chans=24, drop_path=0.0).eval()
    x24 = torch.randn(2, 24, 128, 128)
    with torch.no_grad():
        x_res = F.interpolate(x24, size=(net.size, net.size), mode='bilinear', align_corners=False)
        ref = net.net(x_res)
        got = net.forward_ext(x24, net.net.patch_embed)
    max_diff = float((ref - got).abs().max())
    assert max_diff < 1e-5, f'{arch} forward_ext mismatch: max_diff={max_diff}'

    # External 3-ch stem (native pretrained 3-ch hematology patch embed) + gradient flow with & without grad_ckpt
    ext_stem = net.make_ext_patch_embed(3)
    assert ext_stem.proj.weight.shape[1] == 3
    net.train()
    x3 = torch.randn(2, 3, 128, 128)
    for use_ckpt in (False, True):
        net.net.set_grad_checkpointing(use_ckpt)
        net.zero_grad(set_to_none=True)
        ext_stem.zero_grad(set_to_none=True)
        h_ext = net.forward_ext(x3, ext_stem)
        assert h_ext.shape == (2, 1024) and torch.isfinite(h_ext).all()
        h_ext.square().mean().backward()
        assert ext_stem.proj.weight.grad is not None and ext_stem.proj.weight.grad.abs().max() > 0
        # Check last transformer block received gradients
        last_blk_grad = next(p.grad for p in net.net.blocks[-1].parameters() if p.requires_grad)
        assert last_blk_grad is not None and last_blk_grad.abs().max() > 0
