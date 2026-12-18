"""N053: pretrained ViT / ConvNeXt backbones for the 24-channel label-free input (23 LED log-normalised images + phase).

Adapter = learned per-LED gate (24 scalars, init 1; |gate| after training = learned LED weighting) -> resize to the backbone's
native token grid -> backbone with its RGB patch-embedding adapted to 24 input channels (timm adapt_input_conv: RGB weights
repeated and rescaled by 3/24, so a constant image gives the same response as a grey RGB image). Output = pooled feature vector.

archs:  dinov3_s     timm vit_small_patch16_dinov3.lvd1689m (21.6 M), 128 -> 256 px (16x16 tokens)
        dinov3_b     timm vit_base_patch16_dinov3.lvd1689m  (85.7 M), 128 -> 256 px
        dinobloom_b  DinoBloom-B (DINOv2 ViT-B/14 tuned on blood smears; 85.7 M), 128 -> 224 px (16x16 tokens)
        superbloom_l SuperBloom-L (DINOv3 ViT-L/16 hematology foundation model; 303.1 M), 128 -> 224 px (14x14 tokens)
        dinobloom_l  DinoBloom-L (DINOv2 ViT-L/14 tuned on blood smears; 304 M), 128 -> 224 px (16x16 tokens)
        cytoland     VSCyto2D UNeXt2 encoder (ConvNeXtV2), see build(); weights path in CYTO_CKPT
Weights are read from local files only (compute nodes have no internet)."""
import copy, glob, os, torch, torch.nn as nn, torch.nn.functional as F, timm
from timm.models._manipulate import adapt_input_conv, checkpoint, checkpoint_seq

W = os.environ.get('BSCCM_WORK', '/hnvme/workspace/v181bb10-bsccm')
HF = W + '/models/hf'
SUPERBLOOM_L_CKPT = os.environ.get('SUPERBLOOM_L_CKPT', '/p/project1/hai_1421/shared/bsccm/models/SuperBloom/superbloom-l.pth')
DINOBLOOM_L_CKPT = os.environ.get('DINOBLOOM_L_CKPT', '/p/project1/hai_1421/shared/group4/models/DinoBloom-L/DinoBloom-L.pth')
ARCHS = ('dinov3_s', 'dinov3_b', 'dinobloom_b', 'cytoland', 'superbloom_l', 'dinobloom_l')


def _snapshot(repo):
    f = sorted(glob.glob(f'{HF}/models--timm--{repo}/snapshots/*/model.safetensors'))
    if not f: raise SystemExit(f'N053: no local weights for {repo} under {HF}')
    return f[-1]


class LEDGate(nn.Module):
    def __init__(s, c):
        super().__init__(); s.g = nn.Parameter(torch.ones(c))

    def forward(s, x): return x * s.g.view(1, -1, 1, 1).to(x.dtype)


class LFBackbone(nn.Module):
    def __init__(s, arch, in_chans=24, drop_path=0.1, img_size=0, vit_pool=''):
        super().__init__()
        if arch not in ARCHS: raise SystemExit(f'unknown N053 arch {arch}')
        if img_size and arch not in ('dinov3_s', 'dinov3_b', 'superbloom_l'):
            raise ValueError(f'img_size override is only supported for RoPE DINOv3/SuperBloom backbones, got {arch}')
        s.arch, s.gate = arch, LEDGate(in_chans)
        s._orig_patch_proj_w = None
        s._orig_patch_proj_b = None
        if arch in ('dinov3_s', 'dinov3_b'):
            repo = {'dinov3_s': 'vit_small_patch16_dinov3.lvd1689m', 'dinov3_b': 'vit_base_patch16_dinov3.lvd1689m'}[arch]
            s.size = int(img_size) if img_size else 256
            if s.size <= 0 or s.size % 16 != 0:
                raise ValueError(f'{arch} img_size must be a positive multiple of 16, got {s.size}')
            s.net = timm.create_model(repo.split('.')[0], pretrained=True, num_classes=0, in_chans=in_chans, img_size=s.size,
                                      drop_path_rate=drop_path, pretrained_cfg_overlay=dict(file=_snapshot(repo)))
        elif arch == 'dinobloom_b':
            s.size = 224
            s.net = timm.create_model('vit_base_patch14_dinov2', pretrained=False, num_classes=0, img_size=224, in_chans=in_chans,
                                      drop_path_rate=drop_path)
            sd = torch.load(f'{W}/models/DinoBloom-B.pth', map_location='cpu', weights_only=True)['teacher']
            sd = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.') and k != 'backbone.mask_token'}
            sd['patch_embed.proj.weight'] = adapt_input_conv(in_chans, sd['patch_embed.proj.weight'])
            missing, unexpected = s.net.load_state_dict(sd, strict=False)
            if missing or unexpected: raise SystemExit(f'DinoBloom-B load mismatch: missing {missing} unexpected {unexpected}')
        elif arch == 'superbloom_l':
            s.size = int(img_size) if img_size else 224
            if s.size <= 0 or s.size % 16 != 0:
                raise ValueError(f'superbloom_l img_size must be a positive multiple of 16, got {s.size}')
            _sb_kw = {'global_pool': vit_pool} if vit_pool else {}
            s.net = timm.create_model('vit_large_patch16_dinov3', pretrained=False, num_classes=0, img_size=s.size, in_chans=in_chans,
                                      drop_path_rate=drop_path, **_sb_kw)
            raw = torch.load(SUPERBLOOM_L_CKPT, map_location='cpu', weights_only=False)['teacher']
            sd = {}
            for k, v in raw.items():
                if 'dino_head' in k or 'ibot_head' in k:
                    continue
                nk = k[len('backbone.'):] if k.startswith('backbone.') else k
                if nk in ('mask_token', 'rope_embed.periods') or nk.endswith(('.qkv.bias', '.qkv.bias_mask')):
                    continue
                if nk == 'storage_tokens':
                    nk = 'reg_token'
                nk = nk.replace('.ls1.gamma', '.gamma_1').replace('.ls2.gamma', '.gamma_2')
                sd[nk] = v
            s._orig_patch_proj_w = sd['patch_embed.proj.weight'].detach().float().clone()
            s._orig_patch_proj_b = sd['patch_embed.proj.bias'].detach().float().clone() if 'patch_embed.proj.bias' in sd else None
            sd['patch_embed.proj.weight'] = adapt_input_conv(in_chans, sd['patch_embed.proj.weight'])
            missing, unexpected = s.net.load_state_dict(sd, strict=False)
            if missing or unexpected: raise SystemExit(f'SuperBloom-L load mismatch: missing {missing} unexpected {unexpected}')
        elif arch == 'dinobloom_l':
            s.size = 224
            s.net = timm.create_model('vit_large_patch14_dinov2', pretrained=False, num_classes=0, img_size=224, in_chans=in_chans,
                                      drop_path_rate=drop_path)
            raw = torch.load(DINOBLOOM_L_CKPT, map_location='cpu', weights_only=False)['teacher']
            sd = {k[len('backbone.'):]: v for k, v in raw.items() if k.startswith('backbone.') and k != 'backbone.mask_token'}
            s._orig_patch_proj_w = sd['patch_embed.proj.weight'].detach().float().clone()
            s._orig_patch_proj_b = sd['patch_embed.proj.bias'].detach().float().clone() if 'patch_embed.proj.bias' in sd else None
            sd['patch_embed.proj.weight'] = adapt_input_conv(in_chans, sd['patch_embed.proj.weight'])
            missing, unexpected = s.net.load_state_dict(sd, strict=False)
            if missing or unexpected: raise SystemExit(f'DinoBloom-L load mismatch: missing {missing} unexpected {unexpected}')
        else:   # cytoland: ConvNeXtV2 encoder of the VSCyto2D UNeXt2 (keys remapped to timm by bsccm.cytoland)
            from bsccm.cytoland import build_encoder
            s.size = 128; s.net = build_encoder(in_chans, drop_path)
        s.num_features = s.net.num_features

    def make_ext_patch_embed(s, in_chans=3):
        """Clone patch_embed architecture for an external 3-ch modality, initialized from original 3-ch hematology weights."""
        if not hasattr(s.net, 'patch_embed'):
            raise ValueError(f'{s.arch} has no ViT patch_embed')
        pe = copy.deepcopy(s.net.patch_embed)
        old = pe.proj
        new_proj = nn.Conv2d(in_chans, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                             padding=old.padding, bias=(old.bias is not None))
        with torch.no_grad():
            if s._orig_patch_proj_w is not None:
                w = s._orig_patch_proj_w if in_chans == s._orig_patch_proj_w.shape[1] else adapt_input_conv(in_chans, s._orig_patch_proj_w)
                new_proj.weight.copy_(w.to(dtype=new_proj.weight.dtype))
                if new_proj.bias is not None and s._orig_patch_proj_b is not None:
                    new_proj.bias.copy_(s._orig_patch_proj_b.to(dtype=new_proj.bias.dtype))
            else:
                new_proj.weight.copy_(adapt_input_conv(in_chans, old.weight.detach()).to(dtype=new_proj.weight.dtype))
        pe.proj = new_proj
        return pe

    def forward_ext(s, x, patch_embed):
        """Forward pass for an external modality using a modality-specific PatchEmbed and shared ViT blocks."""
        if x.shape[-1] != s.size or x.shape[-2] != s.size:
            x = F.interpolate(x, size=(s.size, s.size), mode='bilinear', align_corners=False)
        tokens = patch_embed(x)
        net = s.net
        if hasattr(net, 'rope'):   # timm Eva (SuperBloom-L / DINOv3)
            t, rot_pos_embed = net._pos_embed(tokens)
            t = net.norm_pre(t)
            for blk in net.blocks:
                if net.grad_checkpointing and not torch.jit.is_scripting():
                    t = checkpoint(blk, t, rope=rot_pos_embed, use_reentrant=False)
                else:
                    t = blk(t, rope=rot_pos_embed)
        else:   # timm VisionTransformer (DinoBloom-L / DINOv2)
            t = net._pos_embed(tokens)
            t = net.patch_drop(t)
            t = net.norm_pre(t)
            if net.grad_checkpointing and not torch.jit.is_scripting():
                t = checkpoint_seq(net.blocks, t)
            else:
                t = net.blocks(t)
        t = net.norm(t)
        return net.forward_head(t)

    def forward(s, x):
        x = s.gate(x)
        if x.shape[-1] != s.size: x = F.interpolate(x, size=(s.size, s.size), mode='bilinear', align_corners=False)
        return s.net(x)

    def led_weights(s):
        """|gate_c| x L2 norm of the patch-embedding (or stem) weights of input channel c: effective per-channel gain."""
        w = s.net.patch_embed.proj.weight if hasattr(s.net, 'patch_embed') else s.net.stem[0].weight
        return (s.gate.g.detach().abs() * w.detach().float().transpose(0, 1).flatten(1).norm(dim=1)).cpu().tolist()
