"""Convert the public VSCyto2D (Cytoland) Lightning checkpoint into the timm convnextv2_tiny encoder state dict
expected by bsccm/cytoland.py (CKPT). Key renames as documented there: drop the 3-D stem, stem.conv2d->stem.0,
stem.norm->stem.1, dwconv->conv_dw, layernorm->norm. Loads tensors only (weights_only=True).
usage: convert_cytoland.py [ckpt_in] [pt_out]   (defaults under $BSCCM_WORK/models/cytoland/)
source: https://public.czbiohub.org/comp.micro/viscy/VS_models/VSCyto2D/VSCyto2D/epoch=399-step=23200.ckpt"""
import os, sys, torch

W = os.environ.get('BSCCM_WORK', '/hnvme/workspace/v181bb10-bsccm') + '/models/cytoland'
src = sys.argv[1] if len(sys.argv) > 1 else W + '/vscyto2d_epoch399.ckpt'
dst = sys.argv[2] if len(sys.argv) > 2 else W + '/converted/vscyto2d_encoder_timm_convnextv2_tiny_s2stem.pt'
P = 'model.encoder.'
sd = torch.load(src, map_location='cpu', weights_only=True)['state_dict']
out = {}
for k, v in sd.items():
    if not k.startswith(P) or k.startswith(P + 'stem.conv3d.'):
        continue
    k = k[len(P):].replace('stem.conv2d.', 'stem.0.').replace('stem.norm.', 'stem.1.')
    k = k.replace('.dwconv.', '.conv_dw.').replace('.layernorm.', '.norm.')
    out[k] = v.clone()
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.save(out, dst)
print(f'wrote {len(out)} tensors -> {dst}')
