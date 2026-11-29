"""Extract frozen N051 features only on the draw excluded by each encoder."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from n101_common import DATA, MODEL, REPO, TARGETS, cohort, save_npz
sys.path.insert(0, str(REPO))
from bsccm.gpu_norm import GPUNorm, RawSet


def load_encoder(draw, device):
    run = MODEL[draw]
    path = DATA / "runs" / run / "ckpt.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    expected = dict(protocol=f"b{1-draw}to{draw}", channels="all", phase=1, arch="resnet50",
                    epochs=10, seed=0, include_gs=0, targets=TARGETS.name, dann=0.)
    if (any(cfg.get(k) != v for k, v in expected.items()) or ck["ep"] != cfg["epochs"]
            or Path(cfg["init_ssl"]).parts[-2:] != (f"n031_ssl_aug_ex{draw}", "encoder_final.pt")):
        raise ValueError(f"unexpected checkpoint configuration in {path}")
    with np.load(TARGETS) as t:
        train = ck["tr"]
        if (t["batch"][train] == draw).any() or (t["hist_row"][train] >= 0).any():
            raise ValueError("checkpoint training rows violate draw/GS exclusion")
    enc = timm.create_model("resnet50", in_chans=48, num_classes=0, pretrained=False)
    state = {k[4:]: v for k, v in ck["m"].items() if k.startswith("enc.")}
    enc.load_state_dict(state, strict=True)
    return enc.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def extract(enc, norm, rows, device, bs, workers):
    gpu = device == "cuda"
    loader = DataLoader(RawSet(rows), batch_size=bs, num_workers=workers, pin_memory=gpu)
    arrays = []
    for raw, phase, g in loader:
        x = norm(raw.to(device), phase.to(device), g.to(device), ch="all", phase=True, shift=0)
        x = torch.cat((x, torch.ones_like(x)), dim=1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device, torch.bfloat16, enabled=gpu):
            feats = enc(x)
        arrays.append((g.numpy(), feats.half().cpu().numpy()))
    ids, h = (np.concatenate(col) for col in zip(*arrays))
    if not np.array_equal(ids, rows) or h.shape != (len(rows), 2048) or not np.isfinite(h).all():
        raise ValueError("incomplete, misordered or invalid feature output")
    return h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-per-draw", type=int, help="smoke test only; partial files fail analysis")
    args = p.parse_args()
    if args.limit_per_draw is not None and args.limit_per_draw < 1:
        p.error("limit must be positive")
    df = cohort()
    norm = GPUNorm(args.device)
    for draw, part in df.groupby("batch", sort=True):
        if args.limit_per_draw is not None:
            part = part.head(args.limit_per_draw)
        enc = load_encoder(draw, args.device)
        h = extract(enc, norm, part.G.to_numpy(), args.device, args.batch_size, args.workers)
        path = args.out / f"{MODEL[draw]}_gs.npz"
        save_npz(path, H=h, G=part.G.to_numpy(), hist_row=part.hist_row.to_numpy(),
                 encoder=np.array(MODEL[draw]), batch=part.batch.to_numpy())
        print(f"{path} {h.shape}", flush=True)
        del enc


if __name__ == "__main__":
    main()
