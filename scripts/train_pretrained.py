"""Train the second segmenter: U-Net with an ImageNet-pretrained MobileNetV2 encoder (run on a Kaggle T4).

Same splits (data/splits.json, 700 train / 150 val), seed 42, same augmentation (random flips) and the same loss as
the compact U-Net (BCE + Dice), so the encoder is the main difference. Early stopping on the validation Dice, as for
the compact model (the validation Dice of the kept epoch is therefore slightly optimistic for both models).
Outputs:
  checkpoints/unet_pretrained.pt          dict {arch, encoder, dropout, input, state_dict, epoch, val_dice, ...}
  reports/pretrained_train_log.json       per-epoch loss / val Dice / lr, final val metrics, SHA-256 of the weights
Usage: python -m scripts.train_pretrained [--epochs 100 --lr 3e-4 --patience 15]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from scripts.train_unet import dice_loss, evaluate
from src.seed import set_seed
from src.tools.dataset import KvasirSeg
from src.tools.pretrained_unet import DEFAULT_ENCODER, PretrainedUNet, checkpoint_dict

CKPT = Path("checkpoints/unet_pretrained.pt")
LOG = Path("reports/pretrained_train_log.json")


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name() if device == "cuda" else "")
    tr = DataLoader(KvasirSeg("train", args.size, augment=True), batch_size=args.bs, shuffle=True,
                    num_workers=args.workers, pin_memory=True, drop_last=True)
    va = DataLoader(KvasirSeg("val", args.size), batch_size=args.bs, num_workers=args.workers)

    model = PretrainedUNet(args.encoder, encoder_weights="imagenet", p=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"encoder {args.encoder}, {n_params:,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    bce = nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CKPT.parent.mkdir(exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    best, bad, hist, t0 = -1.0, 0, [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, _ in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
            out = out.float()
            loss = bce(out, y) + dice_loss(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        m = evaluate(model, va, device)["dice"]
        sched.step(m)
        lr = opt.param_groups[0]["lr"]
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_dice": m, "lr": lr})
        print(f"epoch {ep:03d} | loss {np.mean(losses):.4f} | val dice {m:.4f} | lr {lr:.1e} | "
              f"{time.time() - t0:.0f} s")
        if m > best:
            best, bad = m, 0
            torch.save(checkpoint_dict(model, epoch=ep, val_dice=m, seed=args.seed, lr=args.lr), CKPT)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    ck = torch.load(CKPT, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    res = evaluate(model, va, device, full=True)
    out = {"encoder": args.encoder, "n_params": n_params, "args": vars(args), "best_epoch": ck["epoch"],
           "val": res, "checkpoint": str(CKPT), "checkpoint_mb": round(CKPT.stat().st_size / 1e6, 2),
           "sha256": sha256(CKPT), "minutes": round((time.time() - t0) / 60, 1), "history": hist}
    LOG.write_text(json.dumps(out, indent=2))
    print("pretrained U-Net (val):", res, "| best epoch", ck["epoch"], "|", out["checkpoint_mb"], "MB | sha256",
          out["sha256"])


if __name__ == "__main__":
    main()
