"""
Training skeleton for the GeoCLIP-style campus model.

Real run (from the repo root, with the photo drive mounted):
  python GC_train.py --photos-dir /Volumes/equadphotos --limit 250 \
      --train-fraction 0.7 --cache-features --epochs 10

Smoke test with no data and no downloads:
  python GC_train.py --synthetic --backbone tiny --no-pretrained --epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageOps

from GC_model import Cfg, GeoCLIPCampus, latlon_to_xy, xy_to_latlon


def haversine_m(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b: (N,2) [lat, lon] degrees (float64) -> metres."""
    r = 6_371_000.0
    p1, p2 = torch.deg2rad(a[:, 0]), torch.deg2rad(b[:, 0])
    dphi, dl = p2 - p1, torch.deg2rad(b[:, 1] - a[:, 1])
    h = torch.sin(dphi / 2) ** 2 + torch.cos(p1) * torch.cos(p2) * torch.sin(dl / 2) ** 2
    return 2 * r * torch.asin(torch.sqrt(h))


def build_grid_gallery(xy: torch.Tensor, spacing: float, buffer_m: float) -> torch.Tensor:
    """Grid points (metres) that lie within buffer_m of at least one training photo."""
    lo, hi = xy.min(0).values - buffer_m, xy.max(0).values + buffer_m
    grid = torch.cartesian_prod(torch.arange(lo[0], hi[0], spacing), torch.arange(lo[1], hi[1], spacing))
    return grid[torch.cdist(grid, xy).min(1).values <= buffer_m]


def synthetic_data(n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    xy = (torch.rand(n, 2, generator=g) - 0.5) * 200.0           # 200 m square
    colour = torch.stack([xy[:, 0] / 100, xy[:, 1] / 100, (xy.sum(1) / 200)], dim=1)
    x = colour[:, :, None, None].expand(n, 3, 224, 224) + 0.05 * torch.randn(n, 3, 224, 224, generator=g)
    return x.contiguous(), xy_to_latlon(xy)


def _gps_degrees(values: Sequence[float], reference: str) -> float:
    if len(values) != 3:
        raise ValueError("GPS coordinate must contain degrees, minutes, and seconds")
    coordinate = float(values[0]) + float(values[1]) / 60 + float(values[2]) / 3600
    if reference in ("S", "W"):
        coordinate = -coordinate
    elif reference not in ("N", "E"):
        raise ValueError(f"unsupported GPS direction: {reference!r}")
    return coordinate


def _image_location(path: Path) -> tuple[float, float] | None:
    with Image.open(path) as image:
        gps = image.getexif().get_ifd(34853)
    if not gps or any(tag not in gps for tag in (1, 2, 3, 4)):
        return None
    return (
        _gps_degrees(gps[2], gps[1]),
        _gps_degrees(gps[4], gps[3]),
    )


def _load_geotagged_photos(
    photos_dir: Path, limit: int, train_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not photos_dir.is_dir():
        raise FileNotFoundError(f"photo folder does not exist: {photos_dir}")

    candidates: list[tuple[Path, tuple[float, float]]] = []
    image_paths = sorted(
        p for p in photos_dir.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(photos_dir).parts)
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    skipped = 0
    for path in image_paths:
        try:
            location = _image_location(path)
        except (OSError, TypeError, ValueError) as exc:
            print(f"Skipping unreadable image {path}: {exc}")
            skipped += 1
            continue
        if location is None:
            skipped += 1
            continue
        candidates.append((path, location))

    if len(candidates) < limit:
        raise ValueError(
            f"Need {limit} readable geotagged photos, found {len(candidates)} "
            f"under {photos_dir}. Skipped {skipped} files without usable GPS metadata."
        )

    random.Random(seed).shuffle(candidates)
    selected = candidates[:limit]
    split_at = int(limit * train_fraction)
    if split_at < 2 or split_at >= limit:
        raise ValueError("the split must leave at least two training photos and one test photo")

    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])
    images = []
    locations = []
    for path, location in selected:
        with Image.open(path) as image:
            images.append(preprocess(ImageOps.exif_transpose(image).convert("RGB")))
        locations.append(location)

    X = torch.stack(images)
    y = torch.tensor(locations, dtype=torch.float64)
    print(
        f"Loaded {limit} geotagged photos from {photos_dir}: "
        f"{split_at} train, {limit - split_at} test "
        f"(skipped {skipped} files without usable GPS metadata)."
    )
    return X[:split_at], y[:split_at], X[split_at:], y[split_at:]


@torch.no_grad()
def evaluate(model, X_or_feats, y_ll, cached: bool, bs: int = 64) -> float:
    model.eval()
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(X_or_feats), bs):
        b = X_or_feats[i:i + bs].to(device)
        emb = model.embed_from_features(b) if cached else model.embed_images(b)
        preds.append(xy_to_latlon(model.predict_xy_from_emb(emb).cpu()))
    return float(haversine_m(torch.cat(preds), y_ll.cpu()).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos-dir", default="/Volumes/equadphotos")
    ap.add_argument("--limit", type=int, default=250, help="number of geotagged photos to use")
    ap.add_argument("--train-fraction", type=float, default=0.7)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--backbone", default="vit_b_16")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--unfreeze-last-n", type=int, default=0)
    ap.add_argument("--cache-features", action="store_true", help="precompute frozen features once (no augmentation)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--emb-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wavelengths", type=float, nargs="+", default=[200.0, 40.0, 8.0])
    ap.add_argument("--init-temp", type=float, default=0.07)
    ap.add_argument("--queue-size", type=int, default=1024)
    ap.add_argument("--soft-sigma-m", type=float, default=5.0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--gallery-spacing", type=float, default=3.0)
    ap.add_argument("--gallery-buffer", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="geoclip_campus.pth")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if a.synthetic:
        Xtr, ytr = synthetic_data(96, 0)
        Xva, yva = synthetic_data(32, 1)
    else:
        if a.limit < 3:
            ap.error("--limit must be at least 3")
        if not 0 < a.train_fraction < 1:
            ap.error("--train-fraction must be between 0 and 1")
        Xtr, ytr, Xva, yva = _load_geotagged_photos(
            Path(a.photos_dir), a.limit, a.train_fraction, a.seed
        )
    xy_tr = latlon_to_xy(ytr)

    if device.type == "mps":
        print("Using Apple Metal (MPS)")
    elif device.type == "cuda":
        print("Using CUDA")
    else:
        print("Using CPU")

    cfg = Cfg(backbone=a.backbone, pretrained_backbone=not a.no_pretrained,
              unfreeze_last_n=a.unfreeze_last_n, emb_dim=a.emb_dim, dropout=a.dropout,
              wavelengths_m=tuple(a.wavelengths), init_temp=a.init_temp, queue_size=a.queue_size,
              soft_sigma_m=a.soft_sigma_m, topk=a.topk)
    model = GeoCLIPCampus(cfg).to(device)
    gallery = build_grid_gallery(xy_tr, a.gallery_spacing, a.gallery_buffer)
    model.set_gallery(gallery)
    print(f"gallery points: {len(gallery)} (stored as {model.gallery_xy.shape[0]})")

    cached = a.cache_features and not model.backbone_trainable
    if cached:
        with torch.no_grad():
            feat = lambda X: torch.cat([model.backbone_features(X[i:i + 32].to(device)) for i in range(0, len(X), 32)])
            Ftr, Fva = feat(Xtr), feat(Xva)
        train_in, val_in = Ftr, Fva
    else:
        train_in, val_in = Xtr, Xva

    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": a.lr_head}]
    if bb_params:
        groups.append({"params": bb_params, "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(train_in) / a.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    base = float(haversine_m(xy_to_latlon(xy_tr.mean(0, keepdim=True)).expand(len(yva), 2), yva).mean())
    print(f"predict-the-mean baseline on test: {base:.1f} m")
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_in))
        tot = 0.0
        for i in range(0, len(perm), a.batch_size):
            idx = perm[i:i + a.batch_size]
            if len(idx) < 2:
                continue
            xb = train_in[idx].to(device)
            emb = model.embed_from_features(xb) if cached else model.embed_images(xb)
            loss = model.contrastive_loss(emb, xy_tr[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            model.enqueue(xy_tr[idx].to(device))
            tot += loss.item()
        print(f"epoch {epoch:3d} loss {tot:8.3f}")

    test_m = evaluate(model, val_in, yva, cached)
    torch.save(model.state_dict(), a.output)
    Path(a.output).with_suffix(".json").write_text(json.dumps(cfg.__dict__, default=list, indent=2))
    print(f"held-out test average distance: {test_m:.1f} m")
    print(f"saved checkpoint to {a.output} (+ cfg json)")


if __name__ == "__main__":
    main()