"""
GeoCLIP-style image <-> location contrastive model, adapted to a campus-sized area.

What is kept from GeoCLIP (Vivanco Cepeda et al., NeurIPS 2023):
  * image encoder  = (frozen) ViT backbone + small trainable MLP head
  * location encoder = random Fourier features at several scales -> one MLP per scale -> summed
  * image->GPS contrastive loss with a learnable temperature and a "dynamic queue" of extra GPS negatives
  * prediction = retrieve from a GPS gallery

What is changed for ~200 m x 200 m of campus:
  * no Equal Earth projection; we use a FIXED local frame in metres (REF_LAT / REF_LON never change)
  * Fourier scales are given as wavelengths in metres (the paper's sigma = 2^0, 2^4, 2^8 are for the whole Earth)
  * the gallery is a dense grid around your training photos (so predictions can fall between train spots)
  * optional soft targets (photos from the same spot are not true negatives of each other)

Submission contract (course Section 2.3.1): `Model()` needs no arguments, `predict(batch)` returns
[lat, lon] in raw degrees, and every weight must live in model.pt. Only torch/torchvision/numpy are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- fixed local frame (data independent: never recompute these from a split) -------------------
REF_LAT, REF_LON = 39.9519, -75.1914
M_PER_DEG_LAT = 111_132.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(REF_LAT))
GALLERY_SIZE = 2048  # FIXED: buffer shapes must match between training and model.py (see notes)


def latlon_to_xy(latlon: Any) -> torch.Tensor:
    """(N,2) [lat, lon] degrees -> (N,2) [east_m, north_m], converted in float64."""
    ll = torch.as_tensor(latlon, dtype=torch.float64)
    x = (ll[:, 1] - REF_LON) * M_PER_DEG_LON
    y = (ll[:, 0] - REF_LAT) * M_PER_DEG_LAT
    return torch.stack([x, y], dim=1).float()


def xy_to_latlon(xy: Any) -> torch.Tensor:
    """(N,2) metres -> (N,2) [lat, lon] degrees, float64."""
    xy = torch.as_tensor(xy, dtype=torch.float64)
    return torch.stack([REF_LAT + xy[:, 1] / M_PER_DEG_LAT, REF_LON + xy[:, 0] / M_PER_DEG_LON], dim=1)


# ---- hyperparameters (everything you might tune lives here) --------------------------------------
@dataclass
class Cfg:
    # image side
    backbone: str = "vit_b_16"            # "vit_b_16" | "vit_l_16" | "tiny" (smoke tests only)
    pretrained_backbone: bool = True      # True only at training time; model.py must use False (no downloads)
    freeze_backbone: bool = True
    unfreeze_last_n: int = 0              # unfreeze the last N transformer blocks (use lr_backbone ~1e-5)
    img_hidden: int = 512
    emb_dim: int = 256                    # shared embedding size (GeoCLIP uses 512; data here is tiny)
    dropout: float = 0.3
    # location side
    wavelengths_m: Tuple[float, ...] = (200.0, 40.0, 8.0)   # coarse -> fine spatial scales
    rff_features: int = 128
    loc_hidden: int = 256
    # loss
    init_temp: float = 0.07
    queue_size: int = 1024
    soft_sigma_m: float = 5.0             # 0 = hard one-hot targets; >0 = Gaussian soft targets over distance
    # inference
    topk: int = 5                         # 1 = pure retrieval; >1 = softmax-weighted average of top-k gallery points
    pred_sharpness: float = 1.0


def build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    from torchvision.models import vision_transformer as vt

    if name == "tiny":
        m = vt.VisionTransformer(image_size=224, patch_size=32, num_layers=2, num_heads=4,
                                 hidden_dim=64, mlp_dim=128)
        dim = 64
    elif name == "vit_b_16":
        m = vt.vit_b_16(weights=vt.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = 768
    elif name == "vit_l_16":
        m = vt.vit_l_16(weights=vt.ViT_L_16_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = 1024
    else:
        raise ValueError(f"unknown backbone {name}")
    m.heads = nn.Identity()  # forward() now returns the CLS embedding
    return m, dim


class RFFBlock(nn.Module):
    """sin/cos features of (x, y) metres at one spatial scale, then an MLP."""

    def __init__(self, wavelength_m: float, n_features: int, hidden: int, out_dim: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(2, n_features, generator=g) / wavelength_m)  # cycles / metre
        self.mlp = nn.Sequential(nn.Linear(2 * n_features, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        proj = 2 * math.pi * xy @ self.B
        return self.mlp(torch.cat([proj.sin(), proj.cos()], dim=-1))


class LocationEncoder(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.blocks = nn.ModuleList(
            RFFBlock(w, cfg.rff_features, cfg.loc_hidden, cfg.emb_dim, seed=i)
            for i, w in enumerate(cfg.wavelengths_m)
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return F.normalize(sum(b(xy) for b in self.blocks), dim=-1)


class GeoCLIPCampus(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone, feat_dim = build_backbone(cfg.backbone, cfg.pretrained_backbone)
        self._set_trainable()
        self.img_head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, cfg.img_hidden), nn.GELU(), nn.Linear(cfg.img_hidden, cfg.emb_dim),
        )
        self.loc_enc = LocationEncoder(cfg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg.init_temp)))
        self.register_buffer("gallery_xy", torch.zeros(GALLERY_SIZE, 2))
        self.register_buffer("queue_xy", torch.zeros(max(cfg.queue_size, 1), 2), persistent=False)
        self.queue_n = 0

    # -- freezing -------------------------------------------------------------------------------
    def _set_trainable(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        if not self.cfg.freeze_backbone or self.cfg.unfreeze_last_n > 0:
            n = self.cfg.unfreeze_last_n if self.cfg.freeze_backbone else len(self.backbone.encoder.layers)
            for blk in list(self.backbone.encoder.layers)[-n:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.encoder.ln.parameters():
                p.requires_grad = True

    @property
    def backbone_trainable(self) -> bool:
        return any(p.requires_grad for p in self.backbone.parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # ViT has no BatchNorm and dropout 0: keep it deterministic
        return self

    # -- encoders -------------------------------------------------------------------------------
    def backbone_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(self.backbone_trainable and torch.is_grad_enabled()):
            return self.backbone(images)

    def embed_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img_head(feats), dim=-1)

    def embed_images(self, images: torch.Tensor) -> torch.Tensor:
        return self.embed_from_features(self.backbone_features(images))

    def embed_locations(self, xy: torch.Tensor) -> torch.Tensor:
        return self.loc_enc(xy)

    # -- training -------------------------------------------------------------------------------
    def contrastive_loss(self, img_emb: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Image -> GPS cross-entropy over (batch GPS + queued GPS). GPS in the queue is re-encoded each step."""
        cand = xy if self.queue_n == 0 else torch.cat([xy, self.queue_xy[: self.queue_n]], dim=0)
        loc_emb = self.embed_locations(cand)
        logits = self.logit_scale.exp().clamp(max=100.0) * img_emb @ loc_emb.T
        logp = F.log_softmax(logits, dim=1)
        if self.cfg.soft_sigma_m > 0:
            d2 = torch.cdist(xy, cand).pow(2)
            target = F.softmax(-d2 / (2 * self.cfg.soft_sigma_m ** 2), dim=1)
            return -(target * logp).sum(1).mean()
        return F.nll_loss(logp, torch.arange(xy.shape[0], device=xy.device))

    @torch.no_grad()
    def enqueue(self, xy: torch.Tensor) -> None:
        q = self.cfg.queue_size
        if q == 0:
            return
        xy = xy.detach()[-q:]
        n = xy.shape[0]
        keep = min(self.queue_n, q - n)
        if keep > 0:
            self.queue_xy[n:n + keep] = self.queue_xy[:keep].clone()
        self.queue_xy[:n] = xy
        self.queue_n = n + keep

    # -- gallery + inference ----------------------------------------------------------------------
    @torch.no_grad()
    def set_gallery(self, xy: torch.Tensor) -> None:
        """Store gallery points as a FIXED-size buffer (subsample or repeat to GALLERY_SIZE)."""
        xy = xy.float().cpu()
        n = xy.shape[0]
        if n >= GALLERY_SIZE:
            idx = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:GALLERY_SIZE]
        else:
            idx = torch.arange(GALLERY_SIZE) % n
        self.gallery_xy.copy_(xy[idx].to(self.gallery_xy.device))

    @torch.no_grad()
    def predict_xy_from_emb(self, img_emb: torch.Tensor) -> torch.Tensor:
        g = self.embed_locations(self.gallery_xy)
        sim = self.logit_scale.exp().clamp(max=100.0) * img_emb @ g.T
        top = sim.topk(min(self.cfg.topk, g.shape[0]), dim=1)
        w = F.softmax(top.values * self.cfg.pred_sharpness, dim=1)
        return (w.unsqueeze(-1) * self.gallery_xy[top.indices]).sum(1)

    @torch.no_grad()
    def predict_latlon(self, images: torch.Tensor) -> torch.Tensor:
        return xy_to_latlon(self.predict_xy_from_emb(self.embed_images(images)).cpu())


# ---- submission wrapper (this is what a final model.py would look like) --------------------------
# IMPORTANT: FINAL_CFG must equal the Cfg used for training, or shapes will not match and the
# evaluator will silently skip those tensors. Paste the final values here as constants.
FINAL_CFG = Cfg(pretrained_backbone=False)


class Model(nn.Module):
    def __init__(self, weights_path: Any = None, device: Any = None, *args, **kwargs) -> None:
        super().__init__()
        self.model = GeoCLIPCampus(Cfg(**{**FINAL_CFG.__dict__, "pretrained_backbone": False}))

    def eval(self):
        return super().eval()

    def predict(self, batch: Iterable[Any]) -> List[Any]:
        x = torch.stack([torch.as_tensor(s) for s in batch]).float()
        with torch.no_grad():
            return self.model.predict_latlon(x).tolist()


def get_model() -> Model:
    return Model()