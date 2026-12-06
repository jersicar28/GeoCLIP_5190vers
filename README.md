# Image2GPS: Campus Photo Geolocalization with Frozen CLIP

Predict the GPS coordinates (latitude, longitude) of a photo taken on campus, using a frozen CLIP vision transformer and a lightweight GeoCLIP-style retrieval head.

Built for CIS 5190 (Applied Machine Learning), Project A.

| Setting | Mean error | Median error | Within 25 m |
|---|---|---|---|
| Random 15% holdout | **12.0 m** | 7.6 m | 88% |
| Block holdout (unseen 60 m areas) | **58.8 m** | 50.0 m | 23% |

See [Results](#results) for baselines and an honest discussion of what these numbers mean.

## Approach

```mermaid
flowchart LR
    A[Photo 224x224] --> B[Frozen CLIP ViT-B/16]
    B --> C[Feature standardization]
    C --> D[Image head: LayerNorm, MLP, L2 norm]
    G[Fixed GPS gallery, 2048 points] --> H[Location encoder: multi-scale random Fourier features]
    D --> S[Cosine similarity and softmax]
    H --> S
    S --> P[Mode-seeking weighted mean]
    P --> O[Predicted lat, lon]
```

1. **Frozen backbone.** A CLIP ViT-B/16 (OpenAI weights) turns each photo into a 512-d embedding. It is never trained, so features are computed once and cached. Training the head then takes minutes on a laptop.
2. **Image head.** A small MLP maps the standardized CLIP embedding into a shared 512-d space.
3. **Location encoder.** Coordinates are converted to local meters, then encoded with multi-scale random Fourier features and per-scale MLPs, as in [GeoCLIP](https://arxiv.org/abs/2309.16020).
4. **Training loss.** The sum of two terms:
   - a symmetric in-batch InfoNCE loss, where near-duplicate positions (under 4 m apart) are not treated as negatives;
   - an image-to-gallery cross-entropy with distance-smoothed targets (Gaussian, tau = 25 m), so nearby gallery points count as nearly correct.
5. **Inference.** The image embedding is scored against a fixed gallery of 2,048 GPS points (k-means centers snapped to real training locations). The prediction is the probability-weighted mean of gallery points within a small radius of the top match (radius tuned on validation, 15 m).

### Design notes
- `model.py` is self-contained: it re-implements the CLIP ViT in plain PyTorch with the same parameter names as `open_clip`, so evaluation needs only `torch` and `numpy`. A test confirms outputs match `open_clip` to about 1e-6.
- All weights live in one `model.pt` (about 179 MB, backbone stored in fp16).
- Every saved tensor has a fixed shape. The evaluator only loads tensors whose shapes already match the freshly built model, so nothing is sized by dataset length (hence the fixed-size gallery).
- Input size is fixed at 224 x 224, and image normalization constants are hard-coded in `model.py`.

## Results

Dataset: 1,969 geotagged photos covering an area roughly 200 m across. Dataset link: **[Hugging Face dataset upload in progress]**.

| Method | Random holdout (295 images) | Block holdout (485 images) |
|---|---|---|
| Predict the training-set mean | 71.2 m | 83.0 m |
| kNN-5 on frozen CLIP features | 23.2 m | 63.4 m |
| **This model (mean error)** | **12.0 m** | **58.8 m** |

Numbers are mean haversine distance in meters on held-out images.

**How to read this.**
- The random split is optimistic. Photos taken moments apart from the same spot can land on both sides of the split, so the model partly recognizes places it has effectively seen.
- The block split holds out whole 60 m by 60 m areas and measures generalization to new places. There the model is only modestly better than kNN and not far from guessing the center, so the head mostly improves *retrieval of known places* and gains little beyond them.
- Mean-error-based model selection on the same holdout makes both figures slightly optimistic.
- The final submission model is trained on all 1,969 images, so it has no held-out score of its own.

**Inference speed.** About 34 ms per image on a MacBook Pro CPU.

## Limitations
- The model can only output locations near its training gallery. Photos from areas it never saw will be pulled toward the nearest known spot.
- The training area is small (about 200 m across) and the dataset is modest in size.
- The CLIP backbone is frozen. Fine-tuning the last transformer blocks is untested.
- Only one pretrained backbone was evaluated in full.

## Repository layout

| File | Purpose |
|---|---|
| `model.py` | CLIP ViT, image head, location encoder, `predict()` |
| `preprocess.py` | `prepare_data(csv)` returns uint8 images `(N,3,224,224)` and `[lat, lon]` targets |
| `train.py` | Caches CLIP features, trains the head, tunes the averaging radius, exports `model.pt` |
| `eval_project_a.py` | Local evaluator (course-provided) |
| `tools/` | Smoke test, ViT-vs-`open_clip` equivalence check, head unit test, synthetic data generator |
| `requirements.txt` | Python dependencies |

## Quickstart

```bash
git clone <this repo> && cd img2gps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash tools/selftest.sh      # about 1 minute; ends with an avg_distance_m number
```

### Data format
A CSV with an image-path column (`image_path`, `filepath`, `image`, `path` or `file_name`) and latitude / longitude columns (`Latitude`/`latitude`/`lat` and `Longitude`/`longitude`/`lon`). Image paths are resolved relative to the CSV's folder. Place your data in a local folder (for example `data/`) rather than reading it through a cloud-drive mount.

### Train and evaluate

```bash
CSV="data/train.csv"

# 1) Random 15% holdout: fast sanity check
python train.py --csv "$CSV" --out runs/v1
python eval_project_a.py --model model.py --preprocess preprocess.py \
    --weights runs/v1/model.pt --csv runs/v1/val_split.csv

# 2) Block holdout: generalization to unseen areas
python train.py --csv "$CSV" --out runs/block --split-mode block

# 3) Final model on all data (default averaging radius is 15 m)
python train.py --csv "$CSV" --out runs/final --val-frac 0
```

The first run downloads CLIP weights (about 350 MB) and caches features per output folder. If you change the CSV, add `--force-extract` or use a new `--out` folder. On Apple Silicon, feature extraction uses the GPU (MPS) automatically; add `--device cpu` if you hit a problem.

### Switching backbones
Edit `BACKBONE` in `model.py` (`vit_b16`, `vit_b16_laion`, `vit_l14`, `vit_l14_laion`), delete the cached `feats.pt`, and retrain. ViT-L/14 is about 5 times slower on CPU with a roughly 615 MB checkpoint.

## Ideas for future work
- Collect more photos covering more locations and viewpoints (likely the largest gain).
- Compare `vit_b16_laion` and larger backbones under the block-holdout metric.
- Unfreeze the last two ViT blocks at a small learning rate.
- Augment cached features (flips, crops) and ensemble backbones.

## Acknowledgements
- [GeoCLIP](https://arxiv.org/abs/2309.16020) for the location-encoder and contrastive retrieval idea.
- [OpenCLIP](https://github.com/mlfoundations/open_clip) and OpenAI CLIP for pretrained weights.
- CIS 5190 course staff for the project template and local evaluator.

## License
**[Add a license]**
