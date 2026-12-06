# Image2GPS — frozen CLIP + GeoCLIP-style head

```
image(224²) → frozen CLIP ViT-B/16 → standardise → head(LN→Drop→512→ReLU→512, L2)  ─┐ cosine sim ─ softmax over fixed GPS gallery (2048 pts)
GPS gallery → multi-scale random-Fourier-feature location encoder (L2) ─────────────┘            └→ mode-seeking weighted mean → [lat, lon]
```
Loss = symmetric in-batch InfoNCE (near-duplicate positions masked) + image→gallery cross-entropy with distance-smoothed targets (τ = 25 m).
Only the head / location encoder / temperature train (on cached CLIP features, minutes on a laptop CPU).

## 0. Files
| file | what |
|---|---|
| `model.py` | pure-PyTorch CLIP ViT (open_clip-compatible key names) + head + location encoder + `predict()` |
| `preprocess.py` | `prepare_data(csv)` → uint8 `(N,3,224,224)`, float64 `(N,2)` |
| `train.py` | caches features, trains head, tunes averaging radius, exports `model.pt` |
| `eval_project_a.py` | the course's local evaluator (unchanged) |
| `tools/` | `selftest.sh` smoke test, ViT-vs-open_clip equivalence check, head unit test, synthetic data maker |

## 1. Get the Drive images onto your Mac (do ONE of A / B)
Train from a **local copy**; reading 2,000 files through Drive's streaming mount is slow and flaky.

**A. Google Drive for desktop (easiest)**
1. `brew install --cask google-drive` (or download from google.com/drive/download), open it, sign in.
2. In Finder: Google Drive → *My Drive* → right-click your image folder → **Offline access → Available offline** (wait for the sync to finish).
3. Copy it out of the cloud mount (path is `~/Library/CloudStorage/GoogleDrive-<you@email>/My Drive/...`):
   ```bash
   mkdir -p ~/img2gps_data
   rsync -a --info=progress2 "$HOME/Library/CloudStorage/GoogleDrive-YOU@EMAIL/My Drive/<your folder>/" ~/img2gps_data/
   ```
   If macOS says "Operation not permitted", give your terminal app access in System Settings → Privacy & Security → Full Disk Access (or Files and Folders), then restart the terminal.

**B. rclone (scriptable, no Finder syncing)**
```bash
brew install rclone
rclone config          # n → name: gdrive → Storage: drive → scope 1 (full) or 2 (read-only) → accept defaults → browser login
rclone lsd gdrive:     # sanity check
rclone copy "gdrive:<your folder>" ~/img2gps_data --progress --transfers 8
```
(For a folder someone shared with you, add `--drive-shared-with-me`.)

(The Google Drive MCP connector in Claude is fine for browsing/finding files, but not for bulk-copying thousands of images.)

Check: `ls ~/img2gps_data | head` and that the CSV's image-path column is relative to the CSV (or absolute). `preprocess.py` also falls back to finding files by name under the CSV's folder.

## 2. Python environment (Mac)
```bash
cd ~/img2gps                       # this folder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # Apple Silicon: the default torch wheel includes MPS support
bash tools/selftest.sh            # ~1 min; must end with an avg_distance_m number
```
## 3. Run it with Claude Code
```bash
cd ~/img2gps && claude
```
`CLAUDE.md` already tells Claude Code the grader's rules. A good first prompt: *"Run the selftest, then train on ~/img2gps_data/<csv> and report val error vs the kNN baseline."*

## 4. Train → evaluate → submit
```bash
# (a) hold out 15% to see if it works. First run downloads CLIP weights (~350 MB) and caches features (~minutes on M-series).
python train.py --csv ~/img2gps_data/<train>.csv --out runs/v1
python eval_project_a.py --model model.py --preprocess preprocess.py --weights runs/v1/model.pt --csv runs/v1/val_split.csv

# (b) harder honest check: hold out whole 60 m blocks (unseen places)
python train.py --csv ... --out runs/block --split-mode block

# (c) final fit on ALL images (use the epoch count that worked in (a))
python train.py --csv ... --out runs/final --val-frac 0
```
Submit `model.py`, `preprocess.py`, `runs/final/model.pt` to the Hugging Face leaderboard (Group ID + alias).
Escalation ideas, in order: `BACKBONE="vit_b16_laion"` or `"vit_l14"` (≈5× slower on CPU, 615 MB) → more epochs / `--tau-m` 15–40 →
unfreeze the last 2 ViT blocks at lr 1e-5 (needs image-level training, not yet implemented) → ensemble two backbones.

## 5. Things to verify (I could not test these offline)
- Real CLIP accuracy: the sandbox could not download pretrained weights, so only the architecture (matches open_clip to 1e-6), the plumbing and the head were tested.
- Ask on Ed whether pretrained CLIP weights are allowed, and whether the leaderboard has CPU-time / file-size limits.
- Your report needs the dataset on Hugging Face, the code (zip/GitHub), the 5-page report and the video demo (Gradescope).
