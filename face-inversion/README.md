# Face Inversion (`face-inversion/`)

Audits privacy leakage of biometric face embeddings (**ArcFace**, CelebA) across protection schemes (`unprotected`, `mrp`, `mrp_recovered`, `l2fe`) by training an inversion generator and measuring **ASR** (`@1.1007`) and **FID**.

## Setup

```bash
conda create -n glimpse-face python=3.12
conda activate glimpse-face
pip install -r face-inversion/requirements.txt
```

Place the local CelebA embeddings/images under `face-inversion/data/` and ArcFace weights at `face-inversion/arcface_pytorch/data/deepface_arcface_pytorch_weights.pth` (both are gitignored).

## Commands

Run from `face-inversion/`:

```bash
# 1. Recover MRP embeddings via pseudo-inverse (x' = sqrt(n) * R^+ y)
python recover_mrp.py --data_dir ./data --device cpu

# 2. Train inversion generator (see train.sh and scripts/train_*.sh)
bash train.sh

# 3. Reconstruct faces from test embeddings (see reconstruct.sh)
bash reconstruct.sh

# 4. Evaluate ASR and FID
bash evaluation.sh
bash FID.sh
```

CPU unit tests (from repo root, no dataset or GPU needed):

```bash
python3 -m unittest discover -s face-inversion/tests -v
```

## Layout

- `recover_mrp.py`: Pseudo-inverse recovery attack on MRP-protected embeddings (`y || R.flatten()`).
- `train.py`, `model.py`, `reconstruct.py`, `evaluation.py`, `FID_process_img.py`, `transformers.py`: Inversion training, reconstruction, ASR, and FID pipeline.
- `src/`: PyTorch generator architecture (`Network.py`), dataset (`Dataset.py`), and perceptual/SSIM/FaceID losses (`src/loss/`).
- `scripts/`: Per-scheme Slurm/shell helpers (`train_*.sh`, `evaluate.sh`, `fid.sh`, `reconstruct_gpu.sh`, `images.py`).
- `results/`: Tracked ASR distance arrays (`distances.npy`) and distribution plots (`plot.png`).
- `tests/`: CPU unit tests for `recover_mrp.py`.
- `Experiment-log.md`: Recorded SoC job IDs, ASR, and FID numbers.
