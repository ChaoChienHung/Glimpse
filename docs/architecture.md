# Glimpse Architecture

Glimpse organizes **Embedding Privacy** experiments by input modality (`face-inversion/`, reserved `text-inversion/`), keeping datasets, checkpoints, and reconstructed image caches strictly outside Git.

## Repository Layout

```text
Glimpse/
├── face-inversion/          # Modality 1: Face embedding inversion (ArcFace + CelebA)
│   ├── recover_mrp.py       # Pseudo-inverse recovery attack on MRP projections
│   ├── train.py             # Inversion generator training
│   ├── reconstruct.py       # Embedding -> image reconstruction
│   ├── evaluation.py        # ASR evaluation (threshold 1.1007) + distance plots
│   ├── FID_process_img.py   # Format images for pytorch-fid
│   ├── results/             # Tracked summary plots & distances.npy per scheme
│   ├── scripts/             # SoC Slurm & per-scheme shell helpers
│   ├── src/                 # Generator network, dataset, perceptual/SSIM/ID losses
│   ├── arcface_pytorch/     # ArcFace backbone (weights .pth gitignored)
│   ├── tests/               # Lightweight CPU unit tests
│   ├── Experiment-log.md    # Chronological SoC run ledger
│   └── README.md            # Module setup & commands
├── text-inversion/          # Modality 2 (Reserved): Text / RAG embedding inversion
├── docs/                    # Architecture spec & documentation index
├── AGENTS.md                # Agent rules & repo-wide invariants
├── HANDOFF.md               # Latest snapshot & next steps
├── INSIGHT.md               # Empirical facts & hypotheses
├── TODO.md                  # Backlog
├── REVIEW.md                # Review queue
└── README.md                # Project entry point
```

## Evaluation Protocol (`face-inversion/`)

- **Attack Success Rate (ASR)**: Measures how often the reconstructed face matches the target identity under ArcFace distance threshold `1.1007`. Higher ASR means higher privacy leakage (stronger attack / weaker protection).
- **FID (`pytorch-fid`)**: Measures perceptual similarity and realism of reconstructed faces against originals. Lower FID indicates more realistic reconstructions.

## Artifact & Git Exclusion Policy

- Large local artifacts (`data/`, `training_files/`, `fid/`, `soc_output/`, `img_id_map.csv`, `*.pth`, `*.pdf`) stay on disk for local GPU/cluster reproduction and are excluded by `.gitignore`.
- Only source code, documentation, lightweight unit tests, and compact evaluation summaries (`face-inversion/results/*/test/{distances.npy,plot.png}`) are tracked in Git.
