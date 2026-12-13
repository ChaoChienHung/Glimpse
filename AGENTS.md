# AGENTS

Root instructions and **repo-wide non-regression invariants** for **Glimpse** (Embedding Privacy & Representation Inversion research). Keep this file concise (`< 150 lines`); see [docs/index.md](docs/index.md) for navigation.

## Commands

Run lightweight CPU checks from the repository root:

```bash
python3 -m py_compile face-inversion/recover_mrp.py
python3 -m unittest discover -s face-inversion/tests -v
```

Full GPU training/evaluation commands for `face-inversion/` are documented in [face-inversion/README.md](face-inversion/README.md).

## Boundaries

### Always

- Read `HANDOFF.md` and `git status --short` before acting; distinguish CPU unit checks from full CelebA GPU runs.
- Keep `face-inversion/tests/` runnable on CPU with only `numpy` + Python stdlib (no CelebA images or ArcFace `.pth` weights required).
- Keep all datasets, model weights, reconstructed images, and PDFs out of Git.

### Ask first

- Installing heavy ML dependencies (`bob`, `torch`, `pytorch-fid`), downloading CelebA/ArcFace weights, deleting local `data/`/`training_files/` caches, submitting Slurm jobs, or pushing to remote repositories.

### Never

- Commit `face-inversion/data/`, `face-inversion/training_files/`, `face-inversion/fid/`, `face-inversion/soc_output/`, `face-inversion/img_id_map.csv`, `*.pth`/`*.pt`, or `*.pdf` files.
- Mutate historical `results/*/test/{distances.npy,plot.png}` or rewrite logged metrics in `face-inversion/Experiment-log.md`.

## Subsystem Map

| Subsystem | Scope | Entry / Docs |
| --- | --- | --- |
| Face Inversion (`face-inversion/`) | ArcFace + CelebA template protection & inversion | [face-inversion/README.md](face-inversion/README.md), [face-inversion/Experiment-log.md](face-inversion/Experiment-log.md) |
| Text Inversion (`text-inversion/`) | Reserved for Text / RAG embedding inversion | [text-inversion/README.md](text-inversion/README.md) |
| Docs (`docs/`) | Architecture spec & documentation index | [docs/index.md](docs/index.md), [docs/architecture.md](docs/architecture.md) |

## Repo-Wide Non-Regression Invariants

- **Strict Git hygiene**: Tracked repository size must remain lightweight (code, docs, unit tests, and compact `results/` summaries only).
- **MRP recovery contract**: `face-inversion/recover_mrp.py` preserves original embedding output shape `(512, 1, 1)` (`(m, 1, 1)`) for downstream `train.py` / `reconstruct.py` compatibility.
- **Provenance separation**: Logged SoC ASR/FID numbers in `Experiment-log.md` link directly to `results/` plots and preserve exact job IDs.
