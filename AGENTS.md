# AGENTS

Root instructions and **repo-wide non-regression invariants** for **Glimpse** (Embedding Privacy & Representation Inversion research). Keep this file concise (`< 150 lines`); see [docs/README.md](docs/README.md) for navigation.

## Related

- `README.md`: terminology, repository map, everyday workflow, and the full documentation-ownership map.
- `docs/`: contracts, procedures, guides, and implementation notes; enter through `docs/README.md`.
- `skills/`: portable task procedures (none yet); check triggers as described in Documentation & Skills below.

## Commands

Run lightweight CPU checks from the repository root:

```bash
python3 -m py_compile face-inversion/recover_mrp.py
python3 -m unittest discover -s face-inversion/tests -v
```

Full GPU training/evaluation commands for `face-inversion/` are documented in [face-inversion/README.md](face-inversion/README.md).

## Boundaries

### Always

- **Enter through the indexes first (unconditional)**: before any non-trivial task, do both steps in Documentation & Skills (`docs/README.md` routes, `skills/` triggers) and read `README.md` (Terminology, Repository Map, Documentation ownership). When resuming work, read `HANDOFF.md` and check `git status --short`. Distinguish CPU unit checks from full CelebA GPU runs.
- Keep `face-inversion/tests/` runnable on CPU with only `numpy` + Python stdlib (no CelebA images or ArcFace `.pth` weights required).
- Keep all datasets, model weights, reconstructed images, and PDFs out of Git.

### Ask first

- Installing heavy ML dependencies (`bob`, `torch`, `pytorch-fid`), downloading CelebA/ArcFace weights, deleting local `data/`/`training_files/` caches, submitting Slurm jobs, or pushing to remote repositories.

### Never

- Commit `face-inversion/data/`, `face-inversion/training_files/`, `face-inversion/fid/`, `face-inversion/soc_output/`, `face-inversion/img_id_map.csv`, `*.pth`/`*.pt`, or `*.pdf` files.
- Mutate historical `results/*/test/{distances.npy,plot.png}` or rewrite logged metrics in `face-inversion/Experiment-log.md`.

## Documentation & Skills

This file holds no task-to-document routes: they live in one place so they can grow without growing this file. No agent loads these folders automatically, so before any non-trivial task:

1. **`docs/`**: read `docs/README.md` and open every document it routes the task to. To add a route, edit `docs/README.md`, not this file.
2. **`skills/`**: this repo has none yet. Once added, list triggers with `grep -H '^description:' skills/*/SKILL.md`; when a description's `Use when ...` matches, read that `SKILL.md` in full and follow it.

Repo-specific procedures go in `docs/workflows/`; portable, self-contained ones go in `skills/` (placement rules in `docs/README.md`). Modality notes live next to their code (`face-inversion/README.md`, `text-inversion/README.md`); run facts in `face-inversion/Experiment-log.md`.

## Repo-Wide Non-Regression Invariants

- **Strict Git hygiene**: Tracked repository size must remain lightweight (code, docs, unit tests, and compact `results/` summaries only).
- **MRP recovery contract**: `face-inversion/recover_mrp.py` preserves original embedding output shape `(512, 1, 1)` (`(m, 1, 1)`) for downstream `train.py` / `reconstruct.py` compatibility.
- **Provenance separation**: Logged SoC ASR/FID numbers in `Experiment-log.md` link directly to `results/` plots and preserve exact job IDs.
