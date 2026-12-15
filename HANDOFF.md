# Handoff

Updated: 2026-12-15. Branch: `main`.

## Snapshot

- **Docs restructured (2026-12-15, uncommitted)**: replaced the wiki-style `docs/index.md` with `docs/README.md` (Find by task, Feature navigation, classification); moved `docs/architecture.md` → `docs/specs/architecture-spec.md`; added `docs/rules/documentation-rules.md` and `docs/workflows/documentation-sync-workflow.md`; `AGENTS.md` now uses the fixed-entry Documentation & Skills section (Subsystem Map rows moved to `docs/README.md`). `face-inversion/tests` pass.
- **Repository initialized**: Organized `face-inversion/` with consolidated helper scripts in `face-inversion/scripts/` and pushed `main` to `https://github.com/ChaoChienHung/Glimpse.git`.
- **Strict Git hygiene applied**: Added `.gitignore` excluding `data/`, `training_files/`, `fid/`, `soc_output/`, `img_id_map.csv`, `*.pth`, and `*.pdf` (all local datasets/weights remain intact on disk locally).
- **Kuriyo-style structure created**: Added root `README.md` (with *Glimpse* name origin), `AGENTS.md`, `INSIGHT.md`, `TODO.md`, `REVIEW.md`, `docs/`, `face-inversion/Experiment-log.md`, `face-inversion/README.md`, and reserved `text-inversion/`.
- **CPU test added**: `face-inversion/tests/test_recover_mrp.py` verifies `recover_mrp.py`'s pseudo-inverse recovery math and `(512, 1, 1)` output shape on CPU.

## Immediate Next Steps

1. When ready to expand beyond face embeddings, start a Vec2Text / RAG embedding inversion pilot inside `text-inversion/`.
2. Optionally refactor `recover_mrp.py` to expose an importable function and extract `results/summary.json` (see `TODO.md`).
