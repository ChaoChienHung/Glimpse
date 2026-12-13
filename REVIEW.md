# REVIEW

Completed work awaiting owner review. Remove items once accepted; add follow-up work to [TODO.md](TODO.md).

## Awaiting review

- [ ] **Initial `Glimpse` repository layout, documentation & Git exclusions**
  - **Delivered:**
    - Organized `face-inversion/` pipeline code, preserved unique shell/python helpers in `face-inversion/scripts/`, and kept compact `results/` summaries tracked.
    - Configured `.gitignore` to keep ~18 GB of local datasets, checkpoints, FID caches, Slurm outputs, and PDFs out of Git while keeping them intact locally on disk.
    - Added Kuriyo-style documentation ([README.md](README.md), [AGENTS.md](AGENTS.md), [INSIGHT.md](INSIGHT.md), [HANDOFF.md](HANDOFF.md), [TODO.md](TODO.md), [docs/](docs/), [face-inversion/Experiment-log.md](face-inversion/Experiment-log.md), [face-inversion/README.md](face-inversion/README.md), and [text-inversion/README.md](text-inversion/README.md)).
    - Added CPU unit test [face-inversion/tests/test_recover_mrp.py](face-inversion/tests/test_recover_mrp.py).
  - **Evidence:** `python3 -m py_compile face-inversion/recover_mrp.py` and `python3 -m unittest discover -s face-inversion/tests -v` pass; `git diff --cached --stat` confirms zero large artifacts or PDFs staged.
  - **Review focus:**
    - Confirm whether to keep or clean up the ~18 GB local `data/` / `training_files/` / `fid/` directories on disk.
