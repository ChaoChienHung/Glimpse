# TODO

Task tracking for **Glimpse**.

## Task rules

- A task may be a broad direction with optional sub-items nested two spaces under it (`  - [ ]`). Put acceptance on the parent when the sub-items are steps toward it, or on each sub-item when they ship separately.
- Check a parent only after every sub-item is checked or removed; `python3 tools/check_docs.py` flags a checked item with an unchecked sub-item.

## Agent-ready

### `face-inversion/`
- [ ] Refactor `recover_mrp.py` to expose a pure importable `recover_embedding(vector, n=128, m=512)` function and CLI `main()` guard so tests and downstream scripts can import it without triggering top-level `argparse`.
- [ ] Extract a compact `results/summary.json` from the four `results/*/test/distances.npy` arrays (mean, median, std, ASR `@1.1007`) for reproducible table rendering.

### `text-inversion/`
- [ ] Create a minimal synthetic/CPU baseline evaluating how scalar quantization or Gaussian DP noise degrades cosine-retrieval recall vs. linear inversion error on 384-d sentence embeddings.

## Owner-led

- [ ] Audit wrapper scripts (`model.py`, `reconstruct.py`, `evaluation.py`) and consider refactoring into a standalone package before publishing as a public benchmark.
- [ ] Decide whether to keep local `face-inversion/{data,training_files,fid}` (~18 GB) on disk for future experiments or archive/prune them to reclaim storage.

## Ideas

- [ ] **RAG Vector-DB Privacy Audit (`text-inversion/`)**: Reproduce a Vec2Text-style inversion attack on domain chunks and measure how PCA/MRP compression + DP noise affect RAG retrieval recall vs. token leakage (`INSIGHT.md` H2–H3).
- [ ] **Hybrid Non-linear + Noise Defense**: Benchmark `l2fe`-style non-linear projections combined with quantization against stronger adaptive inversion attackers.
