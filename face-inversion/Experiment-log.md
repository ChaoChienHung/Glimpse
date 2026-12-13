# Face Inversion — Experiment Log

Chronological log of face embedding reconstruction experiments on **CelebA** using **ArcFace** (`m=512`) embeddings, recorded from SoC GPU cluster runs. All evaluations measure Attack Success Rate (**ASR**) at ArcFace distance threshold `1.1007` and **FID** via `pytorch-fid`.

---

## SoC Evaluation Summary (2025-11-22 ~ 2025-11-23)

- **Expectation (retroactive)**: `unprotected` establishes the upper bound on privacy leakage; `mrp` should degrade naive inversion; recovering $x' = \sqrt{n}\,R^+ y$ (`mrp_recovered`) should restore significant identity leakage; `l2fe` should yield the strongest protection.

| Scheme | SoC Job IDs (`train` / `reconstruct` / `eval` / `fid`) | ASR (`@1.1007`) | FID | Plot / Artifact |
|---|---|---:|---:|---|
| `unprotected` | `289851` / `289921` / `289922` / `289926` | **0.959** | **57.61** | [distances & plot](results/unprotected/test/plot.png) |
| `mrp` | `289883` / `289938` / `289939` / `289940` | 0.025 | 82.86 | [distances & plot](results/mrp/test/plot.png) |
| `mrp_recovered` | `289898` (recover), `289903` / `289931` / `289932` / `289936` | 0.551 | 64.97 | [distances & plot](results/mrp_recovered/test/plot.png) |
| `l2fe` | `289937` / `289959` / `289960` / `289961` | 0.059 | 94.91 | [distances & plot](results/l2fe/test/plot.png) |

*Note:* Raw Slurm logs (`soc_output/`) and large image/embedding caches (`data/`, `training_files/`, `fid/`) are retained locally on disk and excluded from Git via `.gitignore`.
