# Glimpse — Research Insights

Cross-modality observations, verified facts, limitations, and open hypotheses on **Embedding Privacy**. Detailed run logs for the face modality live in [face-inversion/Experiment-log.md](face-inversion/Experiment-log.md).

---

## Facts

### Face Embedding Inversion (`face-inversion/`)
- **Unprotected embeddings leak identity strongly**: Reconstructing CelebA faces directly from unprotected 512-d ArcFace embeddings reaches **ASR 0.959** (threshold `1.1007`) and **FID 57.61**.
- **Linear random projection (`mrp`) hides structure only if $R$ is unknown**: Without recovering the projection, naive inversion drops to **ASR 0.025** / **FID 82.86**.
- **Pseudo-inverse attack breaks `mrp` when $R$ is exposed**: Applying $x' = \sqrt{n}\,R^+ y$ (implemented in [recover_mrp.py](face-inversion/recover_mrp.py), $n=128, m=512$) restores **ASR 0.551** and **FID 64.97**—recovering over half of the unprotected attack success rate despite 4x dimensionality compression.
- **Non-linear protection (`l2fe`) resists direct inversion better**: Under the same generator architecture and evaluation threshold, `l2fe` keeps **ASR 0.059** and **FID 94.91**.

---

## Limitations

- **White-box matrix assumption in `mrp_recovered`**: The `0.551` ASR attack assumes the attacker obtains the stored projection matrix $R$ alongside $y$ (e.g., from a compromised template store).
- **Single modality evaluated so far**: Only ArcFace/CelebA face inversion has completed experiments; text/RAG embeddings (`text-inversion/`) remain reserved.
- **Single-seed point estimates**: Each of the four SoC conditions (`unprotected`, `mrp`, `mrp_recovered`, `l2fe`) reflects one training/evaluation run without multi-seed variance bounds.

---

## Hypotheses

- **H1 — Null-space regularization vs. visual fidelity**: Because $R^+$ only recovers the $n$-dimensional row-space projection of $x$ ($m - n = 384$ dimensions lie in $\ker(R)$), a generator trained with a perceptual/FaceID loss bridges the missing null-space components, which explains why `mrp_recovered` jumps from `0.025` to `0.551` ASR rather than failing completely. *Status: Supported by `mrp` vs. `mrp_recovered` comparison.*
- **H2 — Linear projections in Vector DBs share the same weakness**: Applying reversible or linear dimensionality reduction (e.g., PCA/JL random projection with known projection matrix) to RAG text embeddings will exhibit a similar privacy collapse under pseudo-inverse pre-recovery before Vec2Text inversion. *Status: Open (planned for `text-inversion/`).*
- **H3 — Non-linear / quantization-noise hybrid defense**: Combining non-linear transforms (like `l2fe`) with calibrated noise or low-bit quantization can bound reconstruction ASR near random chance while preserving downstream retrieval recall. *Status: Open.*
