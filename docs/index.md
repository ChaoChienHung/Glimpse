# Glimpse — Documentation Index

Glimpse is an **Embedding Privacy** research repository studying how much raw data can be reconstructed from protected or compressed neural representations across modalities.

## Start Here

1. Root [README.md](../README.md) — Overview, name origin, headline results, and quick start
2. Root [AGENTS.md](../AGENTS.md) — Commands, boundaries, and repo-wide invariants
3. Root [HANDOFF.md](../HANDOFF.md) — Current state and next steps
4. [Architecture Spec](architecture.md) — Modality layout, evaluation metrics, and data/weight exclusions

---

## Tracking & Notes

- [INSIGHT.md](../INSIGHT.md) — Cross-modality facts, limitations, and open hypotheses (`H<n>`)
- [face-inversion/Experiment-log.md](../face-inversion/Experiment-log.md) — Chronological record of SoC runs (`unprotected`, `mrp`, `mrp_recovered`, `l2fe`)
- [TODO.md](../TODO.md) — Backlog (`Agent-ready`, `Owner-led`, `Ideas`)
- [REVIEW.md](../REVIEW.md) — Delivered work awaiting owner verification

## Modules

- [face-inversion/](../face-inversion/README.md) — Face embedding inversion & biometric template protection audit (ArcFace / CelebA)
- [text-inversion/](../text-inversion/README.md) — Reserved for text / RAG embedding inversion experiments
