# Glimpse

**Glimpse** is an **Embedding Privacy** research repository studying how much original, private information can be reconstructed from compressed or protected neural representations.

The name comes from the idea of **「一葉知秋」/ catching a glimpse of the whole from a tiny fragment**: even when raw images or documents are replaced by dense vectors or randomized projections, catching a single *glimpse* of those representations can be enough to reconstruct the underlying identity or secret.

> **Scope**: A multi-modality Embedding Privacy workspace starting with `face-inversion/` (ArcFace + CelebA biometric template protection & inversion audit) and reserving `text-inversion/` for text/RAG embedding leakage experiments.

---

## Results Snapshot (`face-inversion/`, ArcFace + CelebA Test Set)

Attack Success Rate (**ASR**, ArcFace distance threshold `1.1007`; higher = stronger privacy leakage) and **FID** (lower = closer perceptual realism to original faces):

| Protection / Attack Scheme | ASR | FID | Privacy Interpretation | Plot |
|---|---:|---:|---|---|
| `unprotected` (raw ArcFace 512-d) | **0.959** | **57.61** | Baseline leakage: identity is almost fully recoverable | [plot](face-inversion/results/unprotected/test/plot.png) |
| `mrp` (naive inversion on projected vector) | 0.025 | 82.86 | Naive attacker without projection recovery fails | [plot](face-inversion/results/mrp/test/plot.png) |
| `mrp_recovered` (pseudo-inverse $x' = \sqrt{n}\,R^+ y$) | **0.551** | **64.97** | Knowing $R$ breaks MRP: recovers >55% ASR via [recover_mrp.py](face-inversion/recover_mrp.py) | [plot](face-inversion/results/mrp_recovered/test/plot.png) |
| `l2fe` (non-linear / L2FE template protection) | 0.059 | 94.91 | Strongest protection against direct inversion here | [plot](face-inversion/results/l2fe/test/plot.png) |

---

## Quick Start

```bash
# Run CPU unit tests for MRP pseudo-inverse recovery (no dataset or GPU required)
python3 -m unittest discover -s face-inversion/tests -v

# Syntax check on core recovery script
python3 -m py_compile face-inversion/recover_mrp.py
```

For full GPU training, reconstruction, ASR, and FID evaluation on CelebA, see [face-inversion/README.md](face-inversion/README.md).

---

## 簡介與命名由來（中文）

**Glimpse（一瞥、窺見）** 靈感來自成語 **「一葉知秋／窺一斑而知全豹」**：在深度學習與 RAG 系統裡，大家常以為把原始人臉或機密文件轉成 embedding 向量、甚至加上降維與隨機投影後就安全了；但只要從向量空間裡「瞥見」一絲殘留資訊，攻擊者就可能反推出原始面貌或機密內容。

本 repository 定位為 **Embedding Privacy（向量隱私攻防）** 的實驗與審計工作區，目錄與文件規範參考 Kuriyo：
- **[face-inversion/](face-inversion/README.md)**：人臉模板保護與反演攻擊審計（ArcFace / CelebA：`unprotected`、`mrp`、`mrp_recovered` 偽逆還原、`l2fe`）。
- **[text-inversion/](text-inversion/README.md)**：預留給文字／RAG Vector DB 的 embedding 反演實驗（如 Vec2Text 與 DP/quantization tradeoff）。

---

## Repository Map & Documentation

```text
Glimpse/
├── face-inversion/          # Face embedding inversion code, scripts, results & unit tests
├── text-inversion/          # Reserved for Text / RAG embedding inversion experiments
├── docs/                    # Docs index (README.md), specs/, rules/, workflows/
├── AGENTS.md                # Agent conventions & strict artifact exclusion rules
├── HANDOFF.md               # Latest snapshot & next steps
├── INSIGHT.md               # Empirical facts, limitations & hypotheses
├── TODO.md                  # Backlog (Agent-ready, Owner-led, Ideas)
├── REVIEW.md                # Completed work awaiting review
└── README.md                # Project entry point
```

### Documentation ownership

This is the only full map of which file owns what; other files link here in one line. How `docs/` is classified and which document to read for a task live in [docs/README.md](docs/README.md).

- [AGENTS.md](AGENTS.md) — Commands, boundaries, and Git exclusion rules
- [HANDOFF.md](HANDOFF.md) — Migration status and next steps
- [INSIGHT.md](INSIGHT.md) — Cross-modality privacy insights and hypotheses
- [face-inversion/Experiment-log.md](face-inversion/Experiment-log.md) — Chronological record of SoC runs & metrics
- [docs/README.md](docs/README.md) — Docs classification and task/modality routing; [docs/specs/architecture-spec.md](docs/specs/architecture-spec.md) for modality layout and metrics
