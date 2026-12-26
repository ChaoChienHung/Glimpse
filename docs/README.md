# Docs

This page maps Glimpse's `docs/` by purpose and routes each task to its starting documents. Folder responsibilities and what each root file owns live in the root [README.md](../README.md) (Repository Map & Documentation ownership). This page is not a file-by-file index.

Glimpse is an **Embedding Privacy** research repository studying how much raw data can be reconstructed from protected or compressed neural representations across modalities.

## Related

- [../README.md](../README.md): overview, headline results, quick start, Repository Map, and the full documentation-ownership map.
- [../AGENTS.md](../AGENTS.md): agent commands, boundaries, and repo-wide non-regression invariants.
- `../skills/`: portable task procedures (none yet).

## Find by task

- Before editing project docs: read [rules/documentation-rules.md](rules/documentation-rules.md) and the surrounding context of affected docs.
- After a change that affects behavior, data handling, experiments, workflows, or docs: follow [workflows/documentation-sync-workflow.md](workflows/documentation-sync-workflow.md).
- Before changing a modality: read its starting documents in Feature navigation below plus adjacent code; modality layout, metrics, and data/weight exclusions are in [specs/architecture-spec.md](specs/architecture-spec.md).
- Before planning, running, or reporting an experiment: read [face-inversion/Experiment-log.md](../face-inversion/Experiment-log.md) and [INSIGHT.md](../INSIGHT.md); keep CPU unit checks distinct from full CelebA GPU runs.
- When resuming work: read [HANDOFF.md](../HANDOFF.md); backlog is in [TODO.md](../TODO.md), delivered work awaiting review in [REVIEW.md](../REVIEW.md).

## Feature navigation

| Modality / scope | Main folder | Start here |
| --- | --- | --- |
| Face inversion: ArcFace + CelebA template protection & inversion | `face-inversion/` | [face-inversion/README.md](../face-inversion/README.md) (incl. full GPU commands), [face-inversion/Experiment-log.md](../face-inversion/Experiment-log.md) (`unprotected`, `mrp`, `mrp_recovered`, `l2fe` runs) |
| Text inversion: reserved for text / RAG embedding inversion | `text-inversion/` | [text-inversion/README.md](../text-inversion/README.md) |
| Cross-modality architecture, metrics, artifact exclusions | `docs/` | [specs/architecture-spec.md](specs/architecture-spec.md), [INSIGHT.md](../INSIGHT.md) |

## Classification & placement rules

`docs/` is classified by the question a document answers and whether readers must follow it. Only folders with content exist; add a new one from this table when needed.

| Folder | Answers | Binding | Examples |
| --- | --- | --- | --- |
| `specs/` | How the system works exactly: layout, metrics, data flow | Descriptive; authoritative | [architecture-spec.md](specs/architecture-spec.md) |
| `rules/` | What must not regress; what to check before delivery | Must follow | [documentation-rules.md](rules/documentation-rules.md) |
| `workflows/` | How to do one repo task end to end | Follow step by step | [documentation-sync-workflow.md](workflows/documentation-sync-workflow.md) |
| `guide/` | Judgment: principles, impact, troubleshooting | Apply with judgment | (none yet) |
| `templates/` | Fill-in templates used by this repo | Optional | (none yet) |
| `design/` | Why it is designed this way: rationale and trade-offs | Explanatory | (none yet) |
| `tech/` | What technology is used and how it is implemented now | Describes current state | (none yet) |
| `agents/` | Portable agent guardrails, evals, workflows, provenance | Per file | (none yet) |
| `miscellaneous/` | Reference material that fits nowhere else yet | Not binding | (none yet) |
| `local/` | Private or machine-only notes and drafts | Not binding; ignored by Git, and committed docs never link here | — |

Placement:

- **Modality notes stay with their code**: `face-inversion/` and `text-inversion/` own their READMEs and logs; route them from Feature navigation.
- **Process vs knowledge vs condition**: a fixed order of steps → `workflows/`; judgment and principles → `guide/`; conditions a result must meet → `specs/` or `rules/`.
- **Experiment records**: runs go in `face-inversion/Experiment-log.md` and conclusions in `INSIGHT.md`, not in `docs/`.

## Maintenance

- Update only documents actually affected; do not maintain a file-by-file index.
- Update this page when routes, entry points, or document responsibilities change; update the root README Repository Map only when a folder's responsibility changes.
- File names are kebab-case with a category suffix (see [rules/documentation-rules.md](rules/documentation-rules.md)).
