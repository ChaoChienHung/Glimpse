# Documentation rules

- Read the affected documents and their surrounding context before changing them. Keep each fact or requirement in one authoritative location and link to it elsewhere.
- Place documents by purpose and binding strength using [docs/README.md](../README.md); keep its Find by task and Feature navigation current when responsibilities or entry points change.
- Modality notes stay next to their code (`face-inversion/README.md`, `text-inversion/README.md`); route them from `docs/README.md` instead of copying them into `docs/`.
- Run facts live in `face-inversion/Experiment-log.md`; cross-modality findings and hypotheses live in `INSIGHT.md`. Docs link to them rather than restating numbers.
- Use headings and lists where they improve scanning; record decisions and their rationale in prose.
- When renaming or moving a document, update every link to it. Follow [documentation-sync-workflow.md](../workflows/documentation-sync-workflow.md) after changes.
- File names are kebab-case with a category suffix: `specs/` → `-spec.md`, `rules/` → `-rules.md`, `workflows/` → `-workflow.md`, `guide/` → `-guide.md`, `templates/` → `-templates.md`, `design/` → `-design.md`; `tech/` and `miscellaneous/` take no suffix.
