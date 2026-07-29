<!--
Sync Impact Report

Version change: (template) → 0.1.0
Initial constitution — all sections new.
No modified or removed sections.

Templates requiring updates:
- .specify/templates/plan-template.md: ✅ No changes needed (Constitution Check section remains generic)
- .specify/templates/spec-template.md: ✅ No changes needed
- .specify/templates/tasks-template.md: ✅ No changes needed

Follow-up TODOs: None
-->

# Doppel Constitution

## Core Principles

### I. Accuracy-First Engineering

Every scoring, threshold, or preprocessing change MUST include
measured before/after eval output. No unmeasured accuracy claims.
Evaluation follows locked protocols: TAR@FAR, EER for verification;
Rank-1 + FNIR@FPIR for identification. PRs affecting accuracy MUST
attach `make eval` output in the description. Accuracy measurement
without a described protocol is invalid.

### II. Quality Gate Discipline

Every face MUST pass the quality gate before scoring. Blurry, too-small,
low-confidence, or extreme-pose faces are rejected at the API layer with
a machine-readable reason code. Quality gate is non-negotiable — never
produce an unreliable embedding silently. The gate checks five criteria
in order: face size, detection confidence, blur, head pose, composite
quality.

### III. Symmetry Constraint (NON-NEGOTIABLE)

Enrollment, verification, and identification MUST use the identical
`extract_face` function. No asymmetric preprocessing. Flip test-time
augmentation is mandatory for all three paths. Any divergence between
paths is a breach of correctness.

### IV. Calibration Over Constants

Default thresholds in `config.py` are placeholders — they exist so the
service starts. Production deployment REQUIRES dataset-specific
calibration (cohort build + Platt scaling). Zero magic numbers outside
`config.py`. Any hard-coded constant in any other file is a violation.

### V. Honest Decisions

The system MUST produce three-state output: MATCH, AMBIGUOUS, NO_MATCH.
AMBIGUOUS MUST never be forced into MATCH. Low-quality inputs are
rejected before scoring rather than silently degrading. The system is
designed to say "I don't know" — that is more valuable than a false
match.

## Technology Stack

| Layer | Choice | Constraint |
|-------|--------|-----------|
| Language | Python 3.11 | MUST match CI matrix (3.11, 3.12) |
| Face model | insightface `buffalo_l` | No alternatives (dlib, deepface, facenet-pytorch banned) |
| Runtime | ONNX Runtime (CPU) | GPU/CUDA banned |
| Web framework | FastAPI + Uvicorn | No alternative frameworks |
| Database | SQLite via `sqlite3` | No ORM, no Alembic |
| Vector search | NumPy dot product | FAISS/hnswlib/Annoy banned |
| Image processing | OpenCV (`opencv-python-headless`) | — |
| Calibration | scikit-learn `LogisticRegression` | — |
| Testing | pytest + httpx (TestClient) | — |
| Linting | Ruff | No other linters |
| Type checking | mypy | Strict mode for `doppel/` |
| Pre-commit | ruff, trailing-whitespace, etc. | Defined in `.pre-commit-config.yaml` |
| Container | Docker + docker-compose | `models` volume for weights |
| CI | GitHub Actions | lint + test (3.11, 3.12), cache insightface models |

## Development Workflow

### Commit Convention

Conventional Commits MANDATORY:
```
<type>(<scope>): <summary>
```
Types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`.
Scopes (optional): `engine`, `scoring`, `gallery`, `api`, `quality`,
`scripts`, `deps`. Summary: English, lowercase, imperative, ≤72 chars,
no period.

### Branch Rules

- Default branch: `main` — always green.
- Direct push to `main` BLOCKED. All changes via PR.
- Branch naming: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`,
  `chore/<topic>`.
- Merge strategy: Squash and merge only.
- PR requires: 1 approval, CI green (lint + test 3.11 + test 3.12),
  up-to-date branch.

### Quality Gates

Before every push:
- `make check` MUST pass (ruff lint + ruff format check + mypy + pytest).
- Pre-commit hooks MUST pass.
- No face images, model weights, `.db` files, or `calibration.json` in
  commits.

### Accuracy Gate

PRs affecting scoring, thresholds, or preprocessing:
- MUST include `make eval` before/after output in PR description.
- "No accuracy impact" claim requires justification.
- Accuracy measurement without protocol description is invalid.

## Governance

This constitution supersedes all other practices. Amendments require:
1. A PR documenting the proposed change and rationale.
2. Migration plan for existing code that conflicts with the change.
3. Version bump per semantic versioning:
   - MAJOR: Backward-incompatible principle removal or redefinition.
   - MINOR: New principle or materially expanded guidance.
   - PATCH: Clarifications, typo fixes, non-semantic refinements.
4. Compliance check in every PR review against current principles.

**Version**: 0.1.0 | **Ratified**: 2026-07-29 | **Last Amended**: 2026-07-29
