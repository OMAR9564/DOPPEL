# Implementation Plan: Face Similarity Service

**Branch**: `001-face-similarity-service` | **Date**: 2026-07-29 | **Spec**: specs/001-face-similarity-service/spec.md

**Input**: Feature specification from `/specs/001-face-similarity-service/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command; its definition describes the execution workflow.

## Summary

Face similarity HTTP service with two modes: 1:1 verification (same
person?) and 1:N identification (who is this?). Insightface ArcFace
embeddings, AS-norm scoring, quality gate, Platt calibration. 7 REST
endpoints, SQLite storage, NumPy brute-force vector search.

## Technical Context

**Language/Version**: Python 3.11

**Primary Dependencies**: insightface (buffalo_l), onnxruntime, FastAPI,
Uvicorn, numpy, opencv-python-headless, scikit-learn, pytest, httpx,
ruff, mypy, pre-commit

**Storage**: SQLite (single file via `sqlite3` module, no ORM). Embeddings
as float32 binary blobs.

**Testing**: pytest with FastAPI TestClient, coverage via pytest-cov

**Target Platform**: Linux (Ubuntu 22.04+), Docker container

**Project Type**: web-service (JSON API)

**Performance Goals**: <5s per request (including model inference),
<20ms vector search up to 100K faces. Single-process, synchronous.

**Constraints**: CPU only (no GPU/CUDA). No FAISS/hnswlib. Max image
10 MB. Max top_k 50. No authentication, no frontend, no async workers.

**Scale/Scope**: Up to 100K faces per gallery, single gallery default.
Single-instance deployment.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Accuracy-First Engineering**: Eval scripts required. No
  unmeasured claims. Plan includes calibrate + evaluate scripts. ✅
- **II. Quality Gate Discipline**: Every face passes quality gate
  before scoring. 5-criteria check. Rejected with machine-readable codes. ✅
- **III. Symmetry Constraint**: Same `extract_face` for enroll/verify/
  identify. Flip TTA mandatory. ✅
- **IV. Calibration Over Constants**: Defaults in config.py only.
  Calibration scripts provided. Fallback mode without calibration. ✅
- **V. Honest Decisions**: Three-state output (MATCH/AMBIGUOUS/NO_MATCH).
  AMBIGUOUS never forced. ✅

No violations. Complexity tracking not needed.

## Project Structure

### Documentation (this feature)

```text
specs/001-face-similarity-service/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output (/speckit.plan command)
├── data-model.md        # Phase 1 output (/speckit.plan command)
├── quickstart.md        # Phase 1 output (/speckit.plan command)
├── contracts/           # Phase 1 output (/speckit.plan command)
└── tasks.md             # Phase 2 output (/speckit.tasks command)
```

### Source Code (repository root)

```text
doppel/                  # Python package (was `app/`)
├── __init__.py
├── config.py            # All constants, no magic numbers elsewhere
├── engine.py            # Model loading, decode_image, extract_face
├── quality.py           # Quality gate (blur, pose, size, det score)
├── database.py          # SQLite schema + connection
├── gallery.py           # GalleryIndex (in-memory, rebuilt on write)
├── scoring.py           # cosine, platt, verify, identify
├── schemas.py           # Pydantic request/response models
└── main.py              # FastAPI app, 7 endpoints, lifespan

scripts/
├── build_cohort.py      # AS-norm reference vectors
├── calibrate.py         # Platt scaling + threshold calibration
└── evaluate.py          # Accuracy measurement (TAR@FAR, FNIR@FPIR)

tests/
├── __init__.py
├── conftest.py          # Test fixtures (skip if photos absent)
├── test_engine.py       # 6 tests
├── test_scoring.py      # 6 tests
└── test_api.py          # 7 tests

data/
└── .gitkeep             # Runtime data: faces.db, cohort.npy, calibration.json
```

**Structure Decision**: Single project (Option 1 adapted). Python package
`doppel/` at root. Tests at `tests/`. Scripts at `scripts/`. Data at
`data/`. No sub-projects or monorepo structure needed.

## Complexity Tracking

> N/A — No constitution violations to justify.

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| — | — | — |
