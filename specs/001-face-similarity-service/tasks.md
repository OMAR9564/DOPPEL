---

description: "Implementation tasks for face similarity service"
---

# Tasks: Face Similarity Service

**Input**: Design documents from `specs/001-face-similarity-service/`

**Prerequisites**: plan.md, spec.md, data-model.md, contracts/api.md, research.md, quickstart.md

**Tests**: Tests are included per FACE-SIMILARITY-SPEC.md Section 13.

**Organization**: Tasks grouped by user story for independent implementation.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: User story (US1-US5)
- Includes exact file paths

## Path Conventions

- Package root: `doppel/`
- Scripts: `scripts/`
- Tests: `tests/`
- Data: `data/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization, config files, CI/CD, containers

- [X] T001 Create directory structure: `doppel/`, `scripts/`, `tests/`,
      `data/`, `docs/`, `examples/`, `.github/workflows/`,
      `.github/ISSUE_TEMPLATE/`
- [X] T002 [P] Create `requirements.txt` with pinned versions (fastapi,
      uvicorn, insightface, onnxruntime, opencv-python-headless, numpy,
      scikit-learn, pytest, httpx, ruff, mypy, pre-commit, pytest-cov)
- [X] T003 [P] Create `.gitignore` (Python + OS patterns,
      `data/*.db` `data/*.npy` `data/*.json` `tests/fixtures/`)
- [X] T004 [P] Create `pyproject.toml` with project metadata, ruff config,
      mypy config, pytest config
- [X] T005 [P] Create `.editorconfig` (UTF-8, LF, indent 4/2)
- [X] T006 [P] Create `.pre-commit-config.yaml` (ruff, trailing-whitespace,
      end-of-file-fixer, check-yaml, check-added-large-files,
      check-merge-conflict, detect-private-key)
- [X] T007 [P] Create `Makefile` (install, dev, lint, format, typecheck,
      test, check, run, cohort, calibrate, eval, clean)
- [X] T008 [P] Create `Dockerfile` (python:3.11-slim, apt deps, pip
      install, non-root user, healthcheck)
- [X] T009 [P] Create `docker-compose.yml` (service + models volume)
- [X] T010 [P] Create `.dockerignore`
- [X] T011 [P] Create `.github/workflows/ci.yml` (lint + test 3.11/3.12,
      cache insightface models)
- [X] T012 [P] Create `.github/dependabot.yml` (pip + github-actions,
      monthly)
- [X] T013 [P] Create `.github/PULL_REQUEST_TEMPLATE.md`
- [X] T014 [P] Create `.github/ISSUE_TEMPLATE/bug_report.yml`
- [X] T015 [P] Create `.github/ISSUE_TEMPLATE/feature_request.yml`
- [X] T016 [P] Create `.github/ISSUE_TEMPLATE/config.yml`
- [X] T017 [P] Create `LICENSE` (Apache 2.0, full text)
- [X] T018 [P] Create `data/.gitkeep`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core modules that ALL user stories depend on

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T019 Create `doppel/__init__.py` (empty)
- [X] T020 Create `doppel/config.py` — all constants (model paths, quality
      thresholds, decision thresholds, AS-norm params, API limits,
      calibration fallbacks)
- [X] T021 Create `doppel/quality.py` — 4 functions:
      `compute_yaw_ratio(kps)`, `compute_blur_variance(aligned_bgr)`,
      `compute_quality(...)`, `check_quality_gate(...)` returning
      `(bool, reason)`
- [X] T022 Create `doppel/engine.py` — singleton model loader
      (`get_models()` with double-checked locking), `decode_image()`,
      `extract_face()` with flip TTA, quality gate call
- [X] T023 Create `doppel/database.py` — SQLite schema (`identities`,
      `faces` tables + indexes), connection factory. Embedding stored as
      `float32.tobytes()` BLOB
- [X] T024 Create `doppel/gallery.py` — `GalleryIndex` class with
      `matrix`, `face_ids`, `identity_ids`, `identity_meta`,
      `cohort_mu/sd`. Methods: `rebuild()`, `_recompute_cohort_stats()`,
      `add_identity()`, `add_face()`, `delete_identity()`, `size()`.
      Thread-safe with RLock
- [X] T025 Create `doppel/scoring.py` — `cosine()`, `platt_probability()`,
      `verify()`, `identify()` with AS-norm, per-identity max pooling,
      three-state decision (MATCH/AMBIGUOUS/NO_MATCH)

**Checkpoint**: At this point all core engine modules exist. Tests can
verify quality, engine, database, and scoring in isolation.

---

## Phase 3: User Story 1 — Face Verification 1:1 (Priority: P1) 🎯 MVP

**Goal**: Upload two photos, get match/no-match decision with score

**Independent Test**: Two photos of same person → `match: true`.
Two photos of different people → `match: false`. Low-quality photo →
HTTP 422.

### Tests for User Story 1

- [X] T026 [P] [US1] Write `tests/test_engine.py` — 6 tests:
      `test_decode_valid_image`, `test_decode_invalid_bytes`,
      `test_yaw_ratio_frontal`, `test_yaw_ratio_profile`,
      `test_embedding_is_normalized`, `test_same_image_scores_one`
- [X] T027 [P] [US1] Write `tests/test_scoring.py` — verify-part: 3 tests:
      `test_cosine_identical`, `test_cosine_orthogonal`,
      `test_platt_monotonic`

### Implementation for User Story 1

- [X] T028 [US1] Create `doppel/schemas.py` — Pydantic models for
      `/v1/embed` and `/v1/verify` request/response. Unified error schema
      (`{"ok": false, "reason": ..., "detail": ...}`)
- [X] T029 [US1] Create `doppel/main.py` — FastAPI app with lifespan
      (DB init, model preload, cohort/calibration load, GalleryIndex
      rebuild). Add `/v1/embed` and `/v1/verify` endpoints. Register
      `GALLERIES` dict for gallery management
- [X] T030 [P] [US1] Write `tests/test_api.py` — verify-part: 3 tests:
      `test_health`, `test_verify_same_person`,
      `test_verify_different_person`. Write `tests/conftest.py` with
      TestClient fixture
- [X] T031 [US1] Write `tests/conftest.py` — pytest fixtures:
      TestClient, sample image paths (skip if fixtures absent)

**Checkpoint**: At this point, User Story 1 works independently.
`make check` passes. Server starts and `/v1/verify` works.

---

## Phase 4: User Story 2 — Face Identification 1:N (Priority: P1)

**Goal**: Upload a photo, find matching person in gallery

**Independent Test**: Enrolled person → `MATCH` with correct
`external_id`. Unknown person → `NO_MATCH`. Close top-1/top-2 →
`AMBIGUOUS`.

### Tests for User Story 2

- [X] T032 [P] [US2] Write `tests/test_scoring.py` — identify-part:
       3 tests: `test_identify_empty_gallery`,
       `test_identify_ambiguous`, `test_asnorm_without_cohort`

### Implementation for User Story 2

- [X] T033 [US2] Add identify request/response schemas to
       `doppel/schemas.py`
- [X] T034 [US2] Add `/v1/identify` endpoint to `doppel/main.py`
- [X] T035 [P] [US2] Write `tests/test_api.py` — identify-part:
       `test_enroll_then_identify`, `test_identify_unknown_person`

**Checkpoint**: Both 1:1 and 1:N modes functional. System answers both
core questions.

---

## Phase 5: User Story 3 — Face Enrollment (Priority: P2)

**Goal**: Register people in gallery with photo + external_id

**Independent Test**: Enroll a person → HTTP 201, identity_id returned.
Re-enroll same external_id → adds face, no duplicate. Bad photo → 422.

### Implementation for User Story 3

- [X] T036 [P] [US3] Add enroll request/response schemas to
       `doppel/schemas.py`
- [X] T037 [US3] Add `/v1/enroll` endpoint to `doppel/main.py` (HTTP 201
       on success, idempotent on external_id)
- [X] T038 [P] [US3] Write `tests/test_api.py` — enroll test

**Checkpoint**: Full enrollment flow working. Gallery grows with each
enroll.

---

## Phase 6: User Story 4 — Gallery Management (Priority: P2)

**Goal**: List identities, delete identities, health check

**Independent Test**: List enrolled identities → count matches. Delete →
identity gone. Health endpoint returns system status.

### Implementation for User Story 4

- [X] T039 [P] [US4] Add identity list and delete schemas to
       `doppel/schemas.py`
- [X] T040 [US4] Add `DELETE /v1/identities/{external_id}` and
       `GET /v1/identities` to `doppel/main.py`
- [X] T041 [P] [US4] Write `tests/test_api.py` — delete:
       `test_delete_identity`

**Checkpoint**: Full CRUD. Gallery manageable via API.

---

## Phase 7: User Story 5 — Accuracy Calibration (Priority: P3)

**Goal**: Operator calibrates thresholds on own data

**Independent Test**: `build_cohort.py --help` works. `calibrate.py`
produces valid JSON. `evaluate.py` prints metrics.

### Implementation for User Story 5

- [X] T042 [P] [US5] Create `scripts/build_cohort.py` — scan dir for
      images, extract embeddings, save as `cohort.npy`. Progress every
      100 images. Min 500 images warning
- [X] T043 [P] [US5] Create `scripts/calibrate.py` — generate positive
      (same person) + negative (different) pairs, Platt scaling via
      LogisticRegression, threshold at target FAR, output
      `calibration.json`. Seed 42
- [X] T044 [P] [US5] Create `scripts/evaluate.py` — TAR@FAR for verify
      mode, Rank-1 + FNIR@FPIR for identify mode (open-set protocol).
      Seed 42

**Checkpoint**: Production calibration pipeline complete. Default
thresholds replaceable.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, examples, meta-files

- [X] T045 [P] Create `README.md` per DOPPEL-GITHUB-SPEC Section 6: 13
      sections (title+badges, what/doesnt, demo, quickstart, how-it-works,
      design-notes, api-ref, calibration, evaluation, limitations,
      development, license)
- [X] T046 [P] Create `docs/ARCHITECTURE.md` — module responsibilities,
      data flow, GalleryIndex memory model, rebuild cost
- [X] T047 [P] Create `docs/EVALUATION.md` — metric definitions (TAR@FAR,
      EER, Rank-1, FNIR@FPIR), open-set protocol, reading eval output
- [X] T048 [P] Create `docs/API.md` — full 7-endpoint reference with
      form fields, responses, error codes table
- [X] T049 [P] Create `examples/curl_examples.sh` — 7 working curl
      commands with comments
- [X] T050 [P] Create `CHANGELOG.md` — Keep a Changelog format,
      v0.1.0 initial release
- [X] T051 [P] Create `SECURITY.md` — vulnerability reporting, scope,
      biometric data handling policy
- [X] T052 [P] Create `CONTRIBUTING.md` — setup, branch naming, commit
      format, PR rules, accuracy gate requirement

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies
- **Foundational (Phase 2)**: Depends on Setup — BLOCKS all stories
- **US1 (Phase 3)**: Depends on Foundational
- **US2 (Phase 4)**: Depends on Foundational + US1 (shares schemas/main)
- **US3 (Phase 5)**: Depends on Foundational + US1 (shares main lifespan)
- **US4 (Phase 6)**: Depends on Foundational + US3 (needs enrolled data)
- **US5 (Phase 7)**: Depends on Foundational (uses engine)
- **Polish (Phase 8)**: Depends on all user stories complete

### User Story Dependencies

- **US1 (P1)**: Can start after Foundational — independent
- **US2 (P1)**: Needs gallery data (US3) for full test but can
  implement in parallel with US3
- **US3 (P2)**: Can start after Foundational — independent
- **US4 (P2)**: Requires US3 (needs identities to manage)
- **US5 (P3)**: After Foundational — independent of other stories

### Within Each User Story

- Tests written before implementation (TDD pattern)
- Schemas before endpoints
- Endpoints before integration tests
- Story complete before moving to next priority

### Parallel Opportunities

- All Setup tasks marked [P] can run in parallel
- All Foundational tasks run sequentially (building-block chain)
- US1 tests marked [P] run in parallel
- US2 and US3 implementation can overlap (different endpoints)
- US5 scripts marked [P] run in parallel
- Polish docs/examples marked [P] run in parallel

---

## Parallel Example: User Story 1

```bash
# Launch all US1 test tasks together:
Task: "Write tests/test_engine.py (6 tests)"
Task: "Write tests/test_scoring.py (verify-part, 3 tests)"

# After tests pass:
Task: "Create doppel/schemas.py"
Task: "Create doppel/main.py"
Task: "Write tests/test_api.py (verify-part)"
Task: "Write tests/conftest.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational
3. Complete Phase 3: User Story 1 (1:1 Verify)
4. **STOP and VALIDATE**: `make check` passes, `/v1/verify` works
5. MVP ready — server starts and answers "same person?"

### Incremental Delivery

1. Setup + Foundational → Core engine ready
2. Add US1 (Verify) → MVP: 1:1 verification
3. Add US3 (Enroll) + US2 (Identify) → 1:N identification
4. Add US4 (Gallery Mgmt) → Full CRUD
5. Add US5 (Calibration) → Production hardening
6. Polish (Docs) → Release-ready

### Parallel Team Strategy

With multiple developers:

1. Setup + Foundational together
2. Once Foundational done:
   - Dev A: US1 (Verify) + US2 (Identify) — API endpoints
   - Dev B: US3 (Enroll) + US4 (Gallery Mgmt) — enrollment + CRUD
   - Dev C: US5 (Calibration) — scripts
3. All integrate into same `main.py` endpoints
