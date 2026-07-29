# Quickstart Validation Guide: Face Similarity Service

## Prerequisites

- Python 3.11
- Internet connection (first run downloads model weights ~330 MB)
- Test face images (JPEG/PNG) — at least 3 different people, 2 photos each

## Setup

```bash
# Virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Or with Make
make install
```

## Start Service

```bash
# Development mode with auto-reload
make run
# Or: uvicorn doppel.main:app --host 0.0.0.0 --port 8000 --reload

# Docker
docker compose up --build
```

## Validation Scenarios

### 1. Health Check

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

**Expected**: HTTP 200, `status: "ok"`, model and gallery info present.

### 2. Face Quality Check

```bash
curl -s -X POST -F image=@photo.jpg http://localhost:8000/v1/embed | python -m json.tool
```

**Expected**: HTTP 200, quality metadata returned. No embedding in response.
**With blurry/invalid image**: HTTP 422, machine-readable reason code.

### 3. Enroll Person

```bash
curl -s -X POST \
  -F "image=@person_a_1.jpg" \
  -F "external_id=user_001" \
  -F "display_name=Alice" \
  http://localhost:8000/v1/enroll | python -m json.tool
```

**Expected**: HTTP 201, `"ok": true`, `identity_id` and `face_id` returned.

### 4. Enroll Second Face (same person)

```bash
curl -s -X POST \
  -F "image=@person_a_2.jpg" \
  -F "external_id=user_001" \
  http://localhost:8000/v1/enroll | python -m json.tool
```

**Expected**: HTTP 201, same `identity_id`, `total_faces_for_identity: 2`.
No duplicate identity created.

### 5. Enroll More People

Repeat enrollment for at least 2 more people (e.g., `user_002`, `user_003`).

### 6. List Gallery

```bash
curl -s http://localhost:8000/v1/identities | python -m json.tool
```

**Expected**: HTTP 200, `count` matches number of enrolled people.

### 7. 1:1 Verify — Same Person

```bash
curl -s -X POST \
  -F "image_a=@person_a_1.jpg" \
  -F "image_b=@person_a_2.jpg" \
  http://localhost:8000/v1/verify | python -m json.tool
```

**Expected**: HTTP 200, `match: true`, `score` > `threshold`.

### 8. 1:1 Verify — Different People

```bash
curl -s -X POST \
  -F "image_a=@person_a_1.jpg" \
  -F "image_b=@person_b_1.jpg" \
  http://localhost:8000/v1/verify | python -m json.tool
```

**Expected**: HTTP 200, `match: false`, `score` < `threshold`.

### 9. 1:N Identify — Known Person

```bash
curl -s -X POST \
  -F "image=@person_a_1.jpg" \
  http://localhost:8000/v1/identify | python -m json.tool
```

**Expected**: HTTP 200, `decision: "MATCH"`, `candidates[0].external_id`
matches enrolled value.

### 10. 1:N Identify — Unknown Person

Use a photo of someone NOT in the gallery.

**Expected**: HTTP 200, `decision: "NO_MATCH"`, empty or low-score
candidates.

### 11. Delete Identity

```bash
curl -s -X DELETE http://localhost:8000/v1/identities/user_001 | python -m json.tool
```

**Expected**: HTTP 200, `deleted_faces` > 0.

### 12. Verify Deletion

Re-run identify for deleted person.

**Expected**: `decision: "NO_MATCH"`.

## Calibration (Optional, for Production)

```bash
# Build cohort reference set
python scripts/build_cohort.py --input-dir cohort_images/ --output data/cohort.npy

# Calibrate thresholds on labeled data
python scripts/calibrate.py --input-dir labeled/ --output data/calibration.json

# Restart service to pick up calibration files
```

## Run Tests

```bash
# All tests
make test

# With coverage
pytest --cov=doppel --cov-report=term
```

**Note**: Tests requiring face photos skip gracefully if `tests/fixtures/`
is empty. No test failures on first run.

## Run Quality Checks

```bash
make check   # lint + typecheck + test
```
