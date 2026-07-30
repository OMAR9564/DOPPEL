# DOPPEL

[![CI](https://github.com/byanof/DOPPEL/actions/workflows/ci.yml/badge.svg)](https://github.com/byanof/DOPPEL/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)

Face similarity HTTP service: 1:1 verification (same person?) and 1:N identification (who is this?).

## What It Does

- **Verify** — two photos, answer "same person?"
- **Identify** — one photo, find match in enrolled gallery
- **Enroll** — register people with photos
- **Manage** — list, delete identities
- **Calibrate** — tune thresholds on your data

## What It Doesn't Do

- No face generation, clustering, or training
- No authentication, frontend, or async workers
- No GPU support (CPU-only)
- No base64 image input (multipart only)

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn doppel.main:app --host 0.0.0.0 --port 8000 --reload
```

See [docs/API.md](docs/API.md) for endpoint reference.

## How It Works

1. Image upload → quality gate (blur, pose, size, confidence)
2. Insightface ArcFace → 512-d embedding
3. Cosine similarity + AS-norm scoring
4. Three-state decision: MATCH / AMBIGUOUS / NO_MATCH

## Design Notes

- **No ANN library**: brute-force NumPy dot product (<20ms at 100K faces)
- **SQLite**: embeddings as BLOBs, GalleryIndex rebuilt on write
- **Quality gate**: 5 criteria, machine-readable rejection codes
- **Symmetry constraint**: same extraction path for enroll/verify/identify
- **Calibration**: Platt scaling via LogisticRegression, defaults in config

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status |
| POST | `/v1/embed` | Face quality check |
| POST | `/v1/verify` | 1:1 verification |
| POST | `/v1/identify` | 1:N identification |
| POST | `/v1/enroll` | Register person |
| GET | `/v1/identities` | List identities |
| DELETE | `/v1/identities/{id}` | Delete identity |

Full reference at [docs/API.md](docs/API.md).

## Calibration

```bash
python scripts/build_cohort.py --input-dir cohort_images/ --output data/cohort.npy
python scripts/calibrate.py --input-dir labeled/ --output data/calibration.json
```

## Evaluation

```bash
python scripts/evaluate.py --input-dir labeled/ --calibration data/calibration.json
```

## Limitations

- Up to 100K faces per gallery
- CPU-only inference (~2-5s per request)
- Single-process, synchronous
- No distributed or replication support
- No built-in consent management or encryption

## Development

```bash
make install      # install dependencies
make lint         # ruff check
make format       # ruff format
make typecheck    # mypy
make test         # pytest with coverage
make check        # lint + typecheck + test
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
