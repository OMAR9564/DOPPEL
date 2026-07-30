# Architecture

## Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `config.py` | All constants, no magic numbers |
| `quality.py` | 5-criteria quality gate |
| `engine.py` | Insightface singleton, decode, extract face |
| `database.py` | SQLite connection, schema, init |
| `gallery.py` | GalleryIndex in-memory matrix + metadata |
| `scoring.py` | Cosine, Platt, verify, identify |
| `schemas.py` | Pydantic request/response models |
| `main.py` | FastAPI app, 7 endpoints, lifespan |

## Data Flow

```
Client → multipart POST → main.py → engine.extract_face()
                                         ↓
                                   quality.check_quality_gate()
                                         ↓
                                   FaceAnalysis → embedding
                                         ↓
                                   scoring.verify() or .identify()
                                         ↓
                                   JSON response
```

## GalleryIndex Memory Model

```
matrix:       (N, 512) float32   ≈ 2MB per 1000 faces
face_ids:     (N,) int64         ≈ 8KB per 1000 faces
identity_ids: (N,) int64         ≈ 8KB per 1000 faces
identity_meta: dict[int, dict]   ≈ negligible
cohort_mu/sd: (N,) float32       ≈ 4KB per 1000 faces
```

Total ~2MB for 1000 faces, ~200MB for 100K faces.

## Rebuild Cost

GalleryIndex is rebuilt on every write (enroll, delete). DB query + NumPy stack takes ~50ms per rebuild regardless of size.

## AS-norm

Without cohort file: gallery self-sampling. With cohort: external reference. Falls back to raw cosine if cohort too small.
