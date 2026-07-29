# Research: Face Similarity Service

## 1. Face Detection + Recognition Model

- **Decision**: insightface `buffalo_l` (SCRFD + ArcFace R100)
- **Rationale**: Single package provides detection, 5-point landmark
  alignment, and 512-d embedding. State-of-the-art accuracy in open-source.
  ONNX runtime, CPU-compatible. ~330 MB weights.
- **Alternatives**: dlib (slower, lower accuracy), deepface (wrapper,
  adds complexity), facenet-pytorch (PyTorch dependency, GPU required).

## 2. Embedding Extraction Pipeline

- **Decision**: 5-point similarity transform → 112x112 crop → ArcFace
  R100 → flip TTA → L2-normalized 512-d vector
- **Rationale**: Alignment is critical for accuracy. Skipping alignment
  costs several accuracy points regardless of backbone. Flip TTA gives
  ~0.5–1% accuracy improvement at minimal inference cost.
- **Alternatives**: No alignment (worse accuracy), no TTA (slightly
  faster but less accurate).

## 3. Quality Gate

- **Decision**: 5-criteria sequential gate: face size, detection
  confidence, Laplacian blur variance, yaw ratio, composite quality score
- **Rationale**: Reject bad inputs early before expensive embedding
  extraction. Prevents garbage-in-garbage-out. Each threshold has a
  config constant in config.py.
- **Alternatives**: Single threshold (less granular), no quality gate
  (silent failures).

## 4. Vector Search Strategy

- **Decision**: NumPy dot product brute-force. No ANN library.
- **Rationale**: Up to 100K faces, brute-force matrix multiply is <20ms.
  ANN libraries add deployment complexity, serialization issues, and
  tuning burden. Not worth it at this scale.
- **Alternatives**: FAISS (faster at 1M+, overkill here), hnswlib
  (faster but adds dependency).

## 5. Score Normalisation (AS-norm)

- **Decision**: Adaptive score normalisation using held-out cohort
- **Rationale**: 1:1 threshold does not transfer to 1:N. AS-norm
  flattens score distribution differences between "generic" and
  "distinctive" faces, making threshold less sensitive to gallery size.
- **Alternatives**: No normalisation (threshold breaks as gallery grows),
  S-norm only (less effective), adaptive threshold (complex).

## 6. Calibration Approach

- **Decision**: Platt scaling via scikit-learn LogisticRegression
- **Rationale**: Converts cosine scores to well-calibrated probabilities
  (0-1). Users can interpret output as "confidence." Standard approach
  for face recognition calibration.
- **Alternatives**: Isotonic regression (more flexible but overfits with
  small data), temperature scaling (needs held-out validation set).

## 7. Database

- **Decision**: SQLite with raw `sqlite3` module, no ORM
- **Rationale**: Single-file, zero-config, sufficient for single-server
  deployment. Embeddings stored as float32 binary blobs.
- **Alternatives**: PostgreSQL (overkill for embedded), SQLAlchemy
  (unnecessary abstraction).

## 8. Deployment

- **Decision**: Docker + docker-compose, CPU-only
- **Rationale**: Containerised deployment with persistent volume for
  model weights. Health check, non-root user.
- **Alternatives**: Bare metal, Kubernetes (overkill).

## 9. GPU Support (RTX 4060)

- **Decision**: NOT used. CPU-only per spec constraints.
- **Rationale**: ONNX Runtime CPU execution is fast enough for
  synchronous request processing. GPU adds CUDA dependency, increases
  Docker image size, and complicates deployment. Can be added as an
  optional optimisation later.
- **Alternatives**: CUDAExecutionProvider (faster inference, but banned
  by spec Section 14.7).
