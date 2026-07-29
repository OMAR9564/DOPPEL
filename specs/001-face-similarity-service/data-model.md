# Data Model: Face Similarity Service

## Entities

### Identity

A person registered in the gallery.

| Field | Type | Constraints |
|-------|------|------------|
| `id` | INTEGER | PK, autoincrement |
| `gallery` | TEXT | NOT NULL, default `"default"` |
| `external_id` | TEXT | NOT NULL, unique per gallery |
| `display_name` | TEXT | Nullable |
| `created_at` | TEXT | ISO 8601 UTC |

**Relationships**:
- Has many `Face` records (cascade delete)
- Belongs to one `Gallery` (logical grouping via `gallery` field)

**Unique constraint**: `(gallery, external_id)`

### Face

A single face enrollment for an identity.

| Field | Type | Constraints |
|-------|------|------------|
| `id` | INTEGER | PK, autoincrement |
| `identity_id` | INTEGER | NOT NULL, FK → identities(id) ON DELETE CASCADE |
| `embedding` | BLOB | NOT NULL, 2048 bytes (512 × float32) |
| `quality` | REAL | NOT NULL, 0–1 range |
| `created_at` | TEXT | ISO 8601 UTC |

**Relationships**:
- Belongs to one `Identity`

### GalleryIndex (in-memory)

Not persisted. Rebuilt from DB on every write.

| Field | Type | Shape | Description |
|-------|------|-------|-------------|
| `matrix` | np.ndarray | (N, 512) float32 | L2-normalized embedding matrix |
| `face_ids` | np.ndarray | (N,) int64 | Face ID per row |
| `identity_ids` | np.ndarray | (N,) int64 | Identity ID per row |
| `identity_meta` | dict | — | `{identity_id: {external_id, display_name}}` |
| `cohort_mu` | np.ndarray | (N,) float32 | AS-norm cohort mean |
| `cohort_sd` | np.ndarray | (N,) float32 | AS-norm cohort std dev |
| `gallery` | str | — | Gallery name |

### CalibrationConfig

Loaded from `calibration.json` at startup.

| Field | Type | Source |
|-------|------|--------|
| `platt_a` | float | Platt scaling coefficient |
| `platt_b` | float | Platt scaling intercept |
| `verify_threshold` | float | Cosine threshold for 1:1 |
| `identify_asnorm_threshold` | float | AS-norm threshold for 1:N |
| `target_far` | float | Target false acceptance rate |
| `achieved_tar` | float | Achieved true acceptance rate |
| `n_positive_pairs` | int | Calibration dataset stats |
| `n_negative_pairs` | int | Calibration dataset stats |
| `n_identities` | int | Calibration dataset stats |

## Validation Rules

- `embedding`: Must be exactly 2048 bytes (512 × float32). Must be
  L2-normalized (norm ≈ 1.0, tolerance 1e-5).
- `quality`: Range [0.0, 1.0]. Calculated by quality gate.
- `det_score`: Range [0.0, 1.0].
- `image_bytes`: Max 10 MB.
- `top_k`: Integer, range [1, 50].
- `external_id`: Non-empty string. No length limit enforced.
- `gallery`: Non-empty string. Default `"default"`.

## State Transitions

- **Face enrollment**: INSERT → `rebuild()` → GalleryIndex updated
- **Identity delete**: DELETE CASCADE → `rebuild()` → GalleryIndex updated
- **Server start**: DB schema created → model loaded → cohort loaded →
  calibration loaded → GalleryIndex rebuilt → serving

No other state transitions. The system is stateless between requests
(except in-memory GalleryIndex).
