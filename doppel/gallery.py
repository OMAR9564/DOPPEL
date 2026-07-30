import threading

import numpy as np

from doppel.config import (
    ASNORM_COHORT_MIN,
    ASNORM_COHORT_SIZE,
    COHORT_PATH,
    EMBEDDING_DIM,
)
from doppel.database import get_db


class GalleryIndex:
    def __init__(self, gallery: str = "default"):
        self.gallery = gallery
        self.matrix: np.ndarray = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.face_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self.identity_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self.identity_meta: dict[int, dict] = {}
        self.cohort_mu: np.ndarray = np.empty(0, dtype=np.float32)
        self.cohort_sd: np.ndarray = np.empty(0, dtype=np.float32)
        self._lock = threading.RLock()

    def rebuild(self):
        with self._lock:
            with get_db() as conn:
                rows = conn.execute(
                    """
                    SELECT f.id AS face_id, f.identity_id, f.embedding,
                           i.external_id, i.display_name
                    FROM faces f
                    JOIN identities i ON f.identity_id = i.id
                    WHERE i.gallery = ?
                    ORDER BY f.id
                    """,
                    (self.gallery,),
                ).fetchall()

            n = len(rows)
            if n == 0:
                self.matrix = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
                self.face_ids = np.empty(0, dtype=np.int64)
                self.identity_ids = np.empty(0, dtype=np.int64)
                self.identity_meta = {}
                self.cohort_mu = np.empty(0, dtype=np.float32)
                self.cohort_sd = np.empty(0, dtype=np.float32)
                return

            matrix = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
            face_ids = np.empty(n, dtype=np.int64)
            identity_ids = np.empty(n, dtype=np.int64)
            identity_meta: dict[int, dict] = {}

            for i, row in enumerate(rows):
                embedding = np.frombuffer(row["embedding"], dtype=np.float32)
                matrix[i] = embedding
                face_ids[i] = row["face_id"]
                identity_ids[i] = row["identity_id"]
                identity_meta[row["identity_id"]] = {
                    "external_id": row["external_id"],
                    "display_name": row["display_name"],
                }

            self.matrix = matrix
            self.face_ids = face_ids
            self.identity_ids = identity_ids
            self.identity_meta = identity_meta
            self._recompute_cohort_stats()

    def _recompute_cohort_stats(self):
        n = self.matrix.shape[0]
        if n < ASNORM_COHORT_MIN:
            self.cohort_mu = np.empty(0, dtype=np.float32)
            self.cohort_sd = np.empty(0, dtype=np.float32)
            return

        # Load or compute cohort statistics
        try:
            cohort = np.load(COHORT_PATH)
            if cohort.shape[0] < ASNORM_COHORT_MIN:
                raise ValueError("cohort too small")
        except (FileNotFoundError, ValueError):
            # Sample from gallery as fallback
            sample_size = min(ASNORM_COHORT_SIZE, n)
            indices = np.random.choice(n, sample_size, replace=False)
            cohort = self.matrix[indices]

        sims = self.matrix @ cohort.T
        self.cohort_mu = np.mean(sims, axis=1).astype(np.float32)
        self.cohort_sd = np.std(sims, axis=1).astype(np.float32)
        self.cohort_sd = np.where(self.cohort_sd < 1e-6, 1.0, self.cohort_sd)

    def add_identity(self, identity_id: int, external_id: str, display_name: str | None):
        with self._lock:
            self.identity_meta[identity_id] = {
                "external_id": external_id,
                "display_name": display_name,
            }

    def add_face(self, face_id: int, identity_id: int, embedding: np.ndarray):
        with self._lock:
            self.matrix = np.vstack([self.matrix, embedding.reshape(1, -1)])
            self.face_ids = np.append(self.face_ids, face_id)
            self.identity_ids = np.append(self.identity_ids, identity_id)

    def delete_identity(self, identity_id: int):
        with self._lock:
            mask = self.identity_ids != identity_id
            self.matrix = self.matrix[mask]
            self.face_ids = self.face_ids[mask]
            self.identity_ids = self.identity_ids[mask]
            self.identity_meta.pop(identity_id, None)

    def size(self) -> int:
        with self._lock:
            return self.matrix.shape[0]
