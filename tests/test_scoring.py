import numpy as np
import pytest

from doppel.gallery import GalleryIndex
from doppel.scoring import cosine, identify, platt_probability, verify


class TestCosine:
    def test_cosine_identical(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        assert abs(cosine(emb, emb) - 1.0) < 1e-5

    def test_cosine_orthogonal(self):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        assert abs(cosine(a, b)) < 1e-5


class TestPlatt:
    def test_platt_monotonic(self):
        scores = [-2.0, -1.0, 0.0, 1.0, 2.0]
        probs = [platt_probability(s) for s in scores]
        for i in range(len(probs) - 1):
            assert probs[i] <= probs[i + 1]

    def test_platt_output_range(self):
        for s in [-10.0, -5.0, 0.0, 5.0, 10.0]:
            p = platt_probability(s)
            assert 0.0 <= p <= 1.0


class TestVerify:
    def test_verify_match(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        result = verify(emb, emb, threshold=0.3)
        assert result["match"] is True
        assert 0.0 <= result["score"] <= 1.0
        assert 0.0 <= result["probability"] <= 1.0

    def test_verify_no_match(self):
        a = np.array([1.0] + [0.0] * 511, dtype=np.float32)
        b = np.array([-1.0] + [0.0] * 511, dtype=np.float32)
        result = verify(a, b, threshold=0.5)
        assert result["match"] is False

    def test_verify_threshold_effect(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        low = verify(emb, emb, threshold=0.0)
        high = verify(emb, emb, threshold=0.99)
        assert low["match"] is True
        assert high["match"] is True  # identical vectors always match

    def test_verify_with_custom_platt(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        result = verify(emb, emb, platt_a=2.0, platt_b=-1.0)
        assert "probability" in result


class TestIdentify:
    def test_identify_empty_gallery(self):
        gallery = GalleryIndex("test")
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        result = identify(emb, gallery, top_k=5)
        assert result["decision"] == "NO_MATCH"
        assert result["candidates"] == []

    def test_identify_ambiguous(self):
        gallery = GalleryIndex("test")
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        gallery.matrix = np.vstack([emb.reshape(1, -1), emb.reshape(1, -1)])
        gallery.face_ids = np.array([1, 2], dtype=np.int64)
        gallery.identity_ids = np.array([10, 20], dtype=np.int64)
        gallery.identity_meta = {
            10: {"external_id": "user_a", "display_name": "User A"},
            20: {"external_id": "user_b", "display_name": "User B"},
        }

        result = identify(emb, gallery, top_k=5, threshold=0.9)
        assert result["decision"] in ("MATCH", "AMBIGUOUS")

    def test_asnorm_without_cohort(self):
        gallery = GalleryIndex("test")
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        emb2 = np.random.randn(512).astype(np.float32)
        emb2 = emb2 / np.linalg.norm(emb2)

        gallery.matrix = np.vstack([emb.reshape(1, -1), emb2.reshape(1, -1)])
        gallery.face_ids = np.array([1, 2], dtype=np.int64)
        gallery.identity_ids = np.array([10, 10], dtype=np.int64)
        gallery.identity_meta = {
            10: {"external_id": "user_a", "display_name": "User A"},
        }

        result = identify(emb, gallery, top_k=5)
        assert "decision" in result
        assert len(result["candidates"]) == 1
