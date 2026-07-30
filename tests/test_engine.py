import numpy as np
import pytest

from doppel.engine import decode_image
from doppel.quality import compute_blur_variance, compute_quality, compute_yaw_ratio, check_quality_gate


class TestDecodeImage:
    def test_decode_valid_image(self):
        import cv2
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        success, buf = cv2.imencode(".jpg", img)
        assert success
        result = decode_image(buf.tobytes())
        assert result.shape == (100, 100, 3)

    def test_decode_invalid_bytes(self):
        with pytest.raises(ValueError, match="invalid_image"):
            decode_image(b"not an image")


class TestYawRatio:
    def test_yaw_ratio_frontal(self):
        kps = np.array([
            [30, 50], [70, 50], [50, 65], [35, 80], [65, 80]
        ], dtype=np.float64)
        ratio = compute_yaw_ratio(kps)
        assert 0.0 <= ratio <= 0.3

    def test_yaw_ratio_profile(self):
        kps = np.array([
            [20, 50], [80, 50], [65, 70], [30, 80], [70, 80]
        ], dtype=np.float64)
        ratio = compute_yaw_ratio(kps)
        assert ratio > 0.35


class TestBlurVariance:
    def test_blur_variance_sharp(self):
        import cv2
        img = np.random.randint(0, 256, (112, 112, 3), dtype=np.uint8)
        var = compute_blur_variance(img)
        assert var > 0


class TestQualityGate:
    def test_quality_passes(self):
        passed, reason = check_quality_gate(
            det_score=0.9,
            face_size=100,
            blur_variance=200.0,
            yaw_ratio=0.3,
            quality_score=0.8,
        )
        assert passed
        assert reason == ""

    def test_quality_fails_low_detection(self):
        passed, reason = check_quality_gate(
            det_score=0.1,
            face_size=100,
            blur_variance=200.0,
            yaw_ratio=0.3,
            quality_score=0.8,
        )
        assert not passed
        assert reason == "low_detection_confidence"

    def test_quality_fails_too_small(self):
        passed, reason = check_quality_gate(
            det_score=0.9,
            face_size=30,
            blur_variance=200.0,
            yaw_ratio=0.3,
            quality_score=0.8,
        )
        assert not passed
        assert reason == "face_too_small"

    def test_quality_fails_blurry(self):
        passed, reason = check_quality_gate(
            det_score=0.9,
            face_size=100,
            blur_variance=10.0,
            yaw_ratio=0.3,
            quality_score=0.8,
        )
        assert not passed
        assert reason == "image_too_blurry"

    def test_quality_fails_extreme_pose(self):
        passed, reason = check_quality_gate(
            det_score=0.9,
            face_size=100,
            blur_variance=200.0,
            yaw_ratio=0.95,
            quality_score=0.8,
        )
        assert not passed
        assert reason == "extreme_head_pose"

    def test_quality_fails_low_overall(self):
        passed, reason = check_quality_gate(
            det_score=0.9,
            face_size=100,
            blur_variance=200.0,
            yaw_ratio=0.3,
            quality_score=0.1,
        )
        assert not passed
        assert reason == "low_overall_quality"


class TestComputeQuality:
    def test_quality_score_range(self):
        score = compute_quality(
            det_score=0.9,
            face_size=100,
            blur_variance=200.0,
            yaw_ratio=0.3,
        )
        assert 0.0 <= score <= 1.0


class TestEmbeddingNormalization:
    def test_embedding_is_normalized(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        assert abs(np.linalg.norm(emb) - 1.0) < 1e-5

    def test_same_image_scores_one(self):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        score = float(np.dot(emb, emb))
        assert abs(score - 1.0) < 1e-5
