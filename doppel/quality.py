import cv2
import numpy as np

from doppel.config import (
    MAX_YAW_RATIO,
    MIN_BLUR_VARIANCE,
    MIN_DET_SCORE,
    MIN_FACE_SIZE,
    MIN_QUALITY_SCORE,
)


def compute_yaw_ratio(kps: np.ndarray) -> float:
    left_eye = kps[0]
    right_eye = kps[1]
    eye_dist = np.linalg.norm(left_eye - right_eye)
    nose = kps[2]
    left_nose = np.linalg.norm(left_eye - nose)
    right_nose = np.linalg.norm(right_eye - nose)
    if eye_dist < 1e-6:
        return 0.0
    yaw = abs(left_nose - right_nose) / eye_dist
    return float(yaw)


def compute_blur_variance(aligned_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(laplacian_var)


def compute_quality(
    det_score: float,
    face_size: int,
    blur_variance: float,
    yaw_ratio: float,
) -> float:
    score = 1.0
    if det_score < MIN_DET_SCORE:
        score *= det_score / MIN_DET_SCORE
    if face_size < MIN_FACE_SIZE:
        score *= face_size / MIN_FACE_SIZE
    if blur_variance < MIN_BLUR_VARIANCE:
        score *= blur_variance / MIN_BLUR_VARIANCE
    if yaw_ratio > MAX_YAW_RATIO:
        score *= max(0.0, (1.0 - yaw_ratio) / (1.0 - MAX_YAW_RATIO))
    return float(np.clip(score, 0.0, 1.0))


def check_quality_gate(
    det_score: float,
    face_size: int,
    blur_variance: float,
    yaw_ratio: float,
    quality_score: float,
) -> tuple[bool, str]:
    if det_score < MIN_DET_SCORE:
        return False, "low_detection_confidence"
    if face_size < MIN_FACE_SIZE:
        return False, "face_too_small"
    if blur_variance < MIN_BLUR_VARIANCE:
        return False, "image_too_blurry"
    if yaw_ratio > MAX_YAW_RATIO:
        return False, "extreme_head_pose"
    if quality_score < MIN_QUALITY_SCORE:
        return False, "low_overall_quality"
    return True, ""
