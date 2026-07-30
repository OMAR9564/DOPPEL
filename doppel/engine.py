import threading
from io import BytesIO

import cv2
import numpy as np

from doppel.config import INSIGHTFACE_DOWNLOAD_DIR, INSIGHTFACE_MODEL
from doppel.quality import check_quality_gate, compute_blur_variance, compute_quality, compute_yaw_ratio

_models: dict | None = None
_models_lock = threading.Lock()


def get_models() -> dict:
    global _models
    if _models is None:
        with _models_lock:
            if _models is None:
                import insightface
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(
                    name=INSIGHTFACE_MODEL,
                    root=INSIGHTFACE_DOWNLOAD_DIR,
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=0, det_thresh=0.5, det_size=(640, 640))
                _models = {"app": app}
    return _models


def decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("invalid_image")
    return img


def extract_face(image_bytes: bytes) -> dict:
    img = decode_image(image_bytes)

    models = get_models()
    app = models["app"]

    faces = app.get(img)
    if not faces:
        raise ValueError("no_face_detected")

    face = faces[0]
    kps = face.landmark_2d_106[:5] if hasattr(face, "landmark_2d_106") else face.kps

    bbox = face.bbox.astype(int).tolist()
    face_size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    det_score = face.det_score
    yaw_ratio = compute_yaw_ratio(kps)
    blur_variance = compute_blur_variance(img)
    quality_score = compute_quality(det_score, face_size, blur_variance, yaw_ratio)

    passed, reason = check_quality_gate(det_score, face_size, blur_variance, yaw_ratio, quality_score)
    if not passed:
        return {
            "ok": False,
            "reason": reason,
            "quality": quality_score,
            "det_score": float(det_score),
            "yaw_ratio": yaw_ratio,
            "blur_variance": blur_variance,
            "faces_found": len(faces),
            "bbox": bbox,
        }

    normed_embedding = face.normed_embedding
    flip_img = cv2.flip(img, 1)
    flip_faces = app.get(flip_img)
    if flip_faces:
        flip_face = flip_faces[0]
        flip_embedding = flip_face.normed_embedding
        embedding = (normed_embedding + flip_embedding) / 2.0
        embedding = embedding / np.linalg.norm(embedding)
    else:
        embedding = normed_embedding

    return {
        "ok": True,
        "embedding": embedding.astype(np.float32),
        "quality": quality_score,
        "det_score": float(det_score),
        "yaw_ratio": yaw_ratio,
        "blur_variance": blur_variance,
        "faces_found": len(faces),
        "bbox": bbox,
    }
