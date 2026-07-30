# API Reference

Base URL: `http://localhost:8000`

All image uploads via `multipart/form-data`. No base64. No auth.

---

## GET /health

**Response 200**
```json
{
  "status": "ok",
  "model": "buffalo_l",
  "identities": 128,
  "faces": 512,
  "cohort_loaded": true,
  "calibrated": true
}
```

---

## POST /v1/embed

**Form fields**: `image` (file)

**Response 200**
```json
{
  "ok": true,
  "quality": 0.78,
  "det_score": 0.94,
  "yaw_ratio": 0.81,
  "blur_variance": 156.2,
  "faces_found": 1,
  "bbox": [104, 88, 236, 268]
}
```

**Response 422** (quality rejection)
```json
{
  "ok": false,
  "reason": "image_too_blurry",
  "quality": 0.21
}
```

---

## POST /v1/verify

**Form fields**: `image_a` (file), `image_b` (file)

**Response 200**
```json
{
  "ok": true,
  "match": true,
  "score": 0.6421,
  "probability": 0.9713,
  "threshold": 0.45,
  "quality_a": 0.78,
  "quality_b": 0.71
}
```

**Response 422**
```json
{
  "ok": false,
  "reason": "no_face_detected",
  "failed_image": "image_b"
}
```

---

## POST /v1/identify

**Form fields**: `image` (file), `gallery` (text, optional, default `"default"`), `top_k` (int, optional, default 5, max 50)

**Response 200**
```json
{
  "ok": true,
  "decision": "MATCH",
  "margin": 0.83,
  "query_quality": 0.74,
  "gallery_size": 128,
  "candidates": [
    {
      "external_id": "u_1042",
      "display_name": "Ahmet Y.",
      "score": 2.91,
      "raw_score": 0.681,
      "probability": 0.9841
    }
  ]
}
```

---

## POST /v1/enroll

**Form fields**: `image` (file), `external_id` (text, required), `display_name` (text, optional), `gallery` (text, optional)

**Response 201**
```json
{
  "ok": true,
  "identity_id": 42,
  "face_id": 199,
  "external_id": "u_1042",
  "quality": 0.81,
  "total_faces_for_identity": 3
}
```

---

## DELETE /v1/identities/{external_id}

**Query params**: `gallery` (text, optional)

**Response 200**
```json
{
  "ok": true,
  "deleted_faces": 3
}
```

**Response 404**
```json
{
  "ok": false,
  "reason": "identity_not_found"
}
```

---

## GET /v1/identities

**Query params**: `gallery` (text, optional)

**Response 200**
```json
{
  "gallery": "default",
  "count": 128,
  "identities": [
    {"external_id": "u_1042", "display_name": "Ahmet Y.", "face_count": 3}
  ]
}
```

---

## Error Format (all endpoints)

```json
{
  "ok": false,
  "reason": "<machine_readable_code>",
  "detail": "<human_readable_message>"
}
```

### Error Codes

| Code | Description |
|------|-------------|
| `no_face_detected` | No face found in image |
| `face_too_small` | Face region below minimum size |
| `low_detection_confidence` | Detection score too low |
| `image_too_blurry` | Laplacian variance below threshold |
| `extreme_head_pose` | Yaw ratio exceeds limit |
| `low_overall_quality` | Composite quality below minimum |
| `invalid_image` | Cannot decode as JPEG/PNG |
| `image_too_large` | File exceeds 10 MB limit |
| `identity_not_found` | external_id not in gallery |
| `empty_gallery` | No enrolled identities |
| `invalid_parameter` | Invalid request parameter |
