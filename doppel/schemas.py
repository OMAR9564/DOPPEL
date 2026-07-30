from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    ok: bool = False
    reason: str
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    model: str
    identities: int
    faces: int
    cohort_loaded: bool
    calibrated: bool


class EmbedResponse(BaseModel):
    ok: bool
    quality: float | None = None
    det_score: float | None = None
    yaw_ratio: float | None = None
    blur_variance: float | None = None
    faces_found: int | None = None
    bbox: list[int] | None = None
    reason: str | None = None


class VerifyResponse(BaseModel):
    ok: bool
    match: bool | None = None
    score: float | None = None
    probability: float | None = None
    threshold: float | None = None
    quality_a: float | None = None
    quality_b: float | None = None
    reason: str | None = None
    failed_image: str | None = None


class Candidate(BaseModel):
    external_id: str
    display_name: str | None = None
    score: float
    raw_score: float
    probability: float


class IdentifyResponse(BaseModel):
    ok: bool
    decision: str | None = None
    margin: float | None = None
    query_quality: float | None = None
    gallery_size: int | None = None
    candidates: list[Candidate] | None = None
    reason: str | None = None


class EnrollResponse(BaseModel):
    ok: bool
    identity_id: int | None = None
    face_id: int | None = None
    external_id: str | None = None
    quality: float | None = None
    total_faces_for_identity: int | None = None
    reason: str | None = None


class DeleteResponse(BaseModel):
    ok: bool
    deleted_faces: int | None = None
    reason: str | None = None


class IdentityItem(BaseModel):
    external_id: str
    display_name: str | None = None
    face_count: int


class IdentitiesResponse(BaseModel):
    gallery: str
    count: int
    identities: list[IdentityItem]
