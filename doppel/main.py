import json
import os
from contextlib import asynccontextmanager

import numpy as np
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from doppel.config import (
    CALIBRATION_PATH,
    COHORT_PATH,
    DB_PATH,
    DEFAULT_GALLERY,
    DEFAULT_TOP_K,
    IDENTIFY_ASNORM_THRESHOLD,
    MAX_IMAGE_SIZE_BYTES,
    MAX_TOP_K,
    PLATT_A,
    PLATT_B,
    VERIFY_THRESHOLD,
)
from doppel.database import close_db, get_db, init_db
from doppel.engine import extract_face
from doppel.gallery import GalleryIndex
from doppel.schemas import (
    DeleteResponse,
    EmbedResponse,
    EnrollResponse,
    HealthResponse,
    IdentitiesResponse,
    IdentityItem,
    VerifyResponse,
)
from doppel.scoring import identify, verify

GALLERIES: dict[str, GalleryIndex] = {}
_calibration: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    init_db()

    global _calibration
    _calibration = _load_calibration()

    gallery = GalleryIndex(DEFAULT_GALLERY)
    gallery.rebuild()
    GALLERIES[DEFAULT_GALLERY] = gallery

    yield

    close_db()


def _load_calibration() -> dict | None:
    try:
        with open(CALIBRATION_PATH) as f:
            cal = json.load(f)
        return cal
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _get_calibration_value(key: str, default: float) -> float:
    if _calibration and key in _calibration:
        return float(_calibration[key])
    return default


def create_app() -> FastAPI:
    app = FastAPI(title="DOPPEL", version="0.1.0", lifespan=lifespan)

    FE_DIR = Path(__file__).resolve().parent.parent / "frontend"

    @app.get("/")
    def root():
        from fastapi.responses import HTMLResponse
        idx = FE_DIR / "index.html"
        if idx.is_file():
            return HTMLResponse(idx.read_text())
        return JSONResponse({"status": "DOPPEL API v0.1.0"})

    @app.get("/health")
    def health():
        gallery = GALLERIES.get(DEFAULT_GALLERY)
        n_identities = len(gallery.identity_meta) if gallery else 0
        n_faces = gallery.size() if gallery else 0
        return HealthResponse(
            status="ok",
            model="buffalo_l",
            identities=n_identities,
            faces=n_faces,
            cohort_loaded=os.path.exists(COHORT_PATH),
            calibrated=_calibration is not None,
        )

    @app.post("/v1/embed")
    async def embed(image: UploadFile = File(...)):
        data = await image.read()
        if len(data) > MAX_IMAGE_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "image_too_large"},
            )
        try:
            result = extract_face(data)
        except ValueError as e:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": str(e)},
            )

        if not result["ok"]:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": result["reason"], "quality": result["quality"]},
            )

        return EmbedResponse(
            ok=True,
            quality=result["quality"],
            det_score=result["det_score"],
            yaw_ratio=result["yaw_ratio"],
            blur_variance=result["blur_variance"],
            faces_found=result["faces_found"],
            bbox=result["bbox"],
        )

    @app.post("/v1/verify")
    async def verify_endpoint(image_a: UploadFile = File(...), image_b: UploadFile = File(...)):
        data_a = await image_a.read()
        data_b = await image_b.read()

        if len(data_a) > MAX_IMAGE_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "image_too_large", "failed_image": "image_a"},
            )
        if len(data_b) > MAX_IMAGE_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "image_too_large", "failed_image": "image_b"},
            )

        try:
            face_a = extract_face(data_a)
        except ValueError as e:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": str(e), "failed_image": "image_a"},
            )
        if not face_a["ok"]:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": face_a["reason"], "failed_image": "image_a"},
            )

        try:
            face_b = extract_face(data_b)
        except ValueError as e:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": str(e), "failed_image": "image_b"},
            )
        if not face_b["ok"]:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": face_b["reason"], "failed_image": "image_b"},
            )

        threshold = _get_calibration_value("verify_threshold", VERIFY_THRESHOLD)
        platt_a = _get_calibration_value("platt_a", PLATT_A)
        platt_b = _get_calibration_value("platt_b", PLATT_B)

        result = verify(face_a["embedding"], face_b["embedding"], threshold, platt_a, platt_b)

        return VerifyResponse(
            ok=True,
            match=result["match"],
            score=result["score"],
            probability=result["probability"],
            threshold=result["threshold"],
            quality_a=face_a["quality"],
            quality_b=face_b["quality"],
        )

    @app.post("/v1/identify")
    async def identify_endpoint(
        image: UploadFile = File(...),
        gallery_name: str = Form(DEFAULT_GALLERY),
        top_k: int = Form(DEFAULT_TOP_K),
    ):
        data = await image.read()
        if len(data) > MAX_IMAGE_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "image_too_large"},
            )

        top_k = min(max(top_k, 1), MAX_TOP_K)

        try:
            face = extract_face(data)
        except ValueError as e:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": str(e)},
            )
        if not face["ok"]:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": face["reason"]},
            )

        g_idx = GALLERIES.get(gallery_name)
        if g_idx is None or g_idx.size() == 0:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "empty_gallery"},
            )

        threshold = _get_calibration_value("identify_asnorm_threshold", IDENTIFY_ASNORM_THRESHOLD)
        platt_a = _get_calibration_value("platt_a", PLATT_A)
        platt_b = _get_calibration_value("platt_b", PLATT_B)

        result = identify(face["embedding"], g_idx, top_k, threshold, platt_a, platt_b)

        return JSONResponse(content={
            "ok": True,
            **result,
            "query_quality": face["quality"],
            "gallery_size": g_idx.size(),
        })

    @app.post("/v1/enroll", status_code=201)
    async def enroll(
        image: UploadFile = File(...),
        external_id: str = Form(...),
        display_name: str | None = Form(None),
        gallery_name: str = Form(DEFAULT_GALLERY),
    ):
        data = await image.read()
        if len(data) > MAX_IMAGE_SIZE_BYTES:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": "image_too_large"},
            )

        try:
            face = extract_face(data)
        except ValueError as e:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": str(e)},
            )
        if not face["ok"]:
            return JSONResponse(
                status_code=422,
                content={"ok": False, "reason": face["reason"]},
            )

        with get_db() as conn:
            existing = conn.execute(
                "SELECT id FROM identities WHERE gallery = ? AND external_id = ?",
                (gallery_name, external_id),
            ).fetchone()

            if existing:
                identity_id = existing["id"]
                if display_name:
                    conn.execute(
                        "UPDATE identities SET display_name = ? WHERE id = ?",
                        (display_name, identity_id),
                    )
            else:
                cursor = conn.execute(
                    "INSERT INTO identities (gallery, external_id, display_name) VALUES (?, ?, ?)",
                    (gallery_name, external_id, display_name),
                )
                identity_id = cursor.lastrowid

            cursor = conn.execute(
                "INSERT INTO faces (identity_id, embedding, quality) VALUES (?, ?, ?)",
                (identity_id, face["embedding"].tobytes(), face["quality"]),
            )
            face_id = cursor.lastrowid

            total_faces = conn.execute(
                "SELECT COUNT(*) FROM faces WHERE identity_id = ?",
                (identity_id,),
            ).fetchone()[0]

        gallery = GALLERIES.get(gallery_name)
        if gallery is None:
            gallery = GalleryIndex(gallery_name)
            GALLERIES[gallery_name] = gallery

        gallery.add_identity(identity_id, external_id, display_name)
        gallery.add_face(face_id, identity_id, face["embedding"])

        return EnrollResponse(
            ok=True,
            identity_id=identity_id,
            face_id=face_id,
            external_id=external_id,
            quality=face["quality"],
            total_faces_for_identity=total_faces,
        )

    @app.delete("/v1/identities/{external_id}")
    def delete_identity(external_id: str, gallery_name: str = DEFAULT_GALLERY):
        with get_db() as conn:
            identity = conn.execute(
                "SELECT id FROM identities WHERE gallery = ? AND external_id = ?",
                (gallery_name, external_id),
            ).fetchone()

            if identity is None:
                return JSONResponse(
                    status_code=404,
                    content={"ok": False, "reason": "identity_not_found"},
                )

            deleted = conn.execute(
                "SELECT COUNT(*) FROM faces WHERE identity_id = ?",
                (identity["id"]),
            ).fetchone()[0]

            conn.execute("DELETE FROM identities WHERE id = ?", (identity["id"],))

        gallery = GALLERIES.get(gallery_name)
        if gallery:
            gallery.delete_identity(identity["id"])

        return DeleteResponse(ok=True, deleted_faces=deleted)

    @app.get("/v1/identities")
    def list_identities(gallery_name: str = DEFAULT_GALLERY):
        gallery = GALLERIES.get(gallery_name)
        if gallery is None:
            return IdentitiesResponse(gallery=gallery_name, count=0, identities=[])

        items = []
        for uid, meta in gallery.identity_meta.items():
            face_count = int(np.sum(gallery.identity_ids == uid))
            items.append(IdentityItem(
                external_id=meta["external_id"],
                display_name=meta.get("display_name"),
                face_count=face_count,
            ))

        items.sort(key=lambda x: x.external_id)
        return IdentitiesResponse(
            gallery=gallery_name,
            count=len(items),
            identities=items,
        )

    return app


app = create_app()
