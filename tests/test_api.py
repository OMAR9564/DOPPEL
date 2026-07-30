import importlib

import pytest
from fastapi.testclient import TestClient

from tests.conftest import skip_no_fixtures


@pytest.fixture
def client():
    import doppel.main
    importlib.reload(doppel.main)
    app = doppel.main.create_app()
    return TestClient(app)


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model"] == "buffalo_l"


class TestVerify:
    @skip_no_fixtures
    def test_verify_same_person(self, client, two_same_person_images):
        with open(two_same_person_images[0], "rb") as f:
            a_data = f.read()
        with open(two_same_person_images[1], "rb") as f:
            b_data = f.read()
        resp = client.post(
            "/v1/verify",
            files={"image_a": ("a.jpg", a_data, "image/jpeg"), "image_b": ("b.jpg", b_data, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert "match" in data
        assert "score" in data
        assert "probability" in data

    @skip_no_fixtures
    def test_verify_different_person(self, client, two_different_person_images):
        with open(two_different_person_images[0], "rb") as f:
            a_data = f.read()
        with open(two_different_person_images[1], "rb") as f:
            b_data = f.read()
        resp = client.post(
            "/v1/verify",
            files={"image_a": ("a.jpg", a_data, "image/jpeg"), "image_b": ("b.jpg", b_data, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True

    def test_verify_invalid_image(self, client):
        resp = client.post(
            "/v1/verify",
            files={"image_a": ("bad.jpg", b"not an image", "image/jpeg"), "image_b": ("bad2.jpg", b"also bad", "image/jpeg")},
        )
        assert resp.status_code == 422
        data = resp.json()
        assert data["ok"] is False


class TestEnroll:
    @skip_no_fixtures
    def test_enroll_then_identify(self, client, sample_image_paths):
        img_path = sample_image_paths[0]
        with open(img_path, "rb") as f:
            img_data = f.read()

        resp = client.post(
            "/v1/enroll",
            data={"external_id": "test_user_001", "display_name": "Test User"},
            files={"image": ("photo.jpg", img_data, "image/jpeg")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["ok"] is True
        assert "identity_id" in data
        assert data["external_id"] == "test_user_001"

        resp = client.post(
            "/v1/identify",
            data={"top_k": 5},
            files={"image": ("photo.jpg", img_data, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True

    @skip_no_fixtures
    def test_identify_unknown_person(self, client, sample_image_paths):
        if len(sample_image_paths) < 2:
            pytest.skip("need at least 2 images")
        img_path = sample_image_paths[1]
        with open(img_path, "rb") as f:
            img_data = f.read()
        resp = client.post(
            "/v1/identify",
            data={"top_k": 5},
            files={"image": ("photo.jpg", img_data, "image/jpeg")},
        )
        assert resp.status_code in (200, 422)


class TestDelete:
    @skip_no_fixtures
    def test_delete_identity(self, client, sample_image_paths):
        img_path = sample_image_paths[0]
        with open(img_path, "rb") as f:
            img_data = f.read()

        client.post(
            "/v1/enroll",
            data={"external_id": "delete_me"},
            files={"image": ("photo.jpg", img_data, "image/jpeg")},
        )

        resp = client.delete("/v1/identities/delete_me")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["deleted_faces"] >= 1

    def test_delete_nonexistent(self, client):
        resp = client.delete("/v1/identities/nonexistent")
        assert resp.status_code == 404
