import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

FIXTURES_DIR = Path(__file__).parent / "fixtures"

skip_no_fixtures = pytest.mark.skipif(
    not FIXTURES_DIR.exists() or not any(FIXTURES_DIR.iterdir()),
    reason="test fixtures not available",
)


@pytest.fixture
def app():
    from doppel.main import create_app
    return create_app()


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def sample_image_paths():
    jpgs = sorted(FIXTURES_DIR.glob("*.jpg")) + sorted(FIXTURES_DIR.glob("*.jpeg")) + sorted(FIXTURES_DIR.glob("*.png"))
    if not jpgs:
        pytest.skip("no test images in tests/fixtures/")
    return jpgs


@pytest.fixture
def two_same_person_images(sample_image_paths):
    return sample_image_paths[:2]


@pytest.fixture
def two_different_person_images(sample_image_paths):
    if len(sample_image_paths) < 2:
        pytest.skip("need at least 2 images")
    return sample_image_paths[0], sample_image_paths[-1]


@pytest.fixture
def normalized_embedding():
    emb = np.random.randn(512).astype(np.float32)
    return emb / np.linalg.norm(emb)
