"""API tests with a small untrained model, so no dataset or GPU is needed.

Run from the project root:  python -m pytest
"""

import importlib
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from wolfcheck.model import build_model, save_checkpoint

CLASSES = ["northern_breed", "other_dog", "wolf"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(build_model(3, pretrained=False), CLASSES, checkpoint,
                    metrics={"epoch": 9, "val_acc": 0.975})
    monkeypatch.setenv("WOLFCHECK_CHECKPOINT", str(checkpoint))
    import api.main
    importlib.reload(api.main)  # pick up the env var
    with TestClient(api.main.app) as c:
        yield c


def photo_bytes(fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (120, 110, 100)).save(buf, fmt)
    return buf.getvalue()


def test_health_reports_model(client):
    body = client.get("/api/health").json()
    assert body["model_loaded"] is True
    assert body["classes"] == CLASSES
    assert body["model"]["epoch"] == 9


def test_predict_returns_sorted_probabilities(client):
    r = client.post("/api/predict", files={"file": ("dog.jpg", photo_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    probs = [p["probability"] for p in body["probabilities"]]
    assert probs == sorted(probs, reverse=True)
    assert abs(sum(probs) - 1) < 1e-4
    assert body["top"] == body["probabilities"][0]["class"]
    assert "ancestry" in body["disclaimer"]


def test_predict_rejects_non_images(client):
    r = client.post("/api/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert "JPG" in r.json()["detail"]


def test_missing_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setenv("WOLFCHECK_CHECKPOINT", str(tmp_path / "missing.pt"))
    import api.main
    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        r = c.post("/api/predict", files={"file": ("dog.jpg", photo_bytes(), "image/jpeg")})
        assert r.status_code == 503
