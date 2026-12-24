import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


class FakePipeline:
    def analyse(self, im):
        return {"animal": "cat", "confidence": 0.88, "feral_alert": True, "box": [0.1, 0.1, 0.2, 0.2],
                "box_confidence": 0.9, "seconds": 0.01}


def client():
    app.state.pipeline = FakePipeline()      # so the real models don't load in tests
    return TestClient(app)


def jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "brown").save(buf, "JPEG")
    return buf.getvalue()


def test_home_page_loads():
    with client() as c:
        r = c.get("/")
        assert r.status_code == 200 and "Feral Finder" in r.text


def test_photo_gives_an_answer():
    with client() as c:
        r = c.post("/api/photo", files={"file": ("cat.jpg", jpeg(), "image/jpeg")})
        assert r.status_code == 200
        assert r.json()["animal"] == "cat" and r.json()["filename"] == "cat.jpg"


def test_not_a_photo_is_refused():
    with client() as c:
        r = c.post("/api/photo", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r.status_code == 400
