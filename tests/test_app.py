import csv
import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.jobs import Jobs
from app.main import app
from app.pipeline import verdict


class FakePipeline:
    """Says 'cat' for reddish photos, 'dog' (unsure, maybe fox) for blue ones, nothing for black ones."""

    def analyse(self, im):
        r, g, b = im.convert("RGB").getpixel((0, 0))
        if max(r, g, b) < 10:
            animal, conf, second, conf2 = "blank", None, None, None
        elif r > b:
            animal, conf, second, conf2 = "cat", 0.88, "native", 0.08
        else:
            animal, conf, second, conf2 = "dog", 0.47, "fox", 0.40
        result = verdict(animal, conf, second)
        return {"result": result, "animal": animal, "confidence": conf, "second": second,
                "second_confidence": conf2, "feral_alert": result == "feral alert",
                "box": None if animal == "blank" else [0.1, 0.1, 0.2, 0.2],
                "box_confidence": None if animal == "blank" else 0.9, "seconds": 0.01}


@pytest.fixture(autouse=True)
def jobs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOBS", Jobs(tmp_path / "jobs"))


def client():
    app.state.pipeline = FakePipeline()      # so the real models don't load in tests
    return TestClient(app)


def jpeg(colour="brown"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(buf, "JPEG")
    return buf.getvalue()


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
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


def test_zip_gives_a_report():
    z = make_zip({
        "CamA/IMG_0001.JPG": jpeg("red"),
        "CamA/IMG_0002.JPG": jpeg("black"),
        "CamB/IMG_0001.jpg": jpeg("blue"),
        "CamB/notes.txt": b"not a photo",
        "__MACOSX/CamB/._IMG_0001.jpg": b"mac junk",
        "CamB/broken.jpg": b"not really a jpeg",
    })
    with client() as c:
        r = c.post("/api/zip", files={"file": ("card.zip", z, "application/zip")})
        assert r.status_code == 200 and r.json()["photos"] == 4
        job = r.json()["job"]
        s = c.get(f"/api/jobs/{job}").json()          # TestClient runs the job before this
        assert s["status"] == "done"
        sm = s["summary"]
        assert (sm["photos"], sm["feral_alerts"], sm["to_check"], sm["empty"], sm["unreadable"]) == (4, 1, 1, 1, 1)
        assert sm["animals"] == {"cat": 1, "dog": 1}
        cams = {c["camera"]: c for c in sm["cameras"]}
        assert cams["CamA"]["alerts"] == 1 and cams["CamB"]["check"] == 1
        assert c.get(f"/report/{job}").status_code == 200
        rows = list(csv.DictReader(io.StringIO(c.get(f"/api/jobs/{job}/results.csv").text)))
        assert [r["result"] for r in rows] == ["feral alert", "empty", "check", "unreadable"]
        assert rows[0]["camera"] == "CamA" and rows[0]["box_x"] == "0.1"
        photo = c.get(f"/api/jobs/{job}/photos/0")
        assert photo.status_code == 200 and photo.content == jpeg("red")


def test_zip_without_photos_is_refused():
    with client() as c:
        r = c.post("/api/zip", files={"file": ("x.zip", make_zip({"a.txt": b"hi"}), "application/zip")})
        assert r.status_code == 400 and "No photos" in r.json()["detail"]
        r = c.post("/api/zip", files={"file": ("x.zip", b"not a zip", "application/zip")})
        assert r.status_code == 400


def test_unknown_or_odd_job_ids_are_404():
    with client() as c:
        assert c.get("/api/jobs/123456789abc").status_code == 404
        assert c.get("/api/jobs/..%2F..%2Fetc").status_code == 404
        assert c.get("/report/nope").status_code == 404
