"""Feral finder web app: check one camera-trap photo, or a whole zip of them with a report.

Run it (from the repo folder):
    uvicorn app.main:app --reload
then open http://localhost:8000

Settings (environment variables):
    FERAL_MODEL_DIR     folder with feral_fp32.onnx and classes.json (default: run 2 +200 on D:)
    FERAL_JOBS_DIR      where uploaded zips and their results go (default: ~/feral_jobs)
    FERAL_UNSURE_BELOW  below this confidence, a photo that might be feral goes on the "check" list (0.6)
"""
import io
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError

from .jobs import Jobs
from .pipeline import load_pipeline

MAX_MB = 30
HERE = Path(__file__).parent
PAGE = (HERE / "page.html").read_text(encoding="utf-8")
REPORT = (HERE / "report.html").read_text(encoding="utf-8")
JOBS = Jobs(os.environ.get("FERAL_JOBS_DIR", str(Path.home() / "feral_jobs")))


@asynccontextmanager
async def lifespan(app):
    # Load both models once, when the app starts (MegaDetector takes a few seconds).
    # Tests put a fake pipeline in first, so nothing big loads during tests.
    if getattr(app.state, "pipeline", None) is None:
        app.state.pipeline = load_pipeline()
    yield


app = FastAPI(title="Feral Finder", lifespan=lifespan)


def get_pipeline(request: Request):
    return request.app.state.pipeline


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/photo")
def analyse_photo(file: UploadFile = File(...), pipeline=Depends(get_pipeline)):
    data = file.file.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"Photos up to {MAX_MB} MB, please.")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't a photo I can open (try a .jpg).")
    return {"filename": file.filename, **pipeline.analyse(im)}


# ---------------------------------------------------------------- a whole zip
@app.post("/api/zip")
def upload_zip(background: BackgroundTasks, file: UploadFile = File(...), pipeline=Depends(get_pipeline)):
    try:
        job_id, names = JOBS.new(file.file, file.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    background.add_task(JOBS.run, job_id, names, pipeline)   # runs after this reply
    return {"job": job_id, "photos": len(names), "report": f"/report/{job_id}"}


def _job_or_404(job_id):
    try:
        return JOBS.state(job_id)
    except KeyError:
        raise HTTPException(404, "No such job.")


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    state = _job_or_404(job_id)
    out = dict(state)
    if state["status"] == "done":
        out["photos"] = JOBS.photos(job_id)
    return out


@app.get("/api/jobs/{job_id}/results.csv")
def job_csv(job_id: str):
    _job_or_404(job_id)
    return Response(JOBS.csv_text(job_id), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="feral_finder_{job_id}.csv"'})


@app.get("/api/jobs/{job_id}/photos/{n}")
def job_photo(job_id: str, n: int):
    _job_or_404(job_id)
    try:
        name, data = JOBS.photo_bytes(job_id, n)
    except KeyError:
        raise HTTPException(404, "No such photo.")
    return Response(data, media_type=mimetypes.guess_type(name)[0] or "image/jpeg")


@app.get("/report/{job_id}", response_class=HTMLResponse)
def report_page(job_id: str):
    _job_or_404(job_id)
    return REPORT
