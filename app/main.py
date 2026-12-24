"""Feral finder web app, piece 1: upload one camera-trap photo, see what animal is in it.

Run it (from the repo folder):
    uvicorn app.main:app --reload
then open http://localhost:8000

The model folder comes from the FERAL_MODEL_DIR environment variable
(default: run 2 +200 on your D: drive).
"""
import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from .pipeline import load_pipeline

MAX_MB = 30
PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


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
