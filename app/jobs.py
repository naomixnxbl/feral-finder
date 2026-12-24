"""Whole-card checks: upload a zip of camera-trap photos, get a report.

The zip is saved as it is and read one photo at a time (it is never unpacked, so file
names inside it can't write anywhere else). Each job gets its own folder:
    ~/feral_jobs/<job id>/photos.zip, state.json, results.json
"""
import csv
import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
MAX_ZIP_BYTES = 2 * 1024 ** 3        # 2 GB upload
MAX_UNZIPPED_BYTES = 4 * 1024 ** 3   # protects against "zip bombs"
MAX_PHOTOS = 5000
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
CSV_COLUMNS = ["file", "camera", "taken", "result", "animal", "confidence", "second", "second_confidence",
               "box_confidence", "box_x", "box_y", "box_w", "box_h"]


def camera_of(name):
    """Photos are grouped by the folder they sit in inside the zip (often one folder per camera)."""
    parent = str(PurePosixPath(name.replace("\\", "/")).parent)
    return "(top folder)" if parent in ("", ".") else parent


def photo_names(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if sum(i.file_size for i in infos) > MAX_UNZIPPED_BYTES:
            raise ValueError("That zip is too big once unpacked (over 4 GB).")
        names = []
        for i in infos:
            parts = i.filename.replace("\\", "/").split("/")
            if any(p.startswith(".") or p == "__MACOSX" for p in parts):
                continue                                   # hidden files, Mac extras
            if PurePosixPath(parts[-1]).suffix.lower() in PHOTO_TYPES:
                names.append(i.filename)
    if not names:
        raise ValueError("No photos found in that zip (looking for .jpg, .jpeg and .png).")
    if len(names) > MAX_PHOTOS:
        raise ValueError(f"That zip has {len(names):,} photos; the limit is {MAX_PHOTOS:,}.")
    return sorted(names)


def taken_at(im):
    """When the camera took the photo, from its EXIF data, as 'YYYY-MM-DD HH:MM:SS' (or '')."""
    try:
        exif = im.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306) or ""
        raw = str(raw).strip()
        return raw[:10].replace(":", "-") + raw[10:] if len(raw) >= 19 else ""
    except Exception:
        return ""


def summarise(photos, seconds):
    with_animal = [p for p in photos if p["result"] not in ("empty", "unreadable")]
    cams = defaultdict(lambda: Counter())
    seen = defaultdict(Counter)
    for p in photos:
        c = cams[p["camera"]]
        c["photos"] += 1
        c["animals"] += p["result"] not in ("empty", "unreadable")
        c["alerts"] += p["result"] == "feral alert"
        c["check"] += p["result"] == "check"
        if p["result"] not in ("empty", "unreadable"):
            seen[p["camera"]][p["animal"]] += 1
    return {
        "photos": len(photos),
        "with_animal": len(with_animal),
        "empty": sum(p["result"] == "empty" for p in photos),
        "unreadable": sum(p["result"] == "unreadable" for p in photos),
        "feral_alerts": sum(p["result"] == "feral alert" for p in photos),
        "to_check": sum(p["result"] == "check" for p in photos),
        "animals": dict(Counter(p["animal"] for p in with_animal).most_common()),
        "cameras": [dict(camera=k, **v, seen=dict(seen[k].most_common())) for k, v in sorted(cams.items())],
        "seconds": round(seconds, 1),
    }


class Jobs:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.live = {}

    def folder(self, job_id):
        if not JOB_ID.match(job_id or ""):
            raise KeyError(job_id)
        d = self.root / job_id
        if not d.is_dir():
            raise KeyError(job_id)
        return d

    def _save_state(self, job_id, state):
        tmp = self.root / job_id / "state.json.part"
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.root / job_id / "state.json")

    def new(self, fileobj, filename=""):
        job_id = uuid.uuid4().hex[:12]
        d = self.root / job_id
        d.mkdir()
        try:
            with (d / "photos.zip").open("wb") as out:
                copied = 0
                while chunk := fileobj.read(1024 * 1024):
                    copied += len(chunk)
                    if copied > MAX_ZIP_BYTES:
                        raise ValueError("That zip is over 2 GB. Split it into smaller zips.")
                    out.write(chunk)
            if not zipfile.is_zipfile(d / "photos.zip"):
                raise ValueError("That file isn't a zip.")
            names = photo_names(d / "photos.zip")
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        state = {"id": job_id, "zip": filename, "status": "queued", "total": len(names), "done": 0,
                 "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.live[job_id] = state
        self._save_state(job_id, state)
        return job_id, names

    def run(self, job_id, names, pipeline):
        state, d = self.live[job_id], self.root / job_id
        state["status"] = "running"
        photos, t0 = [], time.perf_counter()
        try:
            with zipfile.ZipFile(d / "photos.zip") as z:
                for n, name in enumerate(names):
                    rec = {"n": n, "file": name, "camera": camera_of(name), "taken": ""}
                    try:
                        im = Image.open(io.BytesIO(z.read(name)))
                        im.load()
                        rec["taken"] = taken_at(im)
                        rec.update(pipeline.analyse(im))
                    except Exception:
                        rec.update(result="unreadable", animal="unreadable", confidence=None, second=None,
                                   second_confidence=None, feral_alert=False, box=None, box_confidence=None)
                    photos.append(rec)
                    state["done"] = n + 1
                    if n % 5 == 4:
                        self._save_state(job_id, state)
            state["summary"] = summarise(photos, time.perf_counter() - t0)
            (d / "results.json").write_text(json.dumps(photos), encoding="utf-8")
            state["status"] = "done"
        except Exception as e:
            state.update(status="failed", error=f"{type(e).__name__}: {e}")
        self._save_state(job_id, state)

    def state(self, job_id):
        d = self.folder(job_id)
        return self.live.get(job_id) or json.loads((d / "state.json").read_text(encoding="utf-8"))

    def photos(self, job_id):
        p = self.folder(job_id) / "results.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def photo_bytes(self, job_id, n):
        photos = self.photos(job_id)
        if not 0 <= n < len(photos):
            raise KeyError(n)
        name = photos[n]["file"]
        with zipfile.ZipFile(self.folder(job_id) / "photos.zip") as z:
            return name, z.read(name)

    def csv_text(self, job_id):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for p in self.photos(job_id):
            box = p.get("box") or [None] * 4
            w.writerow({**p, "box_x": box[0], "box_y": box[1], "box_w": box[2], "box_h": box[3]})
        return buf.getvalue()
