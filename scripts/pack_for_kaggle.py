"""
Pack the training crops for run 1 into one small zip to upload to Kaggle.

What it does
  - ACTD: takes the ready-made animal crops (crop_path in photos.csv).
  - Island Conservation: cuts each animal out of the full photo using the boxes
    in LILA's label file (island_conservation_camera_traps_1.02.zip).
  - Shrinks every crop so its longest side is at most 320 px (the model trains at
    224 px), so the zip is small enough for a slow upload.
  - Keeps the train / val / test splits from photos.csv (split by camera site).
  - Caps the number of native crops per split so natives don't swamp the rest.

Output (on D:, never in git)
  /mnt/d/feral_data/kaggle_pack/feral_crops_run1.zip
      crops/<split>/<label>/<name>.jpg
      crops.csv   (one row per crop: where it came from, label, split, day/night, box)

Usage
  python pack_for_kaggle.py --dry-run     # just print what it would pack
  python pack_for_kaggle.py               # make the zip
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from build_photos_csv import ROOT, to_label

TRAIN_LABELS = {"cat", "fox", "rabbit", "pig", "dog", "native", "other_introduced"}
SPLITS = {"train", "val", "test"}
NATIVE_CAP = {"train": 5000, "val": 800, "test": 1500}
MAX_BOXES_PER_PHOTO = 3
MIN_BOX_PX = 24      # boxes smaller than this (in the full photo) are skipped
PAD = 0.10           # add 10% around each box


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def full(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- Island boxes
def load_island_boxes(zip_path):
    """{lila file_name (normalised): [(category label, [x, y, w, h]), ...]} and image sizes."""
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        data = json.loads(z.read(name))
    cats = {c["id"]: to_label(c["name"]) for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}
    boxes = defaultdict(list)
    for a in data["annotations"]:
        if "bbox" not in a or a["image_id"] not in images:
            continue
        boxes[norm(images[a["image_id"]]["file_name"])].append((cats.get(a["category_id"], "?"), a["bbox"]))
    sizes = {norm(im["file_name"]): (im.get("width"), im.get("height")) for im in images.values()}
    return boxes, sizes


def norm(fn):
    """Drop leading folders like public/ or images/ so local and LILA names line up."""
    parts = fn.replace("\\", "/").lower().split("/")
    while parts and parts[0] in ("public", "images", "island_conservation_camera_traps", ""):
        parts = parts[1:]
    return "/".join(parts)


def island_key(local_rel, index_names, by_base):
    """Match 'island_conservation/rabbit/chile/.../x.jpg' to the LILA file name."""
    parts = local_rel.replace("\\", "/").lower().split("/")
    if "island_conservation" in parts:
        parts = parts[parts.index("island_conservation") + 1:]
    for k in range(len(parts)):  # try dropping the species folder, then more
        cand = "/".join(parts[k:])
        if cand in index_names:
            return cand
    return by_base.get(parts[-1])


# ---------------------------------------------------------------- choose rows
def choose_rows():
    rows = []
    with (ROOT / "photos.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] not in SPLITS or r["label"] not in TRAIN_LABELS:
                continue
            if r["dataset"] == "actd" and r.get("crop_path"):
                rows.append(r)
            elif r["dataset"] == "island":
                rows.append(r)
    # cap natives per split, picked by hash so it's the same every run
    keep, natives = [], defaultdict(list)
    for r in rows:
        (natives[r["split"]] if r["label"] == "native" else keep).append(r)
    for split, rs in natives.items():
        rs.sort(key=lambda r: h(r["path"]))
        keep += rs[:NATIVE_CAP.get(split, len(rs))]
    return keep


# ---------------------------------------------------------------- make crops
def shrink(im, max_side):
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def crops_for(r, boxes, sizes, names, by_base, max_side):
    """Return (list of (arcname, jpeg bytes, csv row), problem or '')."""
    out = []
    stem = f"{r['dataset']}_{h(r['path'])[:10]}"
    base = dict(dataset=r["dataset"], source=r["path"], site=r["site"], region=r["region"],
                label=r["label"], split=r["split"], daynight=r["daynight"],
                datetime=r.get("datetime", ""))
    try:
        if r["dataset"] == "actd":
            p = full(r["crop_path"])
            if not p.exists():
                return [], "missing"
            with Image.open(p) as im:
                data = shrink(im, max_side)
            arc = f"crops/{r['split']}/{r['label']}/{stem}.jpg"
            return [(arc, data, dict(base, crop=arc, box=""))], ""
        # island: cut along the labelled boxes
        key = island_key(r["path"], names, by_base)
        if key is None:
            return [], "no_match"
        bs = [b for lab, b in boxes.get(key, []) if lab == r["label"]]
        if not bs:
            return [], "no_box"
        p = full(r["path"])
        if not p.exists():
            return [], "missing"
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            W, H = im.size
            jw, jh = sizes.get(key, (None, None))
            sx = W / jw if jw else 1.0
            sy = H / jh if jh else 1.0
            px = []
            for x, y, w, hh in bs:
                if max(x, y, w, hh) <= 1.0:  # normalised boxes
                    x, y, w, hh = x * W, y * H, w * W, hh * H
                else:
                    x, y, w, hh = x * sx, y * sy, w * sx, hh * sy
                px.append((x, y, w, hh))
            px.sort(key=lambda b: b[2] * b[3], reverse=True)
            for i, (x, y, w, hh) in enumerate(px[:MAX_BOXES_PER_PHOTO]):
                if w < MIN_BOX_PX or hh < MIN_BOX_PX:
                    continue
                l = max(0, int(x - PAD * w)); t = max(0, int(y - PAD * hh))
                rr = min(W, int(x + w + PAD * w)); bb = min(H, int(y + hh + PAD * hh))
                data = shrink(im.crop((l, t, rr, bb)), max_side)
                arc = f"crops/{r['split']}/{r['label']}/{stem}_{i}.jpg"
                out.append((arc, data, dict(base, crop=arc, box=f"{l},{t},{rr - l},{bb - t}")))
        return out, ("" if out else "too_small")
    except Exception as e:  # a broken photo shouldn't stop the whole pack
        return [], f"error: {type(e).__name__}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only print what would be packed")
    ap.add_argument("--max-side", type=int, default=320)
    ap.add_argument("--out", default=str(ROOT / "kaggle_pack" / "feral_crops_run1.zip"))
    args = ap.parse_args()

    rows = choose_rows()
    print(f"Photos chosen from photos.csv: {len(rows):,}")
    for (ds, split, lab), n in sorted(Counter((r["dataset"], r["split"], r["label"]) for r in rows).items()):
        print(f"  {ds:<7} {split:<6} {lab:<17} {n:>6,}")

    print("\nReading Island boxes from LILA's label file ...")
    boxes, sizes = load_island_boxes(ROOT / "island_conservation" / "island_conservation_camera_traps_1.02.zip")
    names = set(sizes)
    by_base = {}
    for n in names:
        by_base.setdefault(n.rsplit("/", 1)[-1], n)
    isl = [r for r in rows if r["dataset"] == "island"]
    matched = sum(island_key(r["path"], names, by_base) is not None for r in isl)
    with_box = sum(any(lab == r["label"] for lab, _ in boxes.get(island_key(r["path"], names, by_base) or "", []))
                   for r in isl)
    print(f"  Island photos matched to the label file: {matched:,}/{len(isl):,}")
    print(f"  ... with a box for the right animal:      {with_box:,}/{len(isl):,}")
    if args.dry_run:
        print("\nDry run: nothing written.")
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    problems, made, t0 = Counter(), Counter(), time.time()
    csv_rows = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z, ThreadPoolExecutor(8) as pool:
        jobs = pool.map(lambda r: crops_for(r, boxes, sizes, names, by_base, args.max_side), rows)
        for i, (items, problem) in enumerate(jobs, 1):
            if problem:
                problems[problem] += 1
            for arc, data, row in items:
                z.writestr(arc, data)
                csv_rows.append(row)
                made[(row["split"], row["label"])] += 1
            if i % 2000 == 0 or i == len(rows):
                print(f"  {i:,}/{len(rows):,} photos  {len(csv_rows):,} crops  {time.time() - t0:.0f}s", flush=True)
        buf = io.StringIO()
        fields = ["crop", "label", "split", "dataset", "source", "site", "region", "daynight", "datetime", "box"]
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
        z.writestr("crops.csv", buf.getvalue())
    tmp.replace(out)

    print(f"\nCrops made: {len(csv_rows):,}")
    for (split, lab), n in sorted(made.items()):
        print(f"  {split:<6} {lab:<17} {n:>6,}")
    if problems:
        print("Skipped photos: " + ", ".join(f"{k} {v:,}" for k, v in problems.most_common()))
    print(f"\nZip: {out}  ({out.stat().st_size / 1e6:,.0f} MB)")
    print("Upload it to Kaggle as a PRIVATE dataset (ACTD has no licence, so never make it public).")


if __name__ == "__main__":
    sys.exit(main())
