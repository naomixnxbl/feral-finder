#!/usr/bin/env python3
"""Download rabbit, pig and cat photos from Island Conservation Camera Traps (LILA BC).

Camera-trap photos from islands in Chile, Ecuador, the Dominican Republic, Puerto Rico,
Palau and Micronesia. The full set is ~82 GB, so this takes only:
  - every rabbit photo (~8,500)
  - every pig photo (~2,600)
  - a random 3,000 cat photos
about 9-10 GB in total, saved by species and then by island/camera:
  /mnt/d/feral_data/island_conservation/<species>/<island>/.../<photo>.JPG
plus a list of the chosen photos (species, camera location, date/time) in island_photos.csv.

Run in Ubuntu:   python3 get_island_conservation.py
Safe to re-run: photos you already have are skipped.
Licence: CDLA-Permissive. Credit "Island Conservation Camera Traps, LILA BC" in your README.
"""
import csv
import json
import os
import random
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

OUT = os.environ.get("OUT", "/mnt/d/feral_data/island_conservation")
BASE = os.environ.get("BASE", "https://lilawildlife.blob.core.windows.net/lila-wildlife/islandconservationcameratraps/")
META = "island_conservation_camera_traps_1.02.zip"   # label file, ~5 MB
WANT = {"rabbit": None, "pig": None, "cat": 3000}     # None = take every photo; a number = random sample of that size
WORKERS = 8                                            # photos downloaded at the same time

os.makedirs(OUT, exist_ok=True)

# 1. Get the label file: which animal is in each photo, and which camera took it.
meta_zip = os.path.join(OUT, META)
if not os.path.exists(meta_zip):
    print("Downloading the label file ...")
    urllib.request.urlretrieve(BASE + META, meta_zip)
with zipfile.ZipFile(meta_zip) as z:
    json_name = next(n for n in z.namelist() if n.endswith(".json"))
    data = json.load(z.open(json_name))

# 2. Group photo IDs by species, keeping only the species we want.
species_of = {c["id"]: c["name"].lower() for c in data["categories"]}
photos = {img["id"]: img for img in data["images"]}
by_species = {}
for ann in data["annotations"]:
    sp = species_of[ann["category_id"]]
    if sp in WANT:
        by_species.setdefault(sp, set()).add(ann["image_id"])

# 3. Pick photos (seed 42 = the same pick every run).
random.seed(42)
todo = []
for sp in WANT:
    ids = sorted(by_species.get(sp, []))
    limit = WANT[sp]
    if limit is not None and len(ids) > limit:
        ids = sorted(random.sample(ids, limit))
    print(f"{sp:8s} {len(by_species.get(sp, [])):>7,} in dataset -> taking {len(ids):,}")
    todo += [(sp, photos[i]) for i in ids]


def relative_path(img):
    """Photo path inside the dataset's public/ folder."""
    rel = img["file_name"].lstrip("/")
    for prefix in ("islandconservationcameratraps/", "public/"):
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
    return rel


# 4. Save the list of chosen photos (for splitting by camera and tagging day/night later).
with open(os.path.join(OUT, "island_photos.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["species", "file", "location", "datetime"])
    for sp, img in todo:
        w.writerow([sp, os.path.join(sp, relative_path(img)), img.get("location", ""), img.get("datetime", "")])


# 5. Download the photos, 8 at a time.
def fetch(item):
    sp, img = item
    rel = relative_path(img)
    dest = os.path.join(OUT, sp, rel)
    if os.path.exists(dest):
        return "skipped"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        urllib.request.urlretrieve(BASE + "public/" + urllib.parse.quote(rel), dest + ".part")
        os.replace(dest + ".part", dest)
        return "ok"
    except Exception as e:
        return f"failed {rel}: {e}"


done = failed = 0
with ThreadPoolExecutor(WORKERS) as pool:
    for result in pool.map(fetch, todo):
        done += 1
        if result.startswith("failed"):
            failed += 1
            print(" ", result)
        if done % 250 == 0 or done == len(todo):
            print(f"  {done:,}/{len(todo):,} photos done")

print(f"Finished. {failed} failed" + (" - run the script again to retry them." if failed else "."))
