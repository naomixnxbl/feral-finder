#!/usr/bin/env python3
"""Download UNSW Predators camera-trap photos (Myall Lakes, NSW) from LILA BC.

The full set is ~131,800 photos (~90 GB), too big for your D: drive, so this takes
  - every fox photo (~4,400), and
  - a random 1,000 of each other animal (dingo, quoll, goanna, possum),
about 6 GB in total. Photos are saved by species, then by camera site:
  /mnt/d/feral_data/unsw_predators/<species>/<project>/<site>/<camera>/<photo>.JPG
and a list of the chosen photos (species, site, date/time) goes to unsw_photos.csv.

Run in Ubuntu:   python3 get_unsw_predators.py
Safe to re-run: photos you already have are skipped.
Licence: CDLA-Permissive. Credit "UNSW Predators, LILA BC" in your README.
"""
import csv
import json
import os
import random
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

OUT = os.environ.get("OUT", "/mnt/d/feral_data/unsw_predators")
BASE = os.environ.get("BASE", "https://lilawildlife.blob.core.windows.net/lila-wildlife/unsw-predators/")
KEEP_ALL = {"fox"}   # download every photo of these species
SAMPLE = 1000        # photos to take of every other species
WORKERS = 8          # photos downloaded at the same time

os.makedirs(OUT, exist_ok=True)

# 1. Get the label file (1.7 MB): which animal is in each photo, and which camera took it.
meta_zip = os.path.join(OUT, "unsw-predators.json.zip")
if not os.path.exists(meta_zip):
    print("Downloading the label file ...")
    urllib.request.urlretrieve(BASE + "unsw-predators.json.zip", meta_zip)
with zipfile.ZipFile(meta_zip) as z:
    json_name = next(n for n in z.namelist() if n.endswith(".json"))
    data = json.load(z.open(json_name))

# 2. Group photo IDs by species.
species_of = {c["id"]: c["name"].lower() for c in data["categories"]}
photos = {img["id"]: img for img in data["images"]}
by_species = {}
for ann in data["annotations"]:
    by_species.setdefault(species_of[ann["category_id"]], set()).add(ann["image_id"])

# 3. Pick photos: all foxes, a fixed random sample of the rest (seed 42 = same pick every run).
random.seed(42)
todo = []
for sp, ids in sorted(by_species.items()):
    ids = sorted(ids)
    if sp not in KEEP_ALL and len(ids) > SAMPLE:
        ids = sorted(random.sample(ids, SAMPLE))
    print(f"{sp:10s} {len(by_species[sp]):>7,} in dataset -> taking {len(ids):,}")
    todo += [(sp, photos[i]) for i in ids]


def relative_path(img):
    """Photo path inside the dataset's images/ folder."""
    rel = img["file_name"].lstrip("/")
    for prefix in ("unsw-predators/", "images/"):
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
    return rel


# 4. Save the list of chosen photos (used later for splitting by site and tagging day/night).
with open(os.path.join(OUT, "unsw_photos.csv"), "w", newline="") as f:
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
        urllib.request.urlretrieve(BASE + "images/" + urllib.parse.quote(rel), dest + ".part")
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
