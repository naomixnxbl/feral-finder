"""Make a test zip for the web app from your test photos, grouped by camera like a real SD card.

Takes a few photos of each animal from the UNSW and WildObs test samples (photos the
model never trained on) and puts them in one folder per camera. Each file name starts
with what's really in the photo (fox_, dog_, native_ ...) so you can check the report.

Usage:
  python scripts/make_demo_zip.py                 # 6 per animal per dataset, about 40 photos
  python scripts/make_demo_zip.py --per 20
"""
import argparse
import csv
import random
import re
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--per", type=int, default=6, help="photos per animal per dataset")
ap.add_argument("--out", default="/mnt/c/Users/naomi/Downloads/feral_demo_card.zip")
ap.add_argument("--sample-csv", default=str(Path.home() / "feral_test_sample.csv"))
args = ap.parse_args()

with open(args.sample_csv, newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["dataset"] in ("unsw", "wildobs")]
rng = random.Random(7)
groups = {}
for r in rows:
    groups.setdefault((r["dataset"], r["label"]), []).append(r)

picked = []
for key in sorted(groups):
    rs = groups[key]
    rng.shuffle(rs)
    picked += rs[: args.per]

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    for r in picked:
        cam = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{r['dataset']}_{r['site']}").strip("_")
        src = Path(r["sample_path"])
        z.write(src, f"{cam}/{r['label']}_{src.name}")
print(f"{len(picked)} photos from {len({(r['dataset'], r['site']) for r in picked})} cameras -> {out}")
