#!/usr/bin/env python3
"""Build photos.csv: one row per photo across every feral finder dataset.

Columns
  path         photo path, relative to the data folder (ACTD: the full frame)
  crop_path    ACTD only: the cropped animal (for training your classifier)
  dataset      qcif, actd, unsw, island, wildobs
  region       Qld, Vic, NSW, a state for WildObs, a country for Island Conservation
  site         camera site (ACTD: "camera-day" = camera model + photo size + date,
               because ACTD has no site IDs)
  datetime     when the photo was taken, if known
  species_orig the dataset's own species name
  label        cat, fox, rabbit, pig, dog, other_introduced, native, mixed
               (mixed = ACTD's lumped groups like "Small animals": leave out of training)
  feral        yes if label is cat, fox, rabbit or pig
  daynight     day, night (greyscale infrared) or unknown
  split        train, val, test, fewshot_pool (UNSW photos kept for the 0/50/200 test),
               dup_of_qcif (WildObs photos that are also in QCIF; leave them out)
  group        ACTD sub-set (1_Terrestrial..., 2_Region..., 3_Feral...)
  licence, creator   WildObs only (CC BY-NC: credit each creator)

Usage (inside feral-env):
  python build_photos_csv.py                 # writes /mnt/d/feral_data/photos.csv
  python build_photos_csv.py --sample 200    # also copies up to 200 test photos per
                                             # dataset and label to ~/feral_test_sample
Safe to re-run: it caches what it learns about each photo in photo_info_cache.csv.
"""
import argparse
import csv
import hashlib
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("FERAL_ROOT", "/mnt/d/feral_data")).absolute()
IMG_EXT = {".jpg", ".jpeg", ".png"}
LABELS = ["cat", "fox", "rabbit", "pig", "dog", "other_introduced", "native", "not_animal", "mixed"]
FERAL = {"cat", "fox", "rabbit", "pig"}
COLUMNS = ["path", "crop_path", "dataset", "region", "site", "datetime", "species_orig",
           "label", "feral", "daynight", "split", "group", "licence", "creator"]

# ---------------------------------------------------------------- labels
OTHER_INTRODUCED_WORDS = {
    "cattle", "cow", "cows", "bos", "deer", "cervus", "dama", "axis", "hare", "hares",
    "lepus", "blackbird", "starling", "starlings", "sturnus", "goat", "goats", "capra",
    "horse", "horses", "equus", "sheep", "ovis", "camel", "myna", "sparrow", "passer",
}
OTHER_INTRODUCED_PHRASES = ["black rat", "rattus rattus", "house mouse", "mus musculus",
                            "turdus merula", "common myna"]


def to_label(species, dataset="", group=""):
    """Map a dataset's species name to the shared label list."""
    s = re.sub(r"[_\-/\\.]+", " ", species.lower()).strip()
    words = set(re.findall(r"[a-z]+", s))
    # ACTD lumps some species into groups ("Large animals", "Small animals", "Others").
    # Those can hide feral animals (deer, rabbits, rats...), so they are "mixed" and
    # left out of training and scoring.
    if dataset == "actd" and words & {"large", "mid", "sized", "small", "others", "other"}:
        return "mixed"
    if words & {"human", "humans", "person", "people", "vehicle", "car", "empty", "blank",
                "nothing", "unknown", "homo"}:
        return "not_animal"
    # native animals whose names contain a pest word (flying fox, native cat, ...)
    if words & {"flying", "native", "bandicoot", "bilby", "quoll", "possum", "wallaby",
                "kangaroo", "rat kangaroo", "bettong", "potoroo"}:
        return "native"
    if words & {"cattle", "cow", "cows", "bos"}:
        return "other_introduced"
    if words & {"felis", "cat", "cats"}:
        return "cat"
    if words & {"vulpes", "fox", "foxes"}:
        return "fox"
    if words & {"oryctolagus", "rabbit", "rabbits"}:
        return "rabbit"
    if words & {"sus", "pig", "pigs", "boar"}:
        return "pig"
    if words & {"canis", "dingo", "dingoes", "dog", "dogs"}:
        return "dog"
    if words & OTHER_INTRODUCED_WORDS or any(p in s for p in OTHER_INTRODUCED_PHRASES):
        return "other_introduced"
    return "native"


def bucket(key, salt=""):
    return int(hashlib.md5((salt + key).encode()).hexdigest(), 16) % 100


# ---------------------------------------------------------------- per-photo info
def photo_info(rel):
    """Return (daynight, datetime, camera model, width, height) for one photo."""
    p = ROOT / rel
    try:
        im = Image.open(p)
        w, h = im.size
        dt, model = "", ""
        try:
            ex = im.getexif()
            model = str(ex.get(0x0110, "")).replace("\x00", "").strip()
            dt = str(ex.get_ifd(0x8769).get(0x9003, "") or ex.get(0x0132, "")).strip()
        except Exception:
            pass
        im.draft("RGB", (96, 96))  # fast: decode a small version only
        b = im.convert("RGB").resize((32, 32)).tobytes()
        colour = sum(abs(b[i] - b[i + 1]) + abs(b[i + 1] - b[i + 2])
                     for i in range(0, len(b), 3)) / (2 * len(b) / 3)
        daynight = "night" if colour < 4 else "day"
        return daynight, dt, model, w, h
    except Exception:
        return "unknown", "", "", 0, 0


def load_cache(path):
    cache = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cache[r["path"]] = (r["daynight"], r["datetime"], r["model"],
                                    int(r["width"] or 0), int(r["height"] or 0))
    return cache


def save_cache(path, cache):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "daynight", "datetime", "model", "width", "height"])
        for k, v in cache.items():
            w.writerow([k, *v])
    tmp.replace(path)


def fill_info(rels, cache, cache_path, workers=8):
    todo = [r for r in rels if r not in cache]
    if not todo:
        return
    print(f"Reading {len(todo):,} photos for day/night and time "
          f"(cached: {len(rels) - len(todo):,}). This is the slow part.", flush=True)
    start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i, (rel, info) in enumerate(zip(todo, pool.map(photo_info, todo)), 1):
            cache[rel] = info
            if i % 2000 == 0 or i == len(todo):
                rate = i / (time.time() - start)
                left = (len(todo) - i) / rate / 60 if rate else 0
                print(f"  {i:,}/{len(todo):,}  ({rate:.0f} photos/s, ~{left:.0f} min left)",
                      flush=True)
                save_cache(cache_path, cache)


# ---------------------------------------------------------------- datasets
def list_images(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def rel(p):
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:  # photo stored outside the data folder: keep the full path
        return p.as_posix()


def build_qcif():
    rows = []
    base = ROOT / "qcif"
    for p in list_images(base):
        species = p.parent.name
        rows.append(dict(path=rel(p), dataset="qcif", region="Qld", site="",
                         species_orig=species, label=to_label(species), split="test"))
    return rows


def build_actd():
    rows = []
    raw, crops = ROOT / "actd_raw", ROOT / "actd_crops"
    for p in list_images(raw):
        r = p.relative_to(raw)
        group = r.parts[0]
        species = r.parts[1] if len(r.parts) > 2 else p.parent.name
        crop = crops / r
        rows.append(dict(path=rel(p), crop_path=rel(crop) if crop.exists() else "",
                         dataset="actd", region="Vic", group=group, species_orig=species,
                         label=to_label(species, "actd", group)))
    return rows


def read_csv(path):
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def build_unsw():
    rows, missing = [], 0
    base = ROOT / "unsw_predators"
    for r in read_csv(base / "unsw_photos.csv"):
        p = base / r["file"]
        if not p.exists():
            missing += 1
            continue
        m = re.search(r"(\d{4}-\d{2}-\d{2})__(\d{2})-(\d{2})-(\d{2})", r["file"])
        dt = r.get("datetime") or (f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}" if m else "")
        site = r["location"]
        split = "fewshot_pool" if bucket(site, "unsw") < 30 else "test"
        rows.append(dict(path=rel(p), dataset="unsw", region="NSW", site=site, datetime=dt,
                         species_orig=r["species"], label=to_label(r["species"]), split=split))
    return rows, missing


def build_island():
    rows, missing = [], 0
    base = ROOT / "island_conservation"
    for r in read_csv(base / "island_photos.csv"):
        p = base / r["file"]
        if not p.exists():
            missing += 1
            continue
        parts = r["file"].split("/")
        region = parts[1] if len(parts) > 2 else ""
        site = r["location"]
        split = "val" if bucket(site, "island") < 10 else "train"
        rows.append(dict(path=rel(p), dataset="island", region=region, site=site,
                         datetime=r.get("datetime", ""), species_orig=r["species"],
                         label=to_label(r["species"]), split=split))
    return rows, missing


def build_wildobs(qcif_ids):
    rows, missing = [], 0
    base = ROOT / "wildobs"
    for csv_path in sorted(base.glob("wildobs_*.csv")):
        for r in read_csv(csv_path):
            lf = r.get("local_file", "")
            if not lf:
                continue
            p = Path(lf)
            if not p.is_absolute():
                p = base / lf
            if not p.exists():
                missing += 1
                continue
            try:
                site = f"{float(r['decimalLatitude']):.2f},{float(r['decimalLongitude']):.2f}"
            except (ValueError, KeyError):
                site = r.get("locationID", "")
            split = "dup_of_qcif" if p.stem in qcif_ids else "test"
            rows.append(dict(path=rel(p), dataset="wildobs", region=r.get("stateProvince", ""),
                             site=site, datetime=(r.get("eventDate") or "")[:10],
                             species_orig=r.get("scientificName", ""),
                             label=to_label(r.get("scientificName", "")), split=split,
                             licence=r.get("license", ""), creator=r.get("creator", "")))
    return rows, missing


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0,
                    help="copy up to N test photos per dataset and label to ~/feral_test_sample")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not ROOT.exists():
        sys.exit(f"Data folder not found: {ROOT}")

    print("Listing photos...", flush=True)
    rows = []
    qcif = build_qcif()
    rows += qcif
    print(f"  qcif     {len(qcif):,}", flush=True)
    actd = build_actd()
    rows += actd
    print(f"  actd     {len(actd):,}", flush=True)
    missing = {}
    for name, fn in [("unsw", build_unsw), ("island", build_island)]:
        got, missing[name] = fn()
        rows += got
        print(f"  {name:<8} {len(got):,}" + (f"  ({missing[name]:,} in the CSV but not on disk)" if missing[name] else ""), flush=True)
    wild, missing["wildobs"] = build_wildobs({Path(r["path"]).stem for r in qcif})
    rows += wild
    print(f"  wildobs  {len(wild):,}" + (f"  ({missing['wildobs']:,} listed but not downloaded)" if missing["wildobs"] else ""), flush=True)

    cache_path = ROOT / "photo_info_cache.csv"
    cache = load_cache(cache_path)
    fill_info([r["path"] for r in rows], cache, cache_path, args.workers)

    # day/night + times; ACTD camera-day sites, duplicates and splits
    seen_actd = {}
    for r in rows:
        daynight, dt, model, w, h = cache.get(r["path"], ("unknown", "", "", 0, 0))
        r["daynight"] = daynight
        if r["dataset"] == "actd":
            r["datetime"] = dt
            day = dt[:10] if dt else "nodate"
            r["site"] = f"{model or 'unknown'}|{w}x{h}|{day}"
            key = (r["species_orig"].lower(), dt, model, w, h)
            if dt and key in seen_actd and seen_actd[key] != r["group"]:
                r["split"] = "duplicate"
            else:
                seen_actd.setdefault(key, r["group"])
                b = bucket(r["site"], "actd")
                r["split"] = "train" if b < 70 else ("val" if b < 80 else "test")
        r["feral"] = "unknown" if r["label"] == "mixed" else ("yes" if r["label"] in FERAL else "no")

    out = ROOT / "photos.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    print(f"\nWrote {out}  ({len(rows):,} rows)\n")

    # ---- summary: check the label mapping and the splits
    print("Species -> label (check these!)")
    mapping = Counter((r["dataset"], r.get("group", "")[:1], r["species_orig"], r["label"]) for r in rows)
    for (ds, g, sp, lab), n in sorted(mapping.items()):
        print(f"  {ds:<8}{(' g' + g) if g else '   '}  {sp[:40]:<40} -> {lab:<17} {n:>6,}")
    print("\nPhotos by dataset, split and label")
    table = Counter((r["dataset"], r["split"], r["label"]) for r in rows)
    for ds in ["qcif", "actd", "unsw", "island", "wildobs"]:
        for sp in ["train", "val", "test", "fewshot_pool", "duplicate", "dup_of_qcif"]:
            counts = {lab: table[(ds, sp, lab)] for lab in LABELS if table[(ds, sp, lab)]}
            if counts:
                print(f"  {ds:<8} {sp:<13} " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    dn = Counter((r["dataset"], r["daynight"]) for r in rows)
    print("\nDay / night")
    for ds in ["qcif", "actd", "unsw", "island", "wildobs"]:
        print(f"  {ds:<8} day {dn[(ds, 'day')]:,}  night {dn[(ds, 'night')]:,}  unknown {dn[(ds, 'unknown')]:,}")

    # ---- optional: copy a test sample for SpeciesNet / WildObs National
    if args.sample:
        dest = Path.home() / "feral_test_sample"
        rng = random.Random(42)
        picked = []
        for ds in ["actd", "unsw", "wildobs"]:
            for lab in LABELS:
                if lab in ("mixed", "not_animal"):
                    continue
                pool = [r for r in rows if r["dataset"] == ds and r["split"] == "test" and r["label"] == lab]
                rng.shuffle(pool)
                picked += pool[: args.sample]
        print(f"\nCopying {len(picked):,} test photos to {dest} ...", flush=True)
        with (dest.parent / "feral_test_sample.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_path"] + COLUMNS)
            for i, r in enumerate(picked, 1):
                src = ROOT / r["path"]
                tgt = dest / r["dataset"] / r["label"] / f"{i:05d}_{src.name}"
                tgt.parent.mkdir(parents=True, exist_ok=True)
                if not tgt.exists():
                    shutil.copy2(src, tgt)
                w.writerow([str(tgt)] + [r.get(c, "") for c in COLUMNS])
                if i % 500 == 0:
                    print(f"  {i:,}/{len(picked):,}", flush=True)
        print(f"Done. List of sampled photos: {dest.parent / 'feral_test_sample.csv'}")


if __name__ == "__main__":
    main()
