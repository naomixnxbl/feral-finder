"""
Feral finder run 2: pick 200 UNSW photos, cut out the animals, zip them for Kaggle.

What it does
  1. Picks photos from the UNSW pool that was kept aside (never used for testing):
     40 each of dingo, fox, goanna, possum and quoll = 200. They're spread over as many
     cameras as possible, and at least 30 minutes apart, so they aren't near-copies.
     The first 10 of each animal make the "50 photos" version.
  2. Runs MegaDetector on them to find the animal (about 20 minutes on a laptop).
     If it stops halfway, run the script again and it carries on.
  3. Cuts the animal out with the same code compare_with_speciesnet.py uses.
  4. Makes one small zip for Kaggle, and a preview picture for you to check.

It also checks for "neighbour" cameras: if a pool camera and a test camera stand at the
same station, the model could be tested on a spot it already trained on. It uses stations
with no test camera first, and prints how many test photos have to be left out.

Usage
  python pack_unsw_fewshot.py --dry-run    # only pick and print, takes seconds
  python pack_unsw_fewshot.py              # the whole thing
"""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PER_SPECIES = 40        # 5 animals x 40 = 200
SPARE = 10              # extra photos per animal, in case MegaDetector finds nothing in some
SMALL = 10              # the first 10 of each animal = the "50 photos" version
MAX_PER_SITE = 10       # per animal, so one camera can't fill the whole set
GAP_MIN = 30
BOX_THRESHOLD = 0.2     # same as compare_with_speciesnet.py

ROOT = Path(os.environ.get("FERAL_ROOT", "/mnt/d/feral_data"))
SAMPLE_CSV = Path.home() / "feral_test_sample.csv"


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def station(site):
    return site.split("#")[0]


def when(r):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(r.get("datetime", "")[:19], fmt)
        except ValueError:
            pass
    return None


def pick(rows, test_stations, want):
    """Up to `want` photos of one animal, one camera at a time, clean stations first."""
    chosen, per_site, times = [], Counter(), defaultdict(list)

    def go(rs, cap, gap):
        by_site = defaultdict(list)
        for r in sorted(rs, key=lambda r: h(r["path"])):
            by_site[r["site"]].append(r)
        sites = sorted(by_site, key=h)
        while len(chosen) < want and any(by_site.values()):
            for s in sites:
                if len(chosen) >= want:
                    return
                if per_site[s] >= cap:
                    by_site[s] = []
                while by_site[s]:
                    r = by_site[s].pop(0)
                    t = when(r)
                    if r in chosen or (gap and t and any(abs((t - u).total_seconds()) < gap * 60 for u in times[s])):
                        continue
                    chosen.append(r)
                    per_site[s] += 1
                    if t:
                        times[s].append(t)
                    break

    clean = [r for r in rows if station(r["site"]) not in test_stations]
    go(clean, MAX_PER_SITE, GAP_MIN)
    go(rows, MAX_PER_SITE, GAP_MIN)
    go(rows, want, 0)               # last resort, only if we're still short
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with (ROOT / "photos.csv").open(newline="", encoding="utf-8") as f:
        pool = [r for r in csv.DictReader(f) if r["dataset"] == "unsw" and r["split"] == "fewshot_pool"]
    if not SAMPLE_CSV.exists():
        sys.exit(f"Can't find {SAMPLE_CSV} (the list of test photos). Send Claude this message.")
    with SAMPLE_CSV.open(newline="", encoding="utf-8") as f:
        test = [r for r in csv.DictReader(f) if r["dataset"] == "unsw"]
    if not pool or not test:
        sys.exit(f"Expected UNSW photos in both files, found {len(pool)} pool and {len(test)} test. Send Claude this message.")
    same_cam = {r["site"] for r in pool} & {r["site"] for r in test}
    if same_cam:
        sys.exit(f"These cameras are in both the pool and the test: {sorted(same_cam)[:5]}. Stop and send Claude this message.")
    test_stations = {station(r["site"]) for r in test}

    species = sorted({r["species_orig"] for r in pool})
    picked = {sp: pick([r for r in pool if r["species_orig"] == sp], test_stations, PER_SPECIES + SPARE) for sp in species}

    print(f"UNSW pool: {len(pool):,} photos. Test sample: {len(test):,} photos.")
    print("Camera names look like: " + ", ".join(sorted({r["site"] for r in pool})[:4]))
    print(f"\nPicked (including {SPARE} spares per animal)")
    for sp in species:
        rs = picked[sp]
        near = sum(station(r["site"]) in test_stations for r in rs)
        cams, night = len({r["site"] for r in rs}), sum(r["daynight"] == "night" for r in rs)
        print(f"  {sp:<8} {len(rs):>3} photos from {cams:>2} cameras, {night:>2} at night,"
              f" {near:>2} from a station that also has a test camera")
    used = {station(r["site"]) for rs in picked.values() for r in rs}
    left = [r for r in test if station(r["site"]) not in used]
    print(f"\nUNSW test photos at stations the model won't have seen: {len(left):,} of {len(test):,}")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["label"] for r in left).items())))
    if args.dry_run:
        print("\nDry run: nothing written.")
        return

    # ---- MegaDetector
    out_dir = ROOT / "kaggle_pack"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for rs in picked.values() for r in rs]
    paths = {}
    for r in todo:
        p = Path(r["path"])
        paths[r["path"]] = str(p if p.is_absolute() else ROOT / p)
    lost = [p for p in paths.values() if not Path(p).exists()]
    if lost:
        sys.exit(f"{len(lost)} photos are missing, e.g. {lost[0]}. Is the D: drive connected?")
    listing = out_dir / "unsw200_files.txt"
    listing.write_text("\n".join(paths.values()) + "\n", encoding="utf-8")
    boxes_json = out_dir / "unsw200_boxes.json"
    print(f"\nFinding the animals with MegaDetector ({len(todo)} photos, about 20 minutes) ...", flush=True)
    cmd = os.environ.get("FERAL_DETECTOR", f"{sys.executable} -m speciesnet.scripts.run_model").split()
    subprocess.run(cmd + ["--detector_only", "--bypass_prompts", "--filepaths_txt", str(listing),
                          "--predictions_json", str(boxes_json)], check=True)
    found = {e["filepath"]: e for e in json.loads(boxes_json.read_text(encoding="utf-8"))["predictions"]}

    # ---- cut out, zip
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compare_with_speciesnet import best_box, cut   # same cutting code as the test
    out_rows, thumbs = [], []
    zpath = out_dir / "feral_crops_unsw200.zip"
    tmp = zpath.with_suffix(".part")
    print("\nCutting out the animals ...", flush=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for sp in species:
            n = 0
            for r in picked[sp]:
                if n == PER_SPECIES:
                    break
                p = paths[r["path"]]
                box = best_box(found.get(p, {}), BOX_THRESHOLD)
                crop = cut(p, box[1]) if box else None
                if crop is None:
                    continue
                n += 1
                arc = f"crops_unsw/{r['label']}/unsw_{sp}_{n:02d}_{h(r['path'])[:8]}.jpg"
                buf = io.BytesIO()
                crop.save(buf, "JPEG", quality=90)
                z.writestr(arc, buf.getvalue())
                out_rows.append(dict(crop=arc, label=r["label"], split="train", dataset="unsw", source=r["path"],
                                     site=r["site"], region=r["region"], daynight=r["daynight"],
                                     datetime=r.get("datetime", ""), box=" ".join(f"{v:.4f}" for v in box[1]),
                                     species=sp, station=station(r["site"]), rank=n))
                if n <= SMALL:
                    thumbs.append((sp, n, crop))
            print(f"  {sp:<8} {n} crops" + ("" if n == PER_SPECIES else f"  <- fewer than {PER_SPECIES}, tell Claude"))
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
        z.writestr("unsw_crops.csv", buf.getvalue())
    tmp.replace(zpath)
    (out_dir / "unsw200_crops.csv").write_text(buf.getvalue(), encoding="utf-8")

    from PIL import Image, ImageDraw
    side = 150
    sheet = Image.new("RGB", (SMALL * side, len(species) * (side + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for sp, n, crop in thumbs:
        c = crop.copy()
        c.thumbnail((side - 6, side - 6))
        x, y = (n - 1) * side, species.index(sp) * (side + 16)
        if n == 1:
            d.text((4, y + 2), sp, fill="black")
        sheet.paste(c, (x + 3, y + 16))
    sheet.save(out_dir / "unsw200_preview.jpg", quality=88)
    print(f"\nZip for Kaggle: {zpath}  ({zpath.stat().st_size / 1e6:.1f} MB, {len(out_rows)} crops)")
    print(f"Preview to check: {out_dir / 'unsw200_preview.jpg'}")


if __name__ == "__main__":
    main()
