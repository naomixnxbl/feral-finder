"""Check which feral finder downloads are finished.

Usage (from your project folder):
    python check_feral_data.py            # looks in ./data
    python check_feral_data.py D:/feral/data

It prints, for each dataset folder: zips (with size vs expected), half-finished
downloads, and how many images are unzipped, split by sub-folder (species or site).
Paste the output back into the chat.
"""
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PARTIAL_EXT = {".part", ".crdownload", ".tmp", ".download", ".partial"}

# Expected zip sizes from the 5 Dec data check (bytes, approximate).
EXPECTED_ZIPS = {
    "data.zip": 12e9,              # QCIF
    "YOLO_Datasets.zip": 10.7e6,   # ACTD labels
    "COCO_Files.zip": 1.1e6,       # ACTD boxes
    "CN_Datasets.zip": 4.75e9,     # ACTD crops
    "RAW_Datasets.zip": 15.5e9,    # ACTD full frames
}

# Rough image counts the data plan expects once everything is in.
EXPECTED_IMAGES = {
    "qcif": "about 8,000 (1,000 x 8 species)",
    "actd": "about 22,000 crops (estimate) + RAW frames",
    "unsw": "about 8,400 (every fox ~4,400 + 1,000 each of dingo, quoll, goanna, possum)",
    "island": "about 14,000 (rabbit ~8,556, pig ~2,588, cat 3,000)",
    "wildobs": "up to ~4,600 (pig 2,832, rabbit 870, fox 407, cat 471)",
}


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def check_dataset(folder: Path):
    zips, partials = [], []
    images = Counter()
    csvs = []
    total = 0
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        size = p.stat().st_size
        total += size
        ext = p.suffix.lower()
        if ext == ".zip":
            zips.append((p, size))
        elif ext in PARTIAL_EXT:
            partials.append((p, size))
        elif ext in IMAGE_EXT:
            rel = p.relative_to(folder).parts
            group = rel[0] if len(rel) > 1 else "(top level)"
            images[group] += 1
        elif ext == ".csv":
            csvs.append(p)

    print(f"\n=== {folder.name}  ({human(total)} on disk)")
    key = next((k for k in EXPECTED_IMAGES if k in folder.name.lower()), None)
    if key:
        print(f"    expected: {EXPECTED_IMAGES[key]}")

    for p, size in sorted(zips):
        exp = EXPECTED_ZIPS.get(p.name)
        if exp:
            ok = size >= 0.98 * exp
            flag = "OK" if ok else f"INCOMPLETE? expected ~{human(exp)}"
        else:
            flag = ""
        print(f"    zip  {p.name:<28} {human(size):>10}  {flag}")
    for p, size in partials:
        print(f"    PARTIAL DOWNLOAD  {p.name}  {human(size)}  -> still downloading or failed")

    n_img = sum(images.values())
    print(f"    images unzipped: {n_img:,}")
    for group, n in images.most_common(15):
        print(f"      {group:<30} {n:,}")
    if len(images) > 15:
        print(f"      ... and {len(images) - 15} more folders")
    for c in csvs[:5]:
        try:
            rows = sum(1 for _ in c.open(encoding="utf-8", errors="ignore")) - 1
        except OSError:
            rows = "?"
        print(f"    csv  {c.relative_to(folder)}  ({rows} rows)")
    if not zips and n_img == 0 and not partials:
        print("    EMPTY: nothing downloaded here yet")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    if not root.exists():
        sys.exit(f"Folder not found: {root.resolve()}  (pass your data folder as an argument)")
    print(f"Checking {root.resolve()}")
    folders = [d for d in sorted(root.iterdir()) if d.is_dir()]
    if not folders:
        check_dataset(root)
    for d in folders:
        check_dataset(d)
    free = None
    try:
        import shutil
        free = shutil.disk_usage(root).free
    except OSError:
        pass
    if free is not None:
        print(f"\nFree disk space: {human(free)}  (everything unzipped needs ~65 GB incl. ACTD RAW)")


if __name__ == "__main__":
    main()
