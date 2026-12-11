#!/usr/bin/env python3
"""Download the missing WildObs photos slowly, so the ALA server doesn't block you.

Uses the photo lists get_wildobs.py already saved (wildobs_<species>.csv).
Downloads ONE photo at a time with a short pause, and when the server says
"429 Too Many Requests" it waits (longer each time) and tries the same photo again.

By default it stops at 800 photos per species (cat, fox, pig, rabbit), counting the
ones you already have. That's plenty for a test set. Use --per-species 0 for all.

Run (standard Python is fine, no extra packages):
  nohup /usr/bin/python3 get_wildobs_slow.py > ~/wildobs_slow.log 2>&1 &
  tail -f ~/wildobs_slow.log          (Ctrl+C only stops the watching)
Safe to stop and re-run: photos you already have are skipped.
"""
import argparse
import csv
import os
import random
import socket
import sys
import time
import urllib.error
import urllib.request

OUT = os.environ.get("OUT", "/mnt/d/feral_data/wildobs")
UA = "feral-finder-student-project/1.0 (camera-trap research; Python urllib)"


def planned_path(row, species):
    lf = (row.get("local_file") or "").strip()
    if lf:
        return lf
    state = (row.get("stateProvince") or "unknown").strip().replace(" ", "_") or "unknown"
    img_id = (row.get("images") or "").strip()
    return os.path.join(OUT, species, state, f"{img_id}.jpg") if img_id else ""


def fetch(url, dest, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if len(data) < 1000:
        raise ValueError(f"file too small ({len(data)} bytes)")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)  # only appears under its real name once complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-species", type=int, default=800,
                    help="photos to have per species in total (0 = all)")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between photos")
    ap.add_argument("--species", default="cat,fox,pig,rabbit")
    args = ap.parse_args()

    strikes = 0  # 429s in a row, so each wait gets longer
    grand_new = 0
    for species in args.species.split(","):
        csv_path = os.path.join(OUT, f"wildobs_{species}.csv")
        if not os.path.exists(csv_path):
            print(f"{species}: no photo list at {csv_path}, skipping", flush=True)
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("imageUrl") or "").strip()]
        jobs, have = [], 0
        for r in rows:
            dest = planned_path(r, species)
            if not dest:
                continue
            if os.path.exists(dest):
                have += 1
            else:
                jobs.append((r["imageUrl"].strip(), dest))
        random.Random(42).shuffle(jobs)  # a fair mix of states and sites, same every run
        need = len(jobs) if args.per_species == 0 else max(0, args.per_species - have)
        jobs = jobs[:need]
        print(f"\n{species}: have {have:,}, downloading {len(jobs):,} more "
              f"(list has {len(rows):,})", flush=True)

        new = failed = 0
        for i, (url, dest) in enumerate(jobs, 1):
            tries = 0
            while True:
                try:
                    fetch(url, dest)
                    new += 1
                    strikes = 0
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (429, 503):
                        strikes += 1
                        ra = e.headers.get("Retry-After") if e.headers else None
                        wait = int(ra) if ra and ra.isdigit() else min(600, 30 * 2 ** (strikes - 1))
                        print(f"    server says slow down ({e.code}); waiting {wait}s", flush=True)
                        time.sleep(wait)
                        continue
                    failed += 1
                    print(f"    skipped (HTTP {e.code}): {url}", flush=True)
                    break
                except (urllib.error.URLError, socket.timeout, TimeoutError,
                        ConnectionError, ValueError) as e:
                    tries += 1
                    if tries >= 3:
                        failed += 1
                        print(f"    skipped after 3 tries ({e}): {url}", flush=True)
                        break
                    time.sleep(10)
            time.sleep(args.delay)
            if i % 50 == 0 or i == len(jobs):
                print(f"    {i:,}/{len(jobs):,}  (new {new:,}, skipped {failed:,})", flush=True)
        grand_new += new
        print(f"{species}: done. Now have {have + new:,} photos.", flush=True)

    print(f"\nFinished. Downloaded {grand_new:,} new photos.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run again any time to carry on.")
