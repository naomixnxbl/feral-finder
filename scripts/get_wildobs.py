#!/usr/bin/env python3
"""Download WildObs camera-trap photos of feral animals from the Atlas of Living Australia.

These are your AUSTRALIAN TEST photos: pigs (Qld, NSW, Vic), rabbits (NSW, Vic),
foxes and cats. Photos are saved by species, then by state:
  /mnt/d/feral_data/wildobs/<species>/<state>/<image id>.jpg
and every photo's details (species, state, place, date, licence, photographer)
go into wildobs_<species>.csv next to them. Keep those CSVs: the photos are
CC BY-NC, so you must credit each photo's creator and not use them commercially.

One-time setup in Ubuntu:
  pip install --break-system-packages galah-python
Run:
  python3 get_wildobs.py
It asks for the email you registered at ala.org.au.
Safe to re-run: photos you already have are skipped.
"""
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import galah
import pandas as pd

OUT = os.environ.get("OUT", "/mnt/d/feral_data/wildobs")
SPECIES = {                       # folder name: scientific name
    "pig": "Sus scrofa",
    "rabbit": "Oryctolagus cuniculus",
    "fox": "Vulpes vulpes",
    "cat": "Felis catus",
}
# WildObs is data provider dp5214 on the ALA. Two spellings of the field, tried in order.
PROVIDER_FILTERS = ["dataProviderUid=dp5214", "data_provider_uid=dp5214"]
WORKERS = 8                       # photos downloaded at the same time
EXT = {"image/jpeg": "jpg", "image/jpg": "jpg", "image/png": "png", "image/gif": "gif"}


def safe(text):
    """Turn a state name into a folder name."""
    text = str(text) if isinstance(text, str) and text.strip() else "unknown_state"
    return text.strip().replace(" ", "_").replace("/", "-")


def fetch(row):
    dest = row["local_file"]
    if os.path.exists(dest):
        return "skipped"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        urllib.request.urlretrieve(row["imageUrl"], dest + ".part")
        os.replace(dest + ".part", dest)
        return "ok"
    except Exception as e:
        return f"failed {row['imageUrl']}: {e}"


def main():
    email = os.environ.get("ALA_EMAIL") or input("Email you registered at ala.org.au: ").strip()
    galah.galah_config(atlas="Australia", email=email)
    os.makedirs(OUT, exist_ok=True)

    # 1. Find which spelling of the WildObs filter works, and show how many records each animal has.
    provider = None
    for pf in PROVIDER_FILTERS:
        try:
            n = int(galah.atlas_counts(taxa="Sus scrofa", filters=[pf, "multimedia=Image"])["totalRecords"][0])
        except Exception:
            continue
        if n > 0:
            provider = pf
            break
    if provider is None:
        raise SystemExit("Couldn't filter to WildObs on the ALA. Copy this message to Claude.")

    print("WildObs records with photos:")
    for name, sci in SPECIES.items():
        n = int(galah.atlas_counts(taxa=sci, filters=[provider, "multimedia=Image"])["totalRecords"][0])
        print(f"  {name:7s} {n:>6,}")

    # 2. For each animal: get the photo list (slow: the ALA is asked about each photo), save it, download.
    for name, sci in SPECIES.items():
        csv_path = os.path.join(OUT, f"wildobs_{name}.csv")
        if os.path.exists(csv_path):
            print(f"\n{name}: using the saved photo list {csv_path}")
            df = pd.read_csv(csv_path)
        else:
            print(f"\n{name}: getting the photo list from the ALA (this can take 10-30 minutes) ...")
            df = None
            for fields in (["basic", "media", "stateProvince", "locationID"], ["basic", "media", "stateProvince"], None):
                try:
                    df = galah.atlas_media(taxa=sci, filters=[provider, "multimedia=Image"], fields=fields,
                                           multimedia="images", collect=False, progress_bar=False)
                    break
                except Exception as e:
                    print(f"  (retrying with fewer columns: {e})")
            if df is None or df.empty:
                print("  no photos found, skipping")
                continue
            df = df[df["imageUrl"].astype(str).str.contains("://", regex=False)].copy()
            state_col = df["stateProvince"] if "stateProvince" in df.columns else pd.Series("", index=df.index)
            df["local_file"] = [
                os.path.join(OUT, name, safe(st), f"{img}.{EXT.get(mt, 'jpg')}")
                for st, img, mt in zip(state_col, df["images"], df["mimeType"])
            ]
            df.to_csv(csv_path, index=False)
            print(f"  saved the photo list: {csv_path}")

        rows = df.to_dict("records")
        print(f"  downloading {len(rows):,} photos ...")
        done = failed = 0
        with ThreadPoolExecutor(WORKERS) as pool:
            for result in pool.map(fetch, rows):
                done += 1
                if result.startswith("failed"):
                    failed += 1
                    print("   ", result)
                if done % 250 == 0 or done == len(rows):
                    print(f"    {done:,}/{len(rows):,} done")
        print(f"  {name}: {failed} failed" + (" - re-run the script to retry." if failed else "."))

    print("\nFinished. Photos are in", OUT)


if __name__ == "__main__":
    main()
