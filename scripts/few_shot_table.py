"""Feral finder: did a few NSW photos fix the new-region false alarms?

Puts SpeciesNet, run 1 (0 NSW photos), run2_50 and run2_200 side by side on the
same photos, using the compare_*.csv files from compare_with_speciesnet.py.

Fair test for UNSW: it only scores UNSW test photos from camera stations that none
of the 200 training photos came from (same rule for every model, run 1 included).

Usage:  python few_shot_table.py
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

FERAL = {"cat", "fox", "rabbit", "pig"}
MODELS = [("run1", "run 1 (0 NSW)"), ("run2_50", "run 2 (+50)"), ("run2_200", "run 2 (+200)")]
ORDER = ["unsw", "qcif", "actd", "wildobs"]
ABOUT = {"unsw": "NSW, where the new photos came from; fair stations only",
         "qcif": "north Queensland: a region none of the models trained on",
         "actd": "Victoria, home region: check nothing got worse",
         "wildobs": "all of Australia (pigs, rabbits, cats, foxes)"}


def pct(k, n):
    return f"{100 * k / n:5.1f}%" if n else "    -"


def station(site):
    return site.split("#")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/feral_data")
    ap.add_argument("--sample-csv", default=str(Path.home() / "feral_test_sample.csv"))
    args = ap.parse_args()
    root = Path(args.root)
    pred = root / "predictions"
    lines = []

    def say(t=""):
        print(t)
        lines.append(t)

    # which UNSW stations the training photos came from
    with (root / "kaggle_pack" / "unsw200_crops.csv").open(newline="", encoding="utf-8") as f:
        train_st = {r["station"] for r in csv.DictReader(f)}
    with Path(args.sample_csv).open(newline="", encoding="utf-8") as f:
        site_of = {Path(r["sample_path"]).name: r["site"] for r in csv.DictReader(f) if r["dataset"] == "unsw"}

    runs = {}
    for key, _ in MODELS:
        p = pred / f"compare_{key}.csv"
        if not p.exists():
            say(f"Missing {p.name}: run compare_with_speciesnet.py for {key} first.")
            continue
        with p.open(newline="", encoding="utf-8") as f:
            runs[key] = {r["filepath"]: r for r in csv.DictReader(f)}
    if "run1" not in runs:
        return
    base = list(runs["run1"].values())

    def keep(r):
        if r["dataset"] != "unsw":
            return True
        s = site_of.get(Path(r["filepath"]).name)
        return s is not None and station(s) not in train_st

    unsw_all = [r for r in base if r["dataset"] == "unsw"]
    unsw_kept = [r for r in unsw_all if keep(r)]
    unmatched = sum(Path(r["filepath"]).name not in site_of for r in unsw_all)
    say(f"UNSW: scoring {len(unsw_kept)} of {len(unsw_all)} test photos (left out: photos from the "
        f"{len(train_st)} stations used for training" + (f"; {unmatched} not found in the sample list" if unmatched else "") + ")")
    for key in runs:
        if key != "run1" and set(runs[key]) != set(runs["run1"]):
            say(f"WARNING: {key} wasn't run on exactly the same photos as run 1. Tell Claude.")

    def score(rows, col):
        out = []
        for group in (None, FERAL, {"native"}, {"dog"}):
            g = rows if group is None else [r for r in rows if r["truth"] in group]
            hit = (lambda r: r[col] == r["truth"]) if group is None else (lambda r: r[col] in FERAL)
            out.append(pct(sum(hit(r) for r in g), len(g)))
        return out

    for ds in ORDER:
        paths = [r["filepath"] for r in base if r["dataset"] == ds and keep(r)]
        if not paths:
            continue
        say(f"\n{ds.upper()}: {len(paths):,} photos ({ABOUT[ds]})")
        say(f"  {'':<16}{'right':>8}{'feral caught':>14}{'false alarms:':>15}{'':>11}")
        say(f"  {'':<16}{'':>8}{'':>14}{'natives':>15}{'dog/dingo':>11}")
        rows = [runs["run1"][p] for p in paths]
        a, b, c, d = score(rows, "speciesnet")
        say(f"  {'SpeciesNet':<16}{a:>8}{b:>14}{c:>15}{d:>11}")
        for key, label in MODELS:
            if key in runs:
                a, b, c, d = score([runs[key][p] for p in paths], "yours")
                say(f"  {label:<16}{a:>8}{b:>14}{c:>15}{d:>11}")

        if ds in ("unsw", "qcif"):
            say("  False alarms per animal (what still sets off an alert)")
            sp = sorted({r["species"] for r in rows if r["truth"] in ("native", "dog")})
            say(f"    {'':<14}" + "".join(f"{s[:13]:>14}" for s in sp))
            for key, label in MODELS:
                if key in runs:
                    rs = [runs[key][p] for p in paths]
                    cells = []
                    for s in sp:
                        g = [r for r in rs if r["species"] == s]
                        cells.append(pct(sum(r["yours"] in FERAL for r in g), len(g)))
                    say(f"    {label:<14}" + "".join(f"{c:>14}" for c in cells))
            if "run2_200" in runs:
                dogs = Counter(runs["run2_200"][p]["yours"] for p in paths if runs["run1"][p]["truth"] == "dog")
                if dogs:
                    say("  What run 2 (+200) called the dog/dingo photos: " + ", ".join(f"{k} {v}" for k, v in dogs.most_common()))

    out = pred / "fewshot_table.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
