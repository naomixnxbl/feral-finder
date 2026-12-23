"""Feral finder: does "only alert when the model is sure" cut false alarms?

Run 1 always picks an animal, even when it's guessing. Here a feral answer (cat,
fox, rabbit, pig) only counts as an alert if the model's confidence is at or above
a cutoff. Below it, the answer becomes "unsure" and no alert goes out.

No retraining: it only re-reads compare_run1.csv.

The cutoff is picked on ACTD (Victoria, the home region) ONLY, then checked on the
other sets. Picking it on QCIF or UNSW would be peeking at the new-region test.

Usage:  python confidence_cutoff.py
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

FERAL = {"cat", "fox", "rabbit", "pig"}
CUTOFFS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
# Run 1 with no cutoff, from compare_run1.txt (19 Dec): caught, natives, dog/dingo
KNOWN = {"actd": (93.6, 7.3, None), "qcif": (83.5, 49.3, 86.3),
         "unsw": (97.3, 55.3, 96.0), "wildobs": (84.3, None, None)}


def pct(hits, total):
    return 100 * hits / total if total else None


def show(x):
    return "    -" if x is None else f"{x:4.1f}%"


def scores(rows, who, cutoff=0.0):
    """Feral caught, false alarms on natives, false alarms on dog/dingo (all %)."""
    def alert(r):
        if r[who] not in FERAL:
            return False
        return who != "yours" or r["conf"] >= cutoff
    out = []
    for group in (FERAL, {"native"}, {"dog"}):
        g = [r for r in rows if r["truth"] in group]
        out.append(pct(sum(alert(r) for r in g), len(g)))
    return tuple(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/feral_data")
    args = ap.parse_args()
    root = Path(args.root)
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    with (root / "predictions" / "compare_run1.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["conf"] = float(r["your_conf"] or 0)      # empty = no animal box found
    sets = {}
    for r in rows:
        sets.setdefault(r["dataset"], []).append(r)
    say(f"{len(rows):,} photos: " + ", ".join(f"{k} {len(v):,}" for k, v in sets.items()))

    # 1. Same answers as Saturday when there is no cutoff?
    bad = []
    for ds, known in KNOWN.items():
        if ds not in sets:
            bad.append(f"{ds}: missing")
            continue
        for name, k, now in zip(("caught", "natives", "dog"), known, scores(sets[ds], "yours")):
            if k is not None and (now is None or abs(k - now) > 0.11):
                bad.append(f"{ds} {name}: Saturday {k}, now {show(now).strip()}")
    say("Check against Saturday's table: " + ("matches" if not bad else "DIFFERENT -> " + "; ".join(bad)))

    # 2. Every cutoff, every set
    for ds, rs in sets.items():
        say(f"\n{ds.upper()}")
        say("  cutoff        feral caught   false alarms: natives   dog/dingo")
        for c in CUTOFFS:
            a, b, d = scores(rs, "yours", c)
            say(f"  {('none' if c == 0 else f'{c:.2f}'):<12}  {show(a):>10}   {show(b):>18}   {show(d):>12}")
        a, b, d = scores(rs, "speciesnet")
        say(f"  {'SpeciesNet':<12}  {show(a):>10}   {show(b):>18}   {show(d):>12}")

    # 3. Pick on the home region only: strictest cutoff that still catches at least
    #    as many ferals as SpeciesNet does there
    if "actd" in sets:
        target = scores(sets["actd"], "speciesnet")[0]
        fine = [i / 100 for i in range(0, 100)]
        ok = [c for c in fine if scores(sets["actd"], "yours", c)[0] >= target]
        if ok:
            best = max(ok)
            say(f"\nPICKED ON ACTD ONLY: cutoff {best:.2f}"
                f" (strictest that still catches at least SpeciesNet's {target:.1f}% there)")
            say("  set        feral caught        natives             dog/dingo      (none -> cutoff)")
            for ds, rs in sets.items():
                before, after = scores(rs, "yours"), scores(rs, "yours", best)
                say(f"  {ds:<9}" + "".join(f"{show(x)} -> {show(y)}    " for x, y in zip(before, after)))
        else:
            say(f"\nNo cutoff keeps ACTD feral caught at SpeciesNet's {target:.1f}% or better")

    # 4. What is in the UNSW pool kept aside for run 2
    photos = root / "photos.csv"
    if photos.exists():
        with photos.open(newline="", encoding="utf-8") as f:
            pool = [r for r in csv.DictReader(f)
                    if r["dataset"] == "unsw" and r["split"] == "fewshot_pool"]
        say(f"\nUNSW POOL FOR RUN 2: {len(pool):,} photos from {len({r['site'] for r in pool})} camera sites")
        for (lab, sp), n in sorted(Counter((r["label"], r["species_orig"]) for r in pool).items()):
            nsites = len({r["site"] for r in pool if r["species_orig"] == sp})
            say(f"  {lab:<8} {sp:<28} {n:>5,} photos, {nsites} sites")

    out = root / "predictions" / "cutoff_run1.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
