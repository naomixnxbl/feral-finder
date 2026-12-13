#!/usr/bin/env python3
"""Score SpeciesNet's answers against the right answers.

Right answers come from where each photo lives:
  QCIF                              -> the species folder (canis_familiaris -> dog)
  ~/feral_test_sample/<dataset>/<label>/  -> the label folder
Prints:
  - overall and per-animal accuracy, and what each animal gets mistaken for
  - feral alerts: how many feral animals it caught, and how many false alarms
  - day vs night accuracy (if photos.csv / feral_test_sample.csv exist)
  - SpeciesNet's most common raw answers and the label each was mapped to (CHECK THESE)
Saves:
  - scores_<name>.txt and failures_<name>.csv next to the predictions file
  - a random set of failure photos copied to ~/failures_<name>/ to look at

Run (inside feral-env, with build_photos_csv.py in the same folder):
  python score_speciesnet.py /mnt/d/feral_data/predictions/qcif_speciesnet.json --name qcif
  python score_speciesnet.py /mnt/d/feral_data/predictions/actd_sample_speciesnet.json --name actd
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_photos_csv import FERAL, LABELS, ROOT, to_label  # same label rules as photos.csv

LINES = []


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


# ---------------------------------------------------------------- right answers
def truth_of(fp):
    """(dataset, label, original species name) for one photo path."""
    p = Path(fp).as_posix()
    m = re.search(r"/feral_test_sample/([^/]+)/([^/]+)/", p)
    if m:
        return m.group(1), m.group(2), m.group(2)
    m = re.search(r"/qcif/.*/([^/]+)/[^/]+$", p)
    if m:
        return "qcif", to_label(m.group(1)), m.group(1)
    return None, None, None


# ---------------------------------------------------------------- SpeciesNet's answer
def raw_answer(entry):
    """SpeciesNet's final class text and score, for old and new output layouts."""
    if entry.get("failures"):
        return "FAILED:" + ",".join(map(str, entry["failures"])), 0.0
    if "prediction" in entry:  # older layout: one answer per photo
        return str(entry["prediction"]), float(entry.get("prediction_score") or 0)
    dets = entry.get("detections") or []
    first = None
    for d in dets:  # newer layout: the answer sits inside the detections
        pc = d.get("processed_classification") or {}
        if pc.get("class"):
            ans = (str(pc["class"]), float(pc.get("score") or 0))
            if str(d.get("category")) == "0":  # whole-image answer wins
                return ans
            first = first or ans
    if first:
        return first
    if dets:
        return str(dets[0].get("label") or "animal"), float(dets[0].get("conf") or 0)
    return "blank", 0.0


VAGUE = {"animal", "animals", "unknown", "mammalia", "mammal", "aves", "bird", "reptilia",
         "reptile", "amphibia", "carnivora", "rodentia", "artiodactyla", "family", "order",
         "class", "species", "no", "cv", "result"}
FAMILY = {"felidae": "cat", "leporidae": "rabbit", "suidae": "pig", "canidae": "unsure",
          "bovidae": "other_introduced", "cervidae": "other_introduced"}
# Groups that hold both native and introduced animals in Australia, or that don't live
# here at all. An answer that stops at one of these without naming a species can't count
# as a right "native" answer: "rodent" could be a native water rat or an introduced black
# rat, and "carnivorous mammal" could be a cat, fox or dog.
AMBIGUOUS = {"carnivora", "rodentia", "muridae", "rattus", "mus", "nesomyidae", "cricetidae",
             "sciuridae", "galliformes", "phasianidae", "artiodactyla", "passeriformes",
             "sturnidae", "passeridae", "turdidae", "columbiformes", "columbidae",
             "anseriformes", "anatidae"}


def vague_mixed_group(raw):
    """True if SpeciesNet stopped above species level at a group from AMBIGUOUS.
    Its class text is uuid;class;order;family;genus;species;common name."""
    parts = [p.strip().lower() for p in raw.split(";")]
    if len(parts) < 7 or parts[5]:  # not a taxonomy string, or a species is named
        return False
    return bool(set(parts[2:5]) & AMBIGUOUS)


def answer_label(raw):
    """Turn SpeciesNet's class text into one of your labels (or blank / unsure / failed)."""
    if raw.startswith("FAILED"):
        return "failed"
    s = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", " ", raw.lower())
    words = set(re.findall(r"[a-z]+", s))
    if not words or words & {"blank", "empty"}:
        return "blank"
    if words & {"human", "homo", "person", "vehicle"}:
        return "not_animal"
    if words <= VAGUE:
        return "unsure"  # "animal", "mammalia" ... too vague to count as right
    lab = to_label(re.sub(r"\b(unknown|nothing)\b", " ", s))
    if lab != "native":
        return lab
    for fam, l in FAMILY.items():
        if fam in words:
            return l
    if vague_mixed_group(raw):
        return "unsure"
    return "native"


# ---------------------------------------------------------------- day / night lookup
def load_daynight():
    dn = {}
    pc = ROOT / "photos.csv"
    if pc.exists():
        with pc.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = r["path"]
                dn[p if p.startswith("/") else (ROOT / p).as_posix()] = r["daynight"]
    sc = Path.home() / "feral_test_sample.csv"
    if sc.exists():
        with sc.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dn[r["sample_path"]] = r["daynight"]
    return dn


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", help="SpeciesNet predictions JSON")
    ap.add_argument("--name", default=None, help="short name for the output files, e.g. qcif")
    ap.add_argument("--copy-failures", type=int, default=50,
                    help="copy this many random failure photos to ~/failures_<name>/")
    args = ap.parse_args()
    pred_path = Path(args.predictions)
    name = args.name or pred_path.stem.replace("_speciesnet", "")

    try:
        data = json.loads(pred_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        sys.exit("The predictions file is half-written (SpeciesNet is saving). Try again in a minute.")
    entries = data.get("predictions", data if isinstance(data, list) else [])

    dn = load_daynight()
    rows, unknown_truth = [], 0
    for e in entries:
        fp = e.get("filepath", "")
        ds, truth, orig = truth_of(fp)
        if truth is None:
            unknown_truth += 1
            continue
        raw, score = raw_answer(e)
        rows.append(dict(filepath=fp, dataset=ds, truth=truth, orig=orig, raw=raw,
                         pred=answer_label(raw), score=score, daynight=dn.get(fp, "unknown")))

    say(f"SpeciesNet scores for '{name}'  ({pred_path})")
    say(f"Photos scored: {len(rows):,}" + (f"   (skipped {unknown_truth:,} with no known right answer)" if unknown_truth else ""))
    failed = sum(r["pred"] == "failed" for r in rows)
    if failed:
        say(f"SpeciesNet itself failed on {failed:,} photos (counted as wrong).")
    if not rows:
        sys.exit("Nothing to score.")

    # ---- overall + per animal
    scored = [r for r in rows if r["truth"] not in ("not_animal", "mixed")]
    right = sum(r["pred"] == r["truth"] for r in scored)
    say(f"\nOverall: {right:,}/{len(scored):,} right = {pct(right, len(scored)).strip()}")
    say("\nPer animal (right answer -> how often SpeciesNet got it, and its top mistakes)")
    by_truth = defaultdict(list)
    for r in scored:
        by_truth[r["truth"]].append(r)
    for lab in LABELS:
        rs = by_truth.get(lab)
        if not rs:
            continue
        ok = sum(r["pred"] == lab for r in rs)
        wrong = Counter(r["pred"] for r in rs if r["pred"] != lab).most_common(3)
        mistakes = ", ".join(f"{p} {pct(n, len(rs)).strip()}" for p, n in wrong) or "-"
        say(f"  {lab:<17} {len(rs):>6,} photos  {pct(ok, len(rs))} right   mistakes: {mistakes}")

    # ---- confusion matrix
    cols = [l for l in LABELS if l != "not_animal"] + ["blank", "unsure", "not_animal", "failed"]
    cols = [c for c in cols if any(r["pred"] == c for r in scored) or c in by_truth]
    say("\nConfusion table (rows = right answer, columns = SpeciesNet's answer)")
    say("  " + " " * 17 + "".join(f"{c[:8]:>9}" for c in cols))
    for lab in LABELS:
        rs = by_truth.get(lab)
        if rs:
            cnt = Counter(r["pred"] for r in rs)
            say(f"  {lab:<17}" + "".join(f"{cnt.get(c, 0):>9,}" for c in cols))

    # ---- feral alerts
    feral_rows = [r for r in scored if r["truth"] in FERAL]
    other_rows = [r for r in scored if r["truth"] not in FERAL]
    alerts = [r for r in scored if r["pred"] in FERAL]
    say("\nFeral alerts (an alert = SpeciesNet says cat, fox, rabbit or pig)")
    if feral_rows:
        caught = sum(r["pred"] in FERAL for r in feral_rows)
        say(f"  Feral animals caught:       {caught:,}/{len(feral_rows):,} = {pct(caught, len(feral_rows)).strip()}")
    if other_rows:
        fa = sum(r["pred"] in FERAL for r in other_rows)
        say(f"  False alarms on non-feral:  {fa:,}/{len(other_rows):,} = {pct(fa, len(other_rows)).strip()}")
    if alerts:
        good = sum(r["truth"] in FERAL for r in alerts)
        say(f"  Alerts that were real:      {good:,}/{len(alerts):,} = {pct(good, len(alerts)).strip()}")

    # ---- day / night
    dnc = Counter(r["daynight"] for r in scored)
    if dnc.get("day") or dnc.get("night"):
        say("\nDay vs night")
        for d in ["day", "night", "unknown"]:
            rs = [r for r in scored if r["daynight"] == d]
            if rs:
                ok = sum(r["pred"] == r["truth"] for r in rs)
                say(f"  {d:<8} {len(rs):>6,} photos  {pct(ok, len(rs))} right")
        say("  Per animal (how often it was right, by day and by night)")
        for lab in LABELS:
            rs = by_truth.get(lab)
            if not rs:
                continue
            bits = []
            for d in ["day", "night"]:
                ds = [r for r in rs if r["daynight"] == d]
                if ds:
                    ok = sum(r["pred"] == lab for r in ds)
                    bits.append(f"{d} {pct(ok, len(ds)).strip():>6} of {len(ds):>5,}")
            if bits:
                say(f"    {lab:<17} " + "   ".join(bits))
        if feral_rows:
            bits = []
            for d in ["day", "night"]:
                ds = [r for r in feral_rows if r["daynight"] == d]
                if ds:
                    c = sum(r["pred"] in FERAL for r in ds)
                    bits.append(f"{d} {c:,}/{len(ds):,} = {pct(c, len(ds)).strip()}")
            if bits:
                say("  Feral animals caught:  " + "   ".join(bits))

    # ---- per original species (useful for QCIF)
    origs = Counter(r["orig"] for r in scored)
    if len(origs) > len(by_truth):
        say("\nPer species folder")
        for o, n in sorted(origs.items()):
            rs = [r for r in scored if r["orig"] == o]
            ok = sum(r["pred"] == r["truth"] for r in rs)
            top = Counter(r["raw"].split(";")[-1] or r["raw"] for r in rs).most_common(1)[0][0]
            say(f"  {o[:30]:<30} -> {rs[0]['truth']:<17} {n:>5,}  {pct(ok, n)} right   most common answer: {top[:40]}")

    # ---- raw answers (check the mapping!)
    say("\nSpeciesNet's 25 most common raw answers -> label they were counted as (CHECK THESE)")
    for (raw, lab), n in Counter((r["raw"], r["pred"]) for r in rows).most_common(25):
        say(f"  {n:>6,}  {raw[:70]:<70} -> {lab}")

    # ---- save
    out_dir = pred_path.parent
    fails = [r for r in scored if r["pred"] != r["truth"]]
    fcsv = out_dir / f"failures_{name}.csv"
    with fcsv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filepath", "dataset", "truth", "orig", "pred", "raw", "score", "daynight"])
        w.writeheader()
        w.writerows(fails)
    if args.copy_failures and fails:
        dest = Path.home() / f"failures_{name}"
        dest.mkdir(exist_ok=True)
        pick = random.Random(42).sample(fails, min(args.copy_failures, len(fails)))
        for i, r in enumerate(pick, 1):
            src = Path(r["filepath"])
            if src.exists():
                shutil.copy2(src, dest / f"{i:02d}_{r['truth']}_as_{r['pred']}_{src.name}")
        say(f"\nCopied {len(pick)} random failures to {dest}  (named <right answer>_as_<SpeciesNet's answer>)")
    say(f"Failures list: {fcsv}  ({len(fails):,} photos)")
    txt = out_dir / f"scores_{name}.txt"
    txt.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"Scores saved: {txt}")


if __name__ == "__main__":
    main()
