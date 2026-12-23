#!/usr/bin/env python3
"""
Your model vs SpeciesNet, on exactly the same photos.

For every photo SpeciesNet ran on (QCIF and the 3 test samples), this script:
  1. takes the animal box MegaDetector already found during the SpeciesNet run
     (so MegaDetector doesn't need to run again),
  2. cuts the animal out the same way pack_for_kaggle.py did (10% margin, max 320 px),
  3. asks your model (best_model.pt) what it is,
  4. scores both models side by side, with the same right answers and the same
     rules as score_speciesnet.py (it borrows that script's code for both).

Needs
  - score_speciesnet.py in the same folder as this script
  - best_model.pt and classes.json from a Kaggle run, in one folder

Usage
  python compare_with_speciesnet.py                     # all 4 sets, run 1
  python compare_with_speciesnet.py --run run2          # a later run (looks in runs/run2)
  python compare_with_speciesnet.py --limit 40          # quick check on 40 photos per set

Output (on D:, never in git)
  /mnt/d/feral_data/predictions/compare_run1.txt   the tables (also printed)
  /mnt/d/feral_data/predictions/compare_run1.csv   one row per photo, both answers
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import score_speciesnet as sc  # right answers + SpeciesNet's answers, same rules as before
except ImportError as e:
    sys.exit(f"Put this script in the same folder as score_speciesnet.py. ({e})")

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

try:
    from torchvision import models, transforms
except ImportError:
    sys.exit("torchvision isn't installed in this environment. Send Claude this message before installing anything.")

ROOT = Path(sc.ROOT)
FERAL = {"cat", "fox", "rabbit", "pig"}
ORDER = ["cat", "fox", "rabbit", "pig", "dog", "other_introduced", "native"]
DEFAULT_SETS = ["qcif", "actd_sample", "unsw_sample", "wildobs_sample"]
PAD = 0.10       # same margin as pack_for_kaggle.py
MAX_SIDE = 320   # same size limit as pack_for_kaggle.py

OUT_LINES = []


def say(s=""):
    print(s, flush=True)
    OUT_LINES.append(s)


def pct(a, b):
    return f"{a / b:6.1%}" if b else "     -"


# ---------------------------------------------------------------- the animal box
def best_box(entry, threshold):
    """MegaDetector's most confident animal box in this photo: (conf, [x, y, w, h] as 0-1)."""
    best = None
    for d in entry.get("detections") or []:
        is_animal = str(d.get("category")) == "1" or str(d.get("label", "")).lower() == "animal"
        box = d.get("bbox")
        conf = float(d.get("conf") or 0)
        if not is_animal or not box or len(box) != 4 or conf < threshold:
            continue
        if best is None or conf > best[0]:
            best = (conf, [float(v) for v in box])
    return best


def cut(path, box):
    """Cut the animal out of the full photo, like pack_for_kaggle.py did for Island photos."""
    x, y, w, h = box
    with Image.open(path) as im:
        W, H = im.size
        # decode big JPEGs at a smaller size when the box is big anyway (much faster)
        longest = max(w * W, h * H) * (1 + 2 * PAD)
        scale = min(1.0, max(MAX_SIDE / max(longest, 1.0), 1 / 8))
        if scale < 1:
            im.draft("RGB", (math.ceil(W * scale), math.ceil(H * scale)))
        im = ImageOps.exif_transpose(im).convert("RGB")
        W2, H2 = im.size
        l = max(0.0, (x - w * PAD) * W2)
        t = max(0.0, (y - h * PAD) * H2)
        r = min(float(W2), (x + w + w * PAD) * W2)
        b = min(float(H2), (y + h + h * PAD) * H2)
        if r - l < 2 or b - t < 2:
            return None
        c = im.crop((round(l), round(t), round(r), round(b)))
    c.thumbnail((MAX_SIDE, MAX_SIDE))
    return c


class Cuts(Dataset):
    def __init__(self, items, tf, img):
        self.items, self.tf, self.img = items, tf, img

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, box = self.items[i]
        try:
            c = cut(path, box)
        except Exception:
            c = None
        if c is None:
            return torch.zeros(3, self.img, self.img), i, 0
        return self.tf(c), i, 1


# ---------------------------------------------------------------- your model
def load_model(run_dir, device):
    meta = json.loads((run_dir / "classes.json").read_text())
    n = len(meta["classes"])
    if meta["model"] == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif meta["model"] == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    else:
        sys.exit(f"Unknown model in classes.json: {meta['model']}")
    m.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu"))
    tf = transforms.Compose([
        transforms.Resize(meta["img"]),
        transforms.CenterCrop(meta["img"]),
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])
    return m.to(device).eval(), meta, tf


@torch.no_grad()
def run_model(model, meta, tf, items, device, workers, tag):
    """Your model's answer for each (path, box); None box = no animal found = 'blank'."""
    answers = [("blank", 0.0)] * len(items)
    todo = [(i, it) for i, it in enumerate(items) if it[1] is not None]
    ds = Cuts([it for _, it in todo], tf, meta["img"])
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers)
    t0, done = time.time(), 0
    for x, idx, ok in dl:
        prob = model(x.to(device)).float().softmax(1).cpu()
        conf, p = prob.max(1)
        for k, j in enumerate(idx.tolist()):
            i = todo[j][0]
            answers[i] = (meta["classes"][p[k]], float(conf[k])) if ok[k] else ("failed", 0.0)
        done += len(idx)
        if done % 640 < 64 or done == len(ds):
            print(f"  {tag}: {done:,}/{len(ds):,} photos with an animal box  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return answers


# ---------------------------------------------------------------- scoring
def score(rows, key, known):
    s = {}
    s["n"] = len(rows)
    s["right"] = sum(r["truth"] == r[key] for r in rows)
    k = [r for r in rows if r["truth"] in known]
    s["known_n"], s["known_right"] = len(k), sum(r["truth"] == r[key] for r in k)
    fer = [r for r in rows if r["truth"] in FERAL]
    s["feral_n"], s["feral_caught"] = len(fer), sum(r[key] in FERAL for r in fer)
    for lab in ["native", "dog", "other_introduced"]:
        g = [r for r in rows if r["truth"] == lab]
        s[f"fa_{lab}_n"], s[f"fa_{lab}"] = len(g), sum(r[key] in FERAL for r in g)
    s["per"] = {lab: (sum(r[key] == lab for r in rows if r["truth"] == lab),
                      sum(r["truth"] == lab for r in rows)) for lab in ORDER}
    dn = defaultdict(lambda: [0, 0])
    for r in rows:
        d = dn[(r["truth"], r["daynight"])]
        d[0] += r[key] == r["truth"]
        d[1] += 1
    s["dn"] = dn
    return s


def report(name, rows, known, unknown_truth):
    sn, yo = score(rows, "speciesnet", known), score(rows, "yours", known)
    say(f"== {name}: {len(rows):,} photos" + (f"  (skipped {unknown_truth:,} with no known right answer)" if unknown_truth else ""))
    say(f"  {'':<42}{'SpeciesNet':>12}{'Your model':>12}")

    def line(label, a_sn, a_yo, b):
        say(f"  {label:<36}{'of ' + format(b, ','):>8}  {pct(a_sn, b):>10}  {pct(a_yo, b):>10}")

    line("Right, all photos", sn["right"], yo["right"], sn["n"])
    line("Right, only animals yours knows", sn["known_right"], yo["known_right"], sn["known_n"])
    line("Feral animals caught", sn["feral_caught"], yo["feral_caught"], sn["feral_n"])
    for lab, txt in [("native", "natives"), ("dog", "dog/dingo"), ("other_introduced", "other introduced")]:
        if sn[f"fa_{lab}_n"]:
            line(f"False alarms on {txt}", sn[f"fa_{lab}"], yo[f"fa_{lab}"], sn[f"fa_{lab}_n"])
    say("  Per animal (how often it was right)")
    for lab in ORDER:
        b = sn["per"][lab][1]
        if b:
            note = "" if lab in known else "  (yours has no such animal)"
            say(f"    {lab:<34}{'of ' + format(b, ','):>8}  {pct(sn['per'][lab][0], b):>10}  {pct(yo['per'][lab][0], b):>10}{note}")
    say("  Day vs night (how often it was right)")
    for lab in ORDER:
        for d in ["day", "night"]:
            b = sn["dn"][(lab, d)][1]
            if b:
                say(f"    {lab + ' ' + d:<34}{'of ' + format(b, ','):>8}  {pct(sn['dn'][(lab, d)][0], b):>10}  {pct(yo['dn'][(lab, d)][0], b):>10}")
    nobox = sum(r["box_conf"] == "" for r in rows)
    say(f"  Your model: no animal box on {nobox:,} photos (counted as 'blank').")
    for lab in ["dog", "other_introduced"]:
        g = Counter(r["yours"] for r in rows if r["truth"] == lab)
        if g:
            say(f"  What your model called the {lab} photos: " + ", ".join(f"{k} {v:,}" for k, v in g.most_common()))
    cols = sorted({r["yours"] for r in rows}, key=lambda c: (c not in known, c))
    say("  Your model's mix-ups (rows = right answer, columns = your model's answer)")
    say("    " + " " * 18 + "".join(f"{c[:8]:>9}" for c in cols))
    cm = Counter((r["truth"], r["yours"]) for r in rows)
    for lab in ORDER:
        if sn["per"][lab][1]:
            say(f"    {lab:<18}" + "".join(f"{cm[(lab, c)]:>9,}" for c in cols))
    say()
    return sn, yo


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", nargs="*", help="SpeciesNet JSON files (default: QCIF + the 3 samples)")
    ap.add_argument("--run", default="run1", help="which run to test, e.g. run1 (folder under runs/)")
    ap.add_argument("--run-dir", default=None, help="folder with best_model.pt and classes.json")
    ap.add_argument("--box-threshold", type=float, default=0.2,
                    help="ignore MegaDetector boxes less sure than this (0.2 is MegaDetector's usual cut-off)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos per set (quick check)")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / args.run
    for f in ["best_model.pt", "classes.json"]:
        if not (run_dir / f).exists():
            sys.exit(f"Can't find {run_dir / f}. Download it from Kaggle's Output tab into {run_dir}.")
    preds = [Path(p) for p in args.predictions] or [ROOT / "predictions" / f"{s}_speciesnet.json" for s in DEFAULT_SETS]
    preds = [p for p in preds if p.exists() or print(f"Skipping {p} (not found)")]
    if not preds:
        sys.exit("No SpeciesNet predictions found.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, tf = load_model(run_dir, device)
    known = set(meta["classes"])
    dn = sc.load_daynight()
    say(f"Your model ({args.run}: {meta['model']}, animals {meta['classes']}) vs SpeciesNet")
    say(f"Same photos, same right answers, same rules as score_speciesnet.py. Box cut-off {args.box_threshold}. Device {device}.")
    say()

    out_rows, headline = [], []
    for p in preds:
        name = p.stem.replace("_speciesnet", "")
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("predictions", data if isinstance(data, list) else [])
        if args.limit:
            entries = entries[: args.limit]
        rows, items, unknown_truth = [], [], 0
        for e in entries:
            fp = e.get("filepath", "")
            ds, truth, orig = sc.truth_of(fp)
            if truth is None:
                unknown_truth += 1
                continue
            raw, _ = sc.raw_answer(e)
            box = best_box(e, args.box_threshold)
            path = Path(fp) if Path(fp).exists() else ROOT / fp
            rows.append(dict(set=name, filepath=fp, dataset=ds, truth=truth, species=orig,
                             daynight=dn.get(fp, "unknown"), speciesnet_raw=raw,
                             speciesnet=sc.answer_label(raw),
                             box_conf=f"{box[0]:.3f}" if box else "",
                             box=" ".join(f"{v:.4f}" for v in box[1]) if box else ""))
            items.append((str(path), box[1] if box else None))
        print(f"{name}: running your model on {len(rows):,} photos ...", flush=True)
        for r, (lab, conf) in zip(rows, run_model(model, meta, tf, items, device, args.workers, name)):
            r["yours"], r["your_conf"] = lab, f"{conf:.3f}"
        if rows:
            headline.append((name, *report(name, rows, known, unknown_truth)))
        out_rows += rows

    say("== Headline (both models on the same photos)")
    say(f"  {'set':<16}{'photos':>8}   {'right':>15}   {'feral caught':>15}   {'false alarms':>15}   {'false alarms':>15}")
    say(f"  {'':<16}{'':>8}   {'':>15}   {'':>15}   {'on natives':>15}   {'on dog/dingo':>15}")
    say(f"  {'':<16}{'':>8}   {'SN    yours':>15}   {'SN    yours':>15}   {'SN    yours':>15}   {'SN    yours':>15}")
    for name, sn, yo in headline:
        def pair(a, b, n):
            return f"{pct(a, n).strip():>6} {pct(b, n).strip():>7}" if n else f"{'-':>6} {'-':>7}"
        say(f"  {name:<16}{sn['n']:>8,}   {pair(sn['right'], yo['right'], sn['n']):>15}"
            f"   {pair(sn['feral_caught'], yo['feral_caught'], sn['feral_n']):>15}"
            f"   {pair(sn['fa_native'], yo['fa_native'], sn['fa_native_n']):>15}"
            f"   {pair(sn['fa_dog'], yo['fa_dog'], sn['fa_dog_n']):>15}")
    say()
    say("Note: your model has no dog/dingo or 'other introduced' animal yet, so it can never get those right.")

    tag = args.run + ("_limit" if args.limit else "")
    out_dir = ROOT / "predictions"
    (out_dir / f"compare_{tag}.txt").write_text("\n".join(OUT_LINES) + "\n", encoding="utf-8")
    if out_rows:
        with (out_dir / f"compare_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
    print(f"\nSaved {out_dir / f'compare_{tag}.txt'} and {out_dir / f'compare_{tag}.csv'}")


if __name__ == "__main__":
    main()
