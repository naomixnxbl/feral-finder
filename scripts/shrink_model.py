"""Feral finder: make the model small enough for a Raspberry Pi, and measure what it costs.

Makes two smaller copies of a trained model:
  feral_fp32.onnx   same maths, in ONNX format (runs without PyTorch, which is big on a Pi)
  feral_int8.onnx   numbers rounded to 8 bits: about 4x smaller and usually faster

Then checks, on real test photos (cut out the same way as in compare_with_speciesnet.py):
  - how often each version is right, and how often it agrees with the original
  - whether it raises the same feral alerts
  - milliseconds per photo on this computer, and file size

The 8-bit version learns its rounding from training crops (the run 1 and UNSW zips on D:),
never from test photos.

Usage (about 5-10 minutes):
  python shrink_model.py
  python shrink_model.py --run-dir /mnt/d/feral_data/results/run2/run2/run2_200
"""
import argparse
import csv
import io
import json
import random
import statistics
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
except ImportError:
    sys.exit("Install the ONNX tools first:  pip install onnx onnxruntime")
import torch
from PIL import Image

from compare_with_speciesnet import cut, load_model   # same cut-out and model loading as the test

FERAL = {"cat", "fox", "rabbit", "pig"}


def to_array(tf, im):
    return tf(im).unsqueeze(0).numpy()


class Calib(CalibrationDataReader):
    def __init__(self, arrays):
        self.it = iter([{"image": a} for a in arrays])

    def get_next(self):
        return next(self.it, None)


def calib_crops(root, n, seed=0):
    """Training crops only: run 1's train split and the 200 UNSW training photos."""
    picks = []
    rng = random.Random(seed)
    for zname, csv_name in [("feral_crops_run1.zip", "crops.csv"), ("feral_crops_unsw200.zip", "unsw_crops.csv")]:
        zp = root / "kaggle_pack" / zname
        if not zp.exists():
            print(f"  (no {zp.name} on D:, skipping it)")
            continue
        z = zipfile.ZipFile(zp)
        names = set(z.namelist())
        csv_path = next((m for m in names if m.endswith(csv_name)), None)
        if not csv_path:
            continue
        prefix = csv_path[: -len(csv_name)]
        rows = [r for r in csv.DictReader(io.StringIO(z.read(csv_path).decode("utf-8")))
                if r.get("split", "train") == "train" and prefix + r["crop"] in names]
        by = {}
        for r in rows:
            by.setdefault(r["label"], []).append(r)
        for lab, rs in by.items():
            rng.shuffle(rs)
            for r in rs[: max(1, n // (2 * len(by)))]:
                picks.append(Image.open(io.BytesIO(z.read(prefix + r["crop"]))).convert("RGB"))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/mnt/d/feral_data/results/run2/run2/run2_200")
    ap.add_argument("--run", default="run2_200", help="which compare_<run>.csv has this model's answers")
    ap.add_argument("--root", default="/mnt/d/feral_data")
    ap.add_argument("--per-set", type=int, default=300, help="test photos per dataset")
    ap.add_argument("--calib", type=int, default=300, help="training crops used to set the 8-bit rounding")
    args = ap.parse_args()
    root, run_dir = Path(args.root), Path(args.run_dir)
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, meta, tf = load_model(run_dir, "cpu")
    classes = meta["classes"]
    say(f"Model: {run_dir}  ({meta['model']}, {len(classes)} animals: {', '.join(classes)})")

    # ---- 1. export
    fp32 = run_dir / "feral_fp32.onnx"
    dummy = torch.zeros(1, 3, meta["img"], meta["img"])
    kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, dummy, str(fp32), dynamo=False, **kw)
    except TypeError:                       # older PyTorch has no 'dynamo' option
        torch.onnx.export(model, dummy, str(fp32), **kw)
    print("Saved", fp32.name)

    # ---- 2. the 8-bit copy
    print("Collecting training crops for the 8-bit rounding ...")
    cal = [to_array(tf, im) for im in calib_crops(root, args.calib)]
    if len(cal) < 20:
        sys.exit("Found too few training crops in D:\\feral_data\\kaggle_pack. Send Claude this message.")
    pre = run_dir / "feral_fp32_prep.onnx"
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        src = pre
    except Exception as e:                  # optional tidy-up step; fine to skip
        print("  (skipped the pre-processing step:", type(e).__name__, ")")
        src = fp32
    int8 = run_dir / "feral_int8.onnx"
    quantize_static(str(src), str(int8), Calib(cal), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    if pre.exists():
        pre.unlink()
    print(f"Saved {int8.name} (rounding set from {len(cal)} training crops)")

    # ---- 3. test photos, cut out like the real test
    with (root / "predictions" / f"compare_{args.run}.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["box"]]
    rng = random.Random(1)
    picked = []
    for ds in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == ds]
        rng.shuffle(rs)
        picked += rs[: args.per_set]
    print(f"Cutting out {len(picked):,} test photos ...")
    xs, kept = [], []
    for r in picked:
        p = Path(r["filepath"]) if Path(r["filepath"]).exists() else root / r["filepath"]
        try:
            c = cut(str(p), [float(v) for v in r["box"].split()])
        except Exception:
            c = None
        if c is not None:
            xs.append(to_array(tf, c))
            kept.append(r)
    X = np.concatenate(xs)

    # ---- 4. answers from all three versions
    with torch.no_grad():
        p_pt = torch.cat([model(torch.from_numpy(X[i:i + 64])) for i in range(0, len(X), 64)]).argmax(1).numpy()
    sessions = {n: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for n, p in
                [("ONNX", fp32), ("ONNX 8-bit", int8)]}
    preds = {"PyTorch (original)": p_pt}
    for n, s in sessions.items():
        preds[n] = np.concatenate([s.run(None, {"image": X[i:i + 64]})[0] for i in range(0, len(X), 64)]).argmax(1)

    # ---- 5. speed: one photo at a time, like a camera
    one = X[:1]
    speed = {}
    with torch.no_grad():
        for _ in range(10):
            model(torch.from_numpy(one))
        t = []
        for _ in range(100):
            t0 = time.perf_counter(); model(torch.from_numpy(one)); t.append(time.perf_counter() - t0)
    speed["PyTorch (original)"] = statistics.median(t) * 1000
    for n, s in sessions.items():
        for _ in range(10):
            s.run(None, {"image": one})
        t = []
        for _ in range(100):
            t0 = time.perf_counter(); s.run(None, {"image": one}); t.append(time.perf_counter() - t0)
        speed[n] = statistics.median(t) * 1000
    size = {"PyTorch (original)": (run_dir / "best_model.pt").stat().st_size,
            "ONNX": fp32.stat().st_size, "ONNX 8-bit": int8.stat().st_size}

    # ---- 6. report
    truth = [r["truth"] for r in kept]
    say(f"\nTested on {len(kept):,} real test photos ({', '.join(sorted({r['dataset'] for r in kept}))})")
    say(f"  {'version':<20}{'size':>8}{'ms/photo':>10}{'right':>8}{'same answer':>13}{'same alert':>12}")
    for n, p in preds.items():
        lab = [classes[i] for i in p]
        orig = [classes[i] for i in p_pt]
        right = sum(a == b for a, b in zip(lab, truth)) / len(lab)
        same = sum(a == b for a, b in zip(lab, orig)) / len(lab)
        alert = sum((a in FERAL) == (b in FERAL) for a, b in zip(lab, orig)) / len(lab)
        say(f"  {n:<20}{size[n] / 1e6:>6.1f}MB{speed[n]:>9.1f} {100 * right:>6.1f}%{100 * same:>11.1f}%{100 * alert:>11.1f}%")
    say("\n'same answer' and 'same alert' compare each version with the original PyTorch model.")
    say("Speed is this laptop's CPU, one photo at a time, classifier only (not MegaDetector).")
    say("A Raspberry Pi will be several times slower; that's the next test.")
    (run_dir / "shrink_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {run_dir / 'shrink_report.txt'}")


if __name__ == "__main__":
    main()
