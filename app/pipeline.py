"""Feral finder pipeline for one photo: find the animal, cut it out, name it.

1. MegaDetector (inside the speciesnet package) finds animals and draws boxes.
2. The most confident animal box is cut out with a 10% margin and shrunk to at most 320 px,
   the same way as the training crops and compare_with_speciesnet.py.
3. Your model (feral_fp32.onnx from shrink_model.py) names the animal.

The classifier runs on ONNX Runtime and numpy only, so it doesn't need PyTorch.
MegaDetector still uses PyTorch.
"""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FERAL = {"cat", "fox", "rabbit", "pig"}
PAD = 0.10              # margin around the box, same as the training crops
MAX_SIDE = 320          # crops are shrunk to this, same as the training crops
BOX_THRESHOLD = 0.2     # ignore boxes MegaDetector is less sure of (its usual cut-off)
UNSURE_BELOW = float(os.environ.get("FERAL_UNSURE_BELOW", "0.6"))   # below this, a human should look
DEFAULT_MODEL_DIR = "/mnt/d/feral_data/results/run2/run2/run2_200"


def best_box(detections, threshold=BOX_THRESHOLD):
    """MegaDetector's most confident animal box: (confidence, [x, y, w, h] as 0-1), or None."""
    best = None
    for d in detections or []:
        is_animal = str(d.get("category")) == "1" or str(d.get("label", "")).lower() == "animal"
        box = d.get("bbox")
        conf = float(d.get("conf") or 0)
        if not is_animal or not box or len(box) != 4 or conf < threshold:
            continue
        if best is None or conf > best[0]:
            best = (conf, [float(v) for v in box])
    return best


def cut(im, box):
    """Cut the animal out of the full photo, with a 10% margin, at most 320 px."""
    x, y, w, h = box
    W, H = im.size
    left = max(0.0, (x - w * PAD) * W)
    top = max(0.0, (y - h * PAD) * H)
    right = min(float(W), (x + w + w * PAD) * W)
    bottom = min(float(H), (y + h + h * PAD) * H)
    if right - left < 2 or bottom - top < 2:
        return None
    crop = im.crop((round(left), round(top), round(right), round(bottom)))
    crop.thumbnail((MAX_SIDE, MAX_SIDE))
    return crop


def to_input(crop, size, mean, std):
    """The same steps as training's test transform (resize, centre crop, normalise), in numpy."""
    w, h = crop.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_w, new_h = int(size * w / h), size
    img = crop.resize((new_w, new_h), Image.BILINEAR)
    left, top = int(round((new_w - size) / 2.0)), int(round((new_h - size) / 2.0))
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


class Classifier:
    """Your model, loaded from feral_fp32.onnx and classes.json."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "classes.json").read_text())
        self.classes, self.size = meta["classes"], meta["img"]
        self.mean, self.std = meta["mean"], meta["std"]
        self.session = ort.InferenceSession(str(model_dir / "feral_fp32.onnx"),
                                            providers=["CPUExecutionProvider"])

    def __call__(self, crop):
        """The model's two best guesses: [(animal, probability), (animal, probability)]."""
        logits = self.session.run(None, {"image": to_input(crop, self.size, self.mean, self.std)})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(p)[::-1][:2]
        return [(self.classes[k], float(p[k])) for k in top]


class Detector:
    """MegaDetector, the same one SpeciesNet used for the test results."""

    def __init__(self):
        from speciesnet import DEFAULT_MODEL
        from speciesnet.detector import SpeciesNetDetector
        self.model = SpeciesNetDetector(DEFAULT_MODEL)

    def __call__(self, im):
        out = self.model.predict("upload", self.model.preprocess(im))
        return out.get("detections") or []


def verdict(animal, conf, second):
    """What a ranger should do with this photo.

    feral alert  the model is sure it's a cat, fox, rabbit or pig
    check        it's unsure, and a feral animal is one of its two guesses: a human should look
    ok           an animal that isn't feral (native or dog)
    empty        MegaDetector found no animal
    """
    if animal == "blank":
        return "empty"
    if conf < UNSURE_BELOW and (animal in FERAL or second in FERAL):
        return "check"
    return "feral alert" if animal in FERAL else "ok"


class Pipeline:
    def __init__(self, detector, classifier):
        self.detector, self.classifier = detector, classifier
        self._lock = threading.Lock()      # one photo at a time through the models

    def analyse(self, im):
        t0 = time.perf_counter()
        im = ImageOps.exif_transpose(im).convert("RGB")
        with self._lock:
            found = best_box(self.detector(im))
            crop = cut(im, found[1]) if found else None
            guesses = self.classifier(crop) if crop is not None else [("blank", None)]
        (animal, conf), (second, conf2) = guesses[0], (guesses[1] if len(guesses) > 1 else (None, None))
        result = verdict(animal, conf, second)
        return {
            "result": result,
            "animal": animal,
            "confidence": None if conf is None else round(conf, 3),
            "second": second,
            "second_confidence": None if conf2 is None else round(conf2, 3),
            "feral_alert": result == "feral alert",
            "box": [round(v, 4) for v in found[1]] if crop is not None else None,
            "box_confidence": round(found[0], 3) if crop is not None else None,
            "seconds": round(time.perf_counter() - t0, 2),
        }


def load_pipeline():
    model_dir = os.environ.get("FERAL_MODEL_DIR", DEFAULT_MODEL_DIR)
    return Pipeline(Detector(), Classifier(model_dir))
