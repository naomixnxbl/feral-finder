import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.pipeline import FERAL, Pipeline, best_box, cut, to_input, verdict

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def test_best_box_picks_the_surest_animal():
    dets = [
        {"category": "1", "conf": 0.5, "bbox": [0.1, 0.1, 0.2, 0.2]},
        {"category": "1", "conf": 0.9, "bbox": [0.5, 0.5, 0.2, 0.2]},
        {"category": "2", "conf": 0.99, "bbox": [0, 0, 1, 1]},     # a person, ignored
        {"category": "1", "conf": 0.1, "bbox": [0, 0, 1, 1]},      # too unsure, ignored
    ]
    assert best_box(dets) == (0.9, [0.5, 0.5, 0.2, 0.2])
    assert best_box([]) is None


def test_cut_keeps_a_10_percent_margin():
    im = Image.new("RGB", (2000, 1000), "green")
    ImageDraw.Draw(im).rectangle([600, 400, 799, 499], fill="orange")     # 200 x 100 animal
    c = cut(im, [0.3, 0.4, 0.1, 0.1])
    assert c.size == (240, 120)                                           # + 10% each side
    px = np.asarray(c)
    orange = (px[..., 0] > 200) & (px[..., 2] < 100)
    assert abs(orange.mean() - 1 / 1.2 ** 2) < 0.02


def test_input_matches_training_transform():
    tv = pytest.importorskip("torchvision.transforms")
    rng = np.random.default_rng(0)
    for size in [(320, 180), (150, 300), (224, 224), (97, 61)]:
        crop = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
        want = tv.Compose([tv.Resize(224), tv.CenterCrop(224), tv.ToTensor(), tv.Normalize(MEAN, STD)])(crop)
        got = to_input(crop, 224, MEAN, STD)
        assert got.shape == (1, 3, 224, 224)
        assert np.abs(got[0] - want.numpy()).max() < 1e-4


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def __call__(self, im):
        return self.dets


def test_pipeline_names_the_animal():
    p = Pipeline(FakeDetector([{"category": "1", "conf": 0.8, "bbox": [0.2, 0.2, 0.3, 0.3]}]),
                 lambda crop: [("fox", 0.91), ("dog", 0.05)])
    r = p.analyse(Image.new("RGB", (800, 600)))
    assert r["animal"] == "fox" and r["feral_alert"] and r["confidence"] == 0.91
    assert r["result"] == "feral alert" and r["second"] == "dog"
    assert r["box"] == [0.2, 0.2, 0.3, 0.3]


def test_pipeline_no_animal_is_blank():
    p = Pipeline(FakeDetector([]), lambda crop: [("fox", 0.9), ("dog", 0.1)])
    r = p.analyse(Image.new("RGB", (800, 600)))
    assert r["animal"] == "blank" and r["result"] == "empty" and not r["feral_alert"] and r["box"] is None


def test_dog_and_native_never_alert():
    assert "dog" not in FERAL and "native" not in FERAL


def test_verdicts():
    assert verdict("fox", 0.9, "dog") == "feral alert"
    assert verdict("dog", 0.97, "fox") == "ok"
    assert verdict("dog", 0.47, "fox") == "check"        # the blurry night fox
    assert verdict("fox", 0.5, "native") == "check"       # unsure feral: a human looks, no alert
    assert verdict("native", 0.4, "dog") == "ok"          # unsure, but neither guess is feral
    assert verdict("blank", None, None) == "empty"
