# Feral Finder

Spotting feral animals (cats, foxes, rabbits and pigs) in Australian camera trap photos, with a model small enough to run on a Raspberry Pi in the field.

**Key result so far:** a small model trained in Victoria raised a false alarm on 55% of native animals in NSW. Adding just **50 labelled NSW photos** cut that to **9%** (200 photos: 5%), and its overall accuracy there rose from 40% to 82%, level with Google's SpeciesNet.

**Status: work in progress (December 2026).** Data pipeline, SpeciesNet baseline, two rounds of training, the shrunk model and the upload-and-report web app (with Docker) are done. The Raspberry Pi alert demo and the AWS deploy are next.

## The question

Camera traps take millions of photos, and most are empty or show native animals. Rangers need to know fast when a feral predator or pest turns up. Big general models like Google's SpeciesNet are accurate but slow without a GPU (about 3–4 seconds a photo on a laptop CPU). This project asks:

1. How well does SpeciesNet do on Australian feral animals, especially at night and in places it hasn't seen?
2. Can a much smaller model, trained on Australian data, match it while running on a Raspberry Pi?
3. Does it still work in a new region, and how few local photos does it take to fix it?

## Data

About 72,000 photos from five public datasets. Photos are not in this repo.

| Dataset | Where | Used for | Licence / credit |
|---|---|---|---|
| Australian Camera Trap Data (ACTD) | Victoria | Training, validation, test | See the ACTD page on figshare (reuse terms being confirmed) |
| Island Conservation Camera Traps (LILA BC) | Islands in Chile, Palau and elsewhere | Training (cats, rabbits, pigs) | CDLA-Permissive |
| QCIF Wildlife Detection Benchmarking Dataset | North Queensland | Test only | CC BY 4.0 (credit the Atlas of Living Australia) |
| UNSW Predators (LILA BC) | NSW | Test, plus a separate pool of cameras used for the few-shot training in run 2 | CDLA-Permissive |
| WildObs, via the Atlas of Living Australia | Several states | Test on new regions | CC BY-NC: each photo's creator is credited in `wildobs_<species>.csv` |

Every photo is mapped to one shared label: `cat`, `fox`, `rabbit`, `pig`, `dog` (incl. dingo), `other_introduced`, `native`, or `mixed`. A feral alert fires on cat, fox, rabbit or pig.

### Fair splits

Photos from the same camera site never appear in both training and testing, so the model can't pass by memorising backgrounds. ACTD has no site IDs, so sites are rebuilt from each photo's EXIF data ("camera-days": camera model + photo size + date). Splits use a hash of the site name, so they're the same on every run. For UNSW, cameras at the same station (e.g. `PS1#CamA` and `PS1#CamB`) are treated as one place: run 2 is only scored on UNSW test photos from stations it never trained on.

## How it works

Two stages, like most camera-trap systems:

1. **MegaDetector** finds the animal and draws a box around it.
2. **A small classifier** names the animal in that box: EfficientNet-B0 (about 4 million parameters), starting from ImageNet weights and trained on Kaggle's free GPU. Training: 224 px crops, 10 epochs, class weights so rare animals count, label smoothing, and 1 in 4 training crops turned grey so it copes with infrared night photos. The best epoch is picked by validation macro-F1.

## Results

All models are scored on the **same full photos** with the same rules: the classifier gets MegaDetector's box from the SpeciesNet run, cut out the same way as its training crops. *Right* = the exact animal named (SpeciesNet's vague answers like "mammal" count as not right). *Feral caught* = a feral animal set off an alert. *False alarm* = a native animal or dingo set off one.

### Run 1 vs SpeciesNet

Run 1 learned from Victoria (ACTD) and overseas islands only. Five animals: cat, fox, native, pig, rabbit.

| Test set | Photos | Right (SpeciesNet / run 1) | Feral caught | False alarms on natives | False alarms on dingoes |
|---|---|---|---|---|---|
| ACTD, Victoria (held-out sites) | 600 | 85.3% / **88.7%** | 90.4% / **93.6%** | **0.0%** / 7.3% | – |
| QCIF, north Queensland | 8,000 | 31.9% / **41.4%** | 78.1% / **83.5%** | **0.4%** / 49.3% | **0.3%** / 86.3% |
| UNSW, NSW | 450 | **83.3%** / 42.7% | 91.3% / **97.3%** | **0.0%** / 55.3% | **1.3%** / 96.0% |
| WildObs, all of Australia | 600 | **84.2%** / 63.2% | **84.5%** / 84.3% | – | – |

- **At home, the small model wins:** on Victorian sites it never saw, it beats SpeciesNet (88.7% vs 85.3%) and names natives far better (92% vs 70%).
- **In a new region it falls apart:** it has never seen those natives or dingoes, so it forces them into cat, fox or pig. Dingoes are mostly called "fox".
- **SpeciesNet plays safe:** it almost never raises a false alarm, but often gives vague answers.
- **The region matters more than night:** in Queensland the small model is no worse at night than by day.
- **Pigs are weak (63%)**: every training pig came from overseas islands.

### Would "only alert when sure" fix it? No.

Using run 1's confidence as a cut-off (`scripts/confidence_cutoff.py`): a cut-off picked on Victoria only (0.47) brought NSW false alarms on natives from 55% to 44%. Getting them to 5% needed a cut-off of 0.90, which also dropped feral catches from 97% to 62%. In a new region the model is wrong *while fairly confident*, so it needs local training photos, not a rule.

### Run 2: how few local photos fix it?

Same recipe as run 1, plus a few photos from UNSW cameras set aside for this (equal numbers of dingo, fox, goanna, possum and quoll), and a new `dog` class for dingoes. Run 1 is the "0 photos" point.

| Test set | Model | Right | Feral caught | False alarms on natives | False alarms on dingoes |
|---|---|---|---|---|---|
| **UNSW, NSW** (393 photos, unseen stations) | SpeciesNet | 81.7% | 90.4% | 0.0% | 1.6% |
| | Run 1 (0 NSW photos) | 40.2% | 97.4% | 55.3% | 95.3% |
| | Run 2 (+50) | 64.6% | 97.4% | **9.3%** | 69.0% |
| | Run 2 (+200) | **81.9%** | 89.5% | **5.3%** | **23.3%** |
| **QCIF, Queensland** (8,000, never trained on) | SpeciesNet | 31.9% | 78.1% | 0.5% | 0.3% |
| | Run 1 (0) | 41.4% | 83.5% | 49.3% | 86.3% |
| | Run 2 (+50) | 46.0% | 83.3% | 45.8% | 68.1% |
| | Run 2 (+200) | **53.4%** | 81.3% | 41.9% | **35.6%** |
| **ACTD, Victoria** (600, home region) | Run 1 (0) | 88.7% | 93.6% | 7.3% | – |
| | Run 2 (+200) | 88.2% | 91.3% | 6.0% | – |
| **WildObs** (600) | Run 1 (0) | 63.2% | 84.3% | – | – |
| | Run 2 (+200) | 59.2% | 79.3% | – | – |

- **A handful of local photos fixes the local region.** 50 NSW photos cut false alarms on NSW natives from 55% to 9%. With 200, overall accuracy in NSW matched SpeciesNet.
- **The new dog class carries over; the native fixes don't.** In Queensland, which no model trained on, dingo false alarms fell from 86% to 36%. Native false alarms barely moved, because Queensland's natives (water rats, bandicoots, pademelons) are different species from NSW's goannas, possums and quolls. Each new region needs its own few photos.
- **Home region unchanged** (Victoria 88.7% → 88.2%).
- **The cost:** with 200 photos, feral catches dropped a little (NSW 97% → 90%, WildObs 84% → 79%). Still to check whether some foxes are now called "dog".
- **Still behind SpeciesNet on false alarms**, which stays near 0%.

### Shrinking it for the Pi

Run 2 (+200) exported with `scripts/shrink_model.py` and tested on 1,200 real test photos (laptop CPU, one photo at a time, classifier only):

| Version | Size | ms per photo | Right | Same alert as original |
|---|---|---|---|---|
| PyTorch (original) | 16.4 MB | 43.8 | 71.5% | 100% |
| ONNX | 16.1 MB | 13.3 | 71.5% | 100% |
| ONNX 8-bit | 4.9 MB | 9.1 | 34.4% | 67.2% |

ONNX gives identical answers about 3 times faster and needs no PyTorch, so the app and the Pi use it. 8-bit rounding broke this model (EfficientNet's squeeze-and-excite and Swish layers are known to suffer from it), so it isn't used.

### Limits

- One training run per model, so differences of a few points may be luck.
- UNSW cameras were baited with a white tube, which shows in many photos. The Queensland dingo result (no tubes) suggests the model learned dogs, not tubes.
- Tested on real photos from public datasets, not yet in the field.
- MegaDetector runs on a laptop here; its speed on a Pi is not measured yet.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Download | `scripts/get_*.py` | Fetch each dataset. `get_wildobs_slow.py` downloads one photo at a time and backs off when the server rate-limits. |
| 2. Check | `scripts/check_feral_data.py` | Count photos per dataset, find half-finished downloads, check disk space. |
| 3. Master list | `scripts/build_photos_csv.py` | Build `photos.csv`: one row per photo with label, site, date, day/night and split. Also copies a balanced test sample. |
| 4. Baseline | SpeciesNet (`speciesnet.scripts.run_model`) | Google's camera-trap model, run with `--country AUS`. |
| 5. Score | `scripts/score_speciesnet.py` | Accuracy per animal, confusion table, feral catch rate and false alarms, day vs night, plus a folder of failure photos. |
| 6. Train run 1 | `scripts/pack_for_kaggle.py`, `scripts/preview_pack.py`, `kaggle/feral-run1-train.ipynb` | Cut out the training animals (max 320 px), check them, zip them, train on Kaggle. |
| 7. Compare | `scripts/compare_with_speciesnet.py` | Run a trained model on the photos SpeciesNet saw and score both side by side. |
| 8. Cut-off test | `scripts/confidence_cutoff.py` | Does alerting only when the model is sure cut false alarms? |
| 9. Few-shot test | `scripts/pack_unsw_fewshot.py`, `kaggle/feral-run2-train.ipynb`, `scripts/few_shot_table.py` | Pick and cut out 50/200 UNSW photos, train run 2, make the 0/50/200 table. |
| 10. Shrink | `scripts/shrink_model.py` | Export to ONNX and 8-bit; measure size, speed and accuracy lost. |
| 11. Web app | `app/`, `Dockerfile`, `docker-compose.yml` | Upload one photo or a zip of a whole camera card; get a report (see below). |
| 12. Pi + AWS | coming next | Pi alert demo; deploy the web app on AWS. |

## Run it

```bash
# Python 3.12 environment
uv venv --python 3.12 ~/feral-env && source ~/feral-env/bin/activate
uv pip install speciesnet onnx onnxruntime

python scripts/check_feral_data.py /mnt/d/feral_data
python scripts/build_photos_csv.py --sample 150
python -m speciesnet.scripts.run_model --folders /mnt/d/feral_data/qcif/data \
    --predictions_json /mnt/d/feral_data/predictions/qcif_speciesnet.json --country AUS
python scripts/score_speciesnet.py /mnt/d/feral_data/predictions/qcif_speciesnet.json --name qcif

# after training on Kaggle (model files in a folder of your choice)
python scripts/compare_with_speciesnet.py --run run1 --run-dir /path/to/run1
python scripts/few_shot_table.py
```

## Web app

Upload a single photo, or a zip of a whole camera card (one folder per camera), and get a report: feral alerts with the photos and boxes, a "check these by eye" list, counts per animal and per camera, and a CSV download.

- **Pipeline per photo** (`app/pipeline.py`): MegaDetector finds the animal, the box is cut out exactly like the training crops, and the ONNX model names it.
- **Feral alert** when the model is at least 60% sure it's a cat, fox, rabbit or pig. **Check by eye** when it's less sure and a feral animal is one of its two best guesses, so unsure foxes are flagged instead of passing quietly.
- **Zips are never unpacked:** photos are read one at a time, so names inside a zip can't write files anywhere.
- **Tests** (`tests/`) run with fake models, so they need no downloads, and run on GitHub Actions with a Docker build on every push.

A first check on a 42-photo test card (6 photos per animal, from UNSW and WildObs test cameras): no false alarms on the 12 dingoes and natives; 25 of 30 feral animals flagged (18 alerts and 7 to check); 3 of 6 pigs missed (called native); about 2.6 seconds a photo on a laptop CPU, mostly MegaDetector. Too small a sample for firm numbers, but it shows the weak spot: pigs.

```bash
# with Docker (needs feral_fp32.onnx + classes.json from shrink_model.py)
docker compose up --build        # then open http://localhost:8000

# or straight from your Python environment
pip install -r requirements-app.txt
uvicorn app.main:app --reload
```

## Build log

Day-by-day notes, including the problems and how they were fixed: [docs/build_log.md](docs/build_log.md)
