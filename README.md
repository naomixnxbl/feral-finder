# Feral Finder

Spotting feral animals (cats, foxes, rabbits and pigs) in Australian camera trap photos, with a model small enough to run on a Raspberry Pi in the field.

**Status: work in progress (December 2026).** Data pipeline and baseline runs are done. Training, the Pi build and results are next.

## The question

Camera traps take millions of photos, and most are empty or show native animals. Rangers need to know fast when a feral predator or pest turns up. Big general models like Google's SpeciesNet are accurate but slow without a GPU. This project asks:

1. How well does SpeciesNet do on Australian feral animals, especially at night and in places it hasn't seen?
2. Can a much smaller model, trained on Australian data, match it while running on a Raspberry Pi?
3. Does it still work in a new region, and can it learn a new animal (dingoes) from only a few photos?

## Data

About 72,000 photos from five public datasets. Photos are not in this repo.

| Dataset | Where | Used for | Licence / credit |
|---|---|---|---|
| Australian Camera Trap Data (ACTD) | Victoria | Training, validation, test | See the ACTD page on figshare (reuse terms being confirmed) |
| Island Conservation Camera Traps (LILA BC) | Islands in Chile, Palau and elsewhere | Training (cats, rabbits, pigs) | CDLA-Permissive |
| QCIF camera trap set | Queensland | Test only | Check source terms |
| UNSW Predators | NSW | Test, plus a few-shot pool | Check source terms |
| WildObs, via the Atlas of Living Australia | Several states | Test on new regions | CC BY-NC: each photo's creator is credited in `wildobs_<species>.csv` |

Every photo is mapped to one shared label: `cat`, `fox`, `rabbit`, `pig`, `dog` (incl. dingo), `other_introduced`, `native`, or `mixed`. A feral alert fires on cat, fox, rabbit or pig.

### Fair splits

Photos from the same camera site never appear in both training and testing, so the model can't pass by memorising backgrounds. ACTD has no site IDs, so sites are rebuilt from each photo's EXIF data ("camera-days": camera model + photo size + date). Splits use a hash of the site name, so they're the same on every run.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Download | `scripts/get_*.py` | Fetch each dataset. `get_wildobs_slow.py` downloads one photo at a time and backs off when the server rate-limits. |
| 2. Check | `scripts/check_feral_data.py` | Count photos per dataset, find half-finished downloads, check disk space. |
| 3. Master list | `scripts/build_photos_csv.py` | Build `photos.csv`: one row per photo with label, site, date, day/night and split. Also copies a balanced test sample. |
| 4. Baseline | SpeciesNet (`speciesnet.scripts.run_model`) | Google's camera-trap model, run with `--country AUS`. |
| 5. Score | `scripts/score_speciesnet.py` | Accuracy per animal, a confusion table, feral alert catch rate and false alarms, day vs night, plus a folder of failure photos to review. |
| 6. Train | coming next | Small classifier trained on ACTD + Island Conservation. |
| 7. Pi + app | coming next | Shrink the model, run it on a Raspberry Pi, alert backend. |

## Run it

```bash
# Python 3.12 environment
uv venv --python 3.12 ~/feral-env && source ~/feral-env/bin/activate
uv pip install speciesnet

python scripts/check_feral_data.py /mnt/d/feral_data
python scripts/build_photos_csv.py --sample 150
python -m speciesnet.scripts.run_model --folders /mnt/d/feral_data/qcif/data \
    --predictions_json /mnt/d/feral_data/predictions/qcif_speciesnet.json --country AUS
python scripts/score_speciesnet.py /mnt/d/feral_data/predictions/qcif_speciesnet.json --name qcif
```

## Results

Coming soon: SpeciesNet baseline, then the small model, then on-device speed on the Pi.

## Build log

Day-by-day notes, including the problems and how they were fixed: [docs/build_log.md](docs/build_log.md)
