# Build log

## 11 Dec 2026: data pipeline and baseline runs

**Done**
- Checked all five datasets on disk: about 72,000 photos. Removed 11 half-finished Island Conservation downloads and re-ran that download. All 13,017 listed photos were processed; 4 no longer exist on the server (404).
- Set up a Python 3.12 environment and installed SpeciesNet 5.0.6. Started the baseline run on the 8,000 QCIF photos. It runs on CPU at about 3–4 seconds per photo, so about 9 hours.
- Built `photos.csv` (one row per photo) with shared labels, camera sites, dates, day/night and train/val/test splits. Copied a balanced test sample (150 per dataset and label) for SpeciesNet.
- Wrote the scoring script, ready for the finished SpeciesNet runs.

**Problems and fixes**
- *Ubuntu blocked pip* (Python 3.14, "externally-managed-environment", no `ensurepip`). Used `uv` to make a separate Python 3.12 environment, which also suits PyTorch better than 3.14.
- *Two SpeciesNet runs at once.* Pasting the start command twice launched two copies writing to the same file. Stopped both and restarted one. Lesson: check `jobs` before starting a background run.
- *WildObs downloads rate-limited.* The original downloader sent many requests at once, and the ALA image server answered "429 Too Many Requests" for almost every photo. Wrote `get_wildobs_slow.py`: one photo at a time with a 1-second pause, waits longer after each 429 (respects `Retry-After`), and writes to a `.part` file first so stopped downloads never leave broken photos. Capped at 800 per species for the test set. Got 1,797 new photos with no errors.
- *ACTD has no camera site IDs.* Its label file only has "animal" or "person" boxes. Every photo's EXIF had the camera model (Reconyx HyperFire) and the exact time taken, so I grouped photos into "camera-days" and split by those. A burst of photos from one camera can't end up in both training and testing.
- *ACTD lumps species together.* About 11,000 photos are in groups like "Large animals", "Small animals" and "Others", which could hide feral animals (rabbits, rats, deer). Labelled them `mixed` and left them out of training and scoring instead of guessing.
- *ACTD duplicates.* 9,326 photos appear in more than one ACTD sub-set. Kept one copy of each. This also showed that the "Bird" folder in ACTD's feral subset is the same birds as the other subsets, so they're native, not introduced birds as I first assumed.

**Things the data showed**
- There are no dogs or dingoes in the training data, only in the tests. The UNSW dingo photos are kept aside to test learning from a few examples.
- Pigs in training come only from overseas islands. WildObs pigs will test whether that carries over to Australia.
- Most photos are taken at night (about two-thirds of ACTD and 80% of UNSW), so night accuracy matters most.

**Next**
- Score SpeciesNet on QCIF, then run it on the test sample overnight.
- Look at 50 photos it got wrong and note patterns.

## 13 Dec 2026
- Scored SpeciesNet on QCIF (8,000) and a 1,650-photo sample (ACTD, UNSW, WildObs): it catches 78–91% of feral animals with 0–0.7% false alarms; misses are mostly vague answers ("animal", "mammal").
- Feral catch drops 8–10 points at night on ACTD and WildObs (foxes, rabbits, pigs), but not for cats; north Queensland natives are named correctly only 16% of the time.
- Fixed the scorer (vague mixed groups like "rodent" no longer count as native; day vs night per animal) and wrote the Kaggle packer for run 1.

## 12–18 Dec 2026: run 1
- Packed 27,371 training crops into one 436 MB zip: ACTD's ready-made crops plus Island Conservation animals cut along LILA's boxes, shrunk to at most 320 px, natives capped so they don't swamp the rest. Checked a preview of the cut-outs before uploading.
- Trained EfficientNet-B0 on Kaggle (T4 GPU, 10 epochs, best epoch 6). On ACTD crops from held-out sites: 93.8% right, 91.8% of feral animals caught, 2.5% false alarms. Pigs were weakest (63% on validation).
- Dog/dingo had fewer than 30 training crops, so run 1 only knows 5 animals.
- *Problem:* the newest MLflow refused the old folder-based log. Switched to a small `mlflow.db` file.

## 19 Dec 2026: run 1 vs SpeciesNet on the same photos
- Wrote `compare_with_speciesnet.py`: it reuses MegaDetector's boxes from the SpeciesNet run, cuts each animal out like the training crops, and scores both models with the same rules. 9,650 photos in about 5 minutes.
- Run 1 beats SpeciesNet at home (88.7% vs 85.3%), but in NSW and Queensland about half the natives and nearly all dingoes set off a feral alert. The drop from changing region is much bigger than the drop at night.

## 21 Dec 2026: confidence cut-off
- Tried alerting only when the model is sure. A fair cut-off (picked on Victoria only) barely helped in NSW (natives 55% → 44%), and strict ones threw away most real catches. The model is confidently wrong on animals it has never seen.

## 22 Dec 2026: run 2, the few-shot test
- Picked 200 photos from the UNSW cameras kept aside: 40 each of dingo, fox, goanna, possum and quoll, spread across cameras and at least 30 minutes apart. Ran MegaDetector on them and cut out the animals. Checked a preview: a few night shots are very dark, and many show UNSW's white bait tube.
- Trained two models on Kaggle with the same recipe as run 1: +50 photos and +200 photos, with a new `dog` class. The few photos are repeated to about 2,000 per epoch so they aren't lost among 19,000 others.
- *Problem:* the pool and test cameras were split by camera, but some cameras share a station (`PS1#CamA`, `PS1#CamB`). Scored UNSW only on the 393 test photos from stations never used for training, for every model including run 1.
- 50 NSW photos cut false alarms on NSW natives from 55% to 9%; 200 brought accuracy in NSW to SpeciesNet's level (82%). In Queensland the dog class helped (dingo false alarms 86% → 36%) but native false alarms barely moved. Victoria unchanged.

**Next**
- Export to ONNX and 8-bit; measure size, speed and accuracy lost (`shrink_model.py`).
- Pi alert demo, then the upload-and-report website.

## 23–24 Dec 2026: shrinking the model, and the web app
- Exported run 2 (+200) to ONNX: identical answers on 1,200 test photos, about 3 times faster than PyTorch (13 ms vs 44 ms a photo on the laptop). The 8-bit version was 4.9 MB but only 34% right (vs 72%), so it isn't used.
- Built a FastAPI web app: upload one photo or a zip of a whole camera card; MegaDetector finds the animal, the ONNX model names it, and a report lists feral alerts, photos to check by eye, and counts per animal and camera, with a CSV download.
- *Problem:* a blurry night fox came out as "dog, 47% sure", so no alert. Added a "check by eye" list: under 60% sure, with a feral animal in its top two guesses, a photo goes to a human instead of passing quietly.
- *Problem:* a zip's file names could point outside the upload folder. The app never unpacks zips; it reads each photo straight from the zip.
- First test card (42 photos): no false alarms on dingoes or natives, 25 of 30 ferals flagged, but 3 of 6 pigs missed.
- Added a Dockerfile, Docker Compose and GitHub Actions (tests plus a Docker build on every push).

**Next**
- Deploy on AWS; Pi alert demo when the Pi is back (4 Jan); a run 3 with Australian pig photos.
