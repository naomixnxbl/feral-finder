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
