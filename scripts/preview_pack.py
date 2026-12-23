"""
Show how pack_for_kaggle.py turns photos into training crops.

For a few random photos per animal it saves one side-by-side picture:
  left  = the full camera photo (Island: with the box it cuts along, in red)
  right = the crop that goes into the Kaggle zip (shrunk to max 320 px)

Usage
  python preview_pack.py            # 3 photos per animal and dataset
  python preview_pack.py --per 6    # more
Output: ~/pack_preview/  (open with:  cd ~/pack_preview && explorer.exe .)
Nothing is written to the zip; this is only for looking.
"""
import argparse
import io
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

import pack_for_kaggle as pk

H = 480  # height of each half of the picture


def side_by_side(left, right, title):
    cw, ch = right.size  # real crop size, before resizing for display
    left = ImageOps.contain(left, (int(H * 1.6), H))
    right = ImageOps.contain(right, (H, H))
    out = Image.new("RGB", (left.width + right.width + 30, H + 40), "white")
    out.paste(left, (0, 40))
    out.paste(right, (left.width + 30, 40))
    d = ImageDraw.Draw(out)
    d.text((5, 5), title, fill="black")
    d.text((5, 22), "full photo", fill="gray")
    d.text((left.width + 35, 22), f"crop that goes to Kaggle (really {cw}x{ch} px, enlarged here)", fill="gray")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=3, help="photos per animal and dataset")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rows = [r for r in pk.choose_rows() if r["split"] == "train"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["label"])].append(r)
    random.seed(args.seed)

    print("Reading Island boxes ...")
    boxes, sizes = pk.load_island_boxes(pk.ROOT / "island_conservation" / "island_conservation_camera_traps_1.02.zip")
    names = set(sizes)
    by_base = {}
    for n in names:
        by_base.setdefault(n.rsplit("/", 1)[-1], n)

    out_dir = Path.home() / "pack_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for (ds, lab), rs in sorted(groups.items()):
        for r in random.sample(rs, min(args.per, len(rs))):
            items, problem = pk.crops_for(r, boxes, sizes, names, by_base, 320)
            if not items:
                print(f"  skipped {r['path']}: {problem}")
                continue
            full_path = pk.full(r["path"])
            if full_path.exists():
                with Image.open(full_path) as im:
                    full_im = ImageOps.exif_transpose(im).convert("RGB")
            else:  # ACTD raw photo not on disk: show the original crop instead
                with Image.open(pk.full(r["crop_path"])) as im:
                    full_im = ImageOps.exif_transpose(im).convert("RGB")
            d = ImageDraw.Draw(full_im)
            for _, _, row in items:
                if row["box"]:
                    l, t, w, hh = map(int, row["box"].split(","))
                    d.rectangle([l, t, l + w, t + hh], outline="red", width=max(3, full_im.width // 300))
            crop = Image.open(io.BytesIO(items[0][1])).convert("RGB")
            note = "box from LILA's labels (+10% margin)" if ds == "island" else "ACTD's own ready-made crop"
            title = f"{lab} | {ds} | {r['daynight']} | {note} | {len(items)} crop(s) from this photo"
            name = f"{lab}_{ds}_{made:02d}.jpg"
            side_by_side(full_im, crop, title).save(out_dir / name, quality=90)
            made += 1
    print(f"Saved {made} pictures to {out_dir}")
    print("Open them with:  cd ~/pack_preview && explorer.exe .")


if __name__ == "__main__":
    main()
