"""Resize every NIH PNG (1024x1024) once to 256x256 grayscale and store it in a cache folder.

Decoding 1024px PNGs is the main bottleneck when training; doing it once saves hours.
On Kaggle (4 CPU cores) this takes roughly 30-60 minutes for all 112,120 images and
uses about 4-5 GB. Save /kaggle/working/cxr_256 as a Kaggle Dataset afterwards so you
never have to repeat it (see README, step 3).

    python scripts/preresize.py --out /kaggle/working/cxr_256 --size 256
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import find_data_root, index_images  # noqa: E402


def _resize(args):
    src, dst, size = args
    if os.path.exists(dst):
        return 0
    img = Image.open(src).convert("L")
    img = img.resize((size, size), Image.BILINEAR)  # images are square
    img.save(dst)  # no optimize=True: much faster
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="auto")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()

    root = find_data_root(a.root)
    imgs = index_images(root)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(src, os.path.join(a.out, name), a.size) for name, src in imgs.items()]
    print(f"Resizing {len(jobs)} images from {root} -> {a.out}")
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_resize, jobs, chunksize=64)):
            done += r
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"Done. {done} new files written.")


if __name__ == "__main__":
    main()
