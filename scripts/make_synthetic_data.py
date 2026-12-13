"""Create a tiny FAKE dataset with the exact NIH folder/CSV layout.

Used only to smoke-test the whole pipeline on a laptop CPU in a few minutes before
spending GPU hours on the real 45 GB dataset. Each label is drawn as a bright blob at
a label-specific position, so a model can learn it and Grad-CAM has something to find.

    python scripts/make_synthetic_data.py --out data/synthetic --patients 240
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
PREV = [.10, .03, .12, .18, .05, .06, .02, .05, .04, .02, .02, .02, .03, .01]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--patients", type=int, default=240)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)
    root = Path(a.out)
    img_dir = root / "images_001" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    pos = {lab: (rng.randint(40, a.size - 40), rng.randint(40, a.size - 40)) for lab in LABELS}

    rows, boxes = [], []
    for pid in range(1, a.patients + 1):
        for fu in range(rng.randint(1, 4)):
            name = f"{pid:08d}_{fu:03d}.png"
            present = [lab for lab, pr in zip(LABELS, PREV) if rng.rand() < pr * 2.5]
            img = Image.new("L", (a.size, a.size), 30)
            d = ImageDraw.Draw(img)
            d.ellipse([a.size * .15, a.size * .1, a.size * .85, a.size * .95], fill=70)  # "thorax"
            for lab in present:
                x, y = pos[lab]
                r = rng.randint(10, 18)
                d.ellipse([x - r, y - r, x + r, y + r], fill=int(rng.randint(150, 230)))
                s = 1024 / a.size
                boxes.append([name, "Infiltrate" if lab == "Infiltration" else lab,
                              (x - r) * s, (y - r) * s, 2 * r * s, 2 * r * s])
            arr = np.asarray(img.filter(ImageFilter.GaussianBlur(2))).astype(np.int16)
            arr = np.clip(arr + rng.randint(-15, 16, arr.shape), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(img_dir / name)
            rows.append({"Image Index": name, "Finding Labels": "|".join(present) or "No Finding",
                         "Follow-up #": fu, "Patient ID": pid, "Patient Age": int(rng.randint(20, 85)),
                         "Patient Gender": rng.choice(["M", "F"]), "View Position": rng.choice(["PA", "AP"]),
                         "OriginalImage[Width": 1024, "Height]": 1024,
                         "OriginalImagePixelSpacing[x": 0.143, "y]": 0.143})
    df = pd.DataFrame(rows)
    df.to_csv(root / "Data_Entry_2017.csv", index=False)
    test_p = set(rng.choice(df["Patient ID"].unique(), int(a.patients * .2), replace=False))
    (root / "test_list.txt").write_text("\n".join(df[df["Patient ID"].isin(test_p)]["Image Index"]))
    (root / "train_val_list.txt").write_text("\n".join(df[~df["Patient ID"].isin(test_p)]["Image Index"]))
    pd.DataFrame(boxes, columns=["Image Index", "Finding Label", "Bbox [x", "y", "w", "h]"]).to_csv(
        root / "BBox_List_2017.csv", index=False)
    print(f"{len(df)} synthetic images for {a.patients} patients -> {root}")


if __name__ == "__main__":
    main()
