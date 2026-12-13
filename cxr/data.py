"""Data loading for NIH ChestX-ray14.

Steps handled here
  1. find the dataset folder and index every PNG (images are spread over
     images_001/images ... images_012/images on Kaggle)
  2. read Data_Entry_2017.csv and turn 'Finding Labels' (e.g. "Effusion|Mass")
     into a 14-dim multi-hot vector ("No Finding" = all zeros)
  3. make LEAKAGE-SAFE splits: every image of a patient goes to exactly one of
     train / val / test (patients have many follow-up X-rays; splitting by image
     would put the same lungs in train and test and inflate AUROC)
  4. a torch Dataset + transforms that are identical for all three models

Run directly to create and inspect the splits:
    python -m cxr.data --config configs/default.yaml
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .utils import base_parser, ensure_dir, load_config, save_json

CANDIDATE_ROOTS = [
    "/kaggle/input/data",
    "/kaggle/input/nih-chest-xrays/data",
    "/kaggle/input/nih-chest-xrays",
    "data/nih",
    "data",
]


# --------------------------------------------------------------------------- locating files
def find_data_root(root):
    if root and root != "auto":
        if not Path(root, "Data_Entry_2017.csv").exists():
            raise FileNotFoundError(f"Data_Entry_2017.csv not found in {root}")
        return root
    for c in CANDIDATE_ROOTS:
        if Path(c, "Data_Entry_2017.csv").exists():
            return c
    # last resort: search one level down from /kaggle/input
    hits = glob.glob("/kaggle/input/**/Data_Entry_2017.csv", recursive=True)
    if hits:
        return str(Path(hits[0]).parent)
    raise FileNotFoundError("Could not find Data_Entry_2017.csv; set data.root in the config.")


def index_images(root):
    """Return {file name: full path} for every PNG under root."""
    paths = glob.glob(os.path.join(root, "images*", "**", "*.png"), recursive=True)
    if not paths:
        paths = glob.glob(os.path.join(root, "**", "*.png"), recursive=True)
    return {os.path.basename(p): p for p in paths}


# --------------------------------------------------------------------------- metadata + labels
def load_metadata(cfg):
    root = find_data_root(cfg["data"]["root"])
    labels = cfg["labels"]
    df = pd.read_csv(os.path.join(root, "Data_Entry_2017.csv"))
    df = df.rename(columns={"Image Index": "image", "Finding Labels": "findings",
                            "Patient ID": "patient_id", "View Position": "view",
                            "Patient Age": "age", "Patient Gender": "sex",
                            "Follow-up #": "follow_up"})
    df = df[df["view"].isin(cfg["data"]["view_positions"])].copy()

    # multi-hot targets
    for lab in labels:
        df[lab] = df["findings"].str.split("|").apply(lambda xs, l=lab: int(l in xs))

    img_index = index_images(root)
    df["path"] = df["image"].map(img_index)
    missing = df["path"].isna().sum()
    if missing:
        print(f"[data] warning: {missing} images listed in the CSV were not found on disk; dropping them")
        df = df.dropna(subset=["path"])
    return root, df.reset_index(drop=True)


# --------------------------------------------------------------------------- splitting
def _split_patients(patients, fraction, rng):
    patients = np.array(sorted(patients))
    rng.shuffle(patients)
    n = int(round(len(patients) * fraction))
    return set(patients[:n]), set(patients[n:])


def make_splits(cfg, df, root):
    rng = np.random.RandomState(cfg["seed"])
    d = cfg["data"]
    if d["split_mode"] == "official" and Path(root, "test_list.txt").exists():
        test_imgs = set(Path(root, "test_list.txt").read_text().split())
        test_pat = set(df.loc[df["image"].isin(test_imgs), "patient_id"])
        rest_pat = set(df["patient_id"]) - test_pat
    else:
        test_pat, rest_pat = _split_patients(df["patient_id"].unique(), d["test_fraction"], rng)
    val_pat, train_pat = _split_patients(list(rest_pat), d["val_fraction"], rng)

    if d.get("train_fraction", 1.0) < 1.0:
        train_pat, _ = _split_patients(list(train_pat), d["train_fraction"], rng)

    split = {
        "train": df[df["patient_id"].isin(train_pat)],
        "val": df[df["patient_id"].isin(val_pat)],
        "test": df[df["patient_id"].isin(test_pat)],
    }
    check_no_leakage(split)
    return {k: v.reset_index(drop=True) for k, v in split.items()}


def check_no_leakage(split):
    """Hard fail if any patient appears in more than one split."""
    names = list(split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = set(split[names[i]]["patient_id"])
            b = set(split[names[j]]["patient_id"])
            overlap = a & b
            assert not overlap, f"Patient leakage between {names[i]} and {names[j]}: {list(overlap)[:5]}"
    print("[data] leakage check passed: no patient appears in two splits")


def split_stats(split, labels):
    stats = {}
    for name, d in split.items():
        stats[name] = {
            "images": int(len(d)),
            "patients": int(d["patient_id"].nunique()),
            "no_finding_pct": float(100 * (d[labels].sum(axis=1) == 0).mean()),
            "positives": {lab: int(d[lab].sum()) for lab in labels},
            "prevalence_pct": {lab: float(100 * d[lab].mean()) for lab in labels},
        }
    return stats


def get_splits(cfg, save=True):
    """Create (or reload) the splits. Saved CSVs make every model use identical data."""
    out = Path(cfg["output_dir"], "splits")
    if all(Path(out, f"{s}.csv").exists() for s in ("train", "val", "test")):
        split = {s: pd.read_csv(Path(out, f"{s}.csv")) for s in ("train", "val", "test")}
        # paths may differ between machines -> re-resolve if needed
        if not Path(split["train"]["path"].iloc[0]).exists():
            root, df = load_metadata(cfg)
            pmap = dict(zip(df["image"], df["path"]))
            for s in split:
                split[s]["path"] = split[s]["image"].map(pmap)
        return split
    root, df = load_metadata(cfg)
    split = make_splits(cfg, df, root)
    if save:
        ensure_dir(out)
        for s, d in split.items():
            d.to_csv(Path(out, f"{s}.csv"), index=False)
        save_json(split_stats(split, cfg["labels"]), Path(out, "split_stats.json"))
    return split


# --------------------------------------------------------------------------- dataset + transforms
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(cfg, train):
    """Medically plausible augmentation: small rotations/shifts/zoom and mild
    brightness/contrast changes. No vertical flips; horizontal flips off by
    default because anatomy is not left-right symmetric (heart, aortic knob)."""
    from torchvision import transforms as T
    d = cfg["data"]
    size, resize_to = d["image_size"], d["resize_to"]
    if train:
        ops = [
            T.Resize(resize_to),
            T.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.95, 1.08)),
            T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
        if d.get("hflip"):
            ops.append(T.RandomHorizontalFlip())
    else:
        ops = [T.Resize(resize_to), T.CenterCrop(size)]
    ops += [T.Grayscale(num_output_channels=3), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def cached_path(path, cache_dir):
    if cache_dir:
        c = Path(cache_dir, os.path.basename(path))
        if c.exists():
            return str(c)
    return path


class ChestXrayDataset:
    def __init__(self, df, labels, transform, cache_dir=None):
        import torch  # noqa: F401  (keeps the module importable without torch)
        self.df = df.reset_index(drop=True)
        self.labels = labels
        self.transform = transform
        self.cache_dir = cache_dir if cache_dir and Path(cache_dir).exists() else None
        self.targets = self.df[labels].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        import torch
        p = cached_path(self.df.at[i, "path"], self.cache_dir)
        img = Image.open(p).convert("L")  # some NIH PNGs are RGBA; force 1 channel
        x = self.transform(img)
        return x, torch.from_numpy(self.targets[i]), i


def make_loader(cfg, df, train, batch_size, shuffle=None):
    import torch
    from .utils import seed_worker
    ds = ChestXrayDataset(df, cfg["labels"], build_transforms(cfg, train), cfg["data"].get("cache_dir"))
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=train if shuffle is None else shuffle,
        num_workers=cfg["data"]["num_workers"], pin_memory=torch.cuda.is_available(),
        drop_last=train, worker_init_fn=seed_worker, generator=g,
        persistent_workers=cfg["data"]["num_workers"] > 0)


def load_display_image(path, cfg):
    """Image exactly as the eval transform sees it (before normalisation), for overlays."""
    from torchvision import transforms as T
    d = cfg["data"]
    img = Image.open(cached_path(path, cfg["data"].get("cache_dir"))).convert("L")
    img = T.CenterCrop(d["image_size"])(T.Resize(d["resize_to"])(img))
    return np.asarray(img)


if __name__ == "__main__":
    args = base_parser("Create patient-wise splits and print statistics").parse_args()
    cfg = load_config(args.config, args.set)
    split = get_splits(cfg)
    stats = split_stats(split, cfg["labels"])
    for s, st in stats.items():
        print(f"{s:5s}: {st['images']:6d} images | {st['patients']:5d} patients | "
              f"No Finding {st['no_finding_pct']:.1f}%")
    print("\nLabel prevalence in train (%):")
    for lab, v in stats["train"]["prevalence_pct"].items():
        print(f"  {lab:20s} {v:5.2f}")
