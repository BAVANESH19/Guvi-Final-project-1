"""Grad-CAM: which image regions pushed the logit of one label up?

    python -m cxr.gradcam --model resnet18            # key test cases -> outputs/gradcam/<model>/
    python -m cxr.gradcam --model resnet18 --image path/to/xray.png --label Effusion

For each label in gradcam.labels_to_show, picks the most confident TRUE positive and the
most confident FALSE positive in the test set, so the report shows both success and failure.
If NIH's BBox_List_2017.csv covers the image, the radiologist box is drawn in green for a
qualitative check (Grad-CAM is coarse: expect overlap, not pixel accuracy).
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from .data import build_transforms, find_data_root, get_splits, load_display_image  # noqa: E402
from .models import load_checkpoint  # noqa: E402
from .utils import base_parser, ensure_dir, get_device, load_config, load_json  # noqa: E402


class GradCAM:
    def __init__(self, model):
        self.model = model.eval()
        for m in model.modules():  # in-place ReLUs break gradient hooks
            if isinstance(m, nn.ReLU):
                m.inplace = False
        self.acts = None
        self.grads = None
        model.gradcam_layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        if not out.requires_grad:  # normal no_grad inference pass: nothing to record
            return
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_idx):
        """x: (1,3,H,W) tensor. Returns (cam HxW in [0,1], probability)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)          # channel importance
        cam = F.relu((w * self.acts).sum(1, keepdim=True))       # weighted sum of maps
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logits[0, class_idx]).item()


def overlay(gray, cam, alpha=0.4):
    heat = plt.get_cmap("jet")(cam)[..., :3]
    base = np.repeat((gray / 255.0)[..., None], 3, axis=2)
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def load_bboxes(cfg):
    try:
        root = find_data_root(cfg["data"]["root"])
    except FileNotFoundError:
        return {}
    f = Path(root, "BBox_List_2017.csv")
    if not f.exists():
        return {}
    b = pd.read_csv(f).iloc[:, :6]
    b.columns = ["image", "label", "x", "y", "w", "h"]
    b["label"] = b["label"].replace({"Infiltrate": "Infiltration"})
    return {k: g for k, g in b.groupby("image")}


def draw_boxes(ax, boxes, cfg):
    """BBoxes are in 1024px coords; map them through Resize(256) + CenterCrop(224)."""
    s = cfg["data"]["resize_to"] / 1024.0
    off = (cfg["data"]["resize_to"] - cfg["data"]["image_size"]) / 2
    for _, r in boxes.iterrows():
        ax.add_patch(plt.Rectangle((r.x * s - off, r.y * s - off), r.w * s, r.h * s,
                                   fill=False, ec="lime", lw=1.5))
        ax.text(r.x * s - off, r.y * s - off - 2, r.label, color="lime", fontsize=6)


def cam_for_path(cam_engine, path, cfg, label, device):
    labels = cfg["labels"]
    tf = build_transforms(cfg, train=False)
    x = tf(Image.open(path).convert("L")).unsqueeze(0).to(device)
    cam, prob = cam_engine(x, labels.index(label))
    return load_display_image(path, cfg), cam, prob


def key_cases(cfg, name, device):
    out_dir = ensure_dir(Path(cfg["output_dir"], "gradcam", name))
    model, _ = load_checkpoint(Path(cfg["output_dir"], name, "best.pt"), cfg, device)
    engine = GradCAM(model)
    labels = cfg["labels"]
    d = np.load(Path(cfg["output_dir"], name, "preds_test.npz"), allow_pickle=True)
    y, p, imgs = d["y"], d["p"], d["images"]
    th = load_json(Path(cfg["output_dir"], name, "thresholds.json"))
    test = get_splits(cfg)["test"].set_index("image")
    boxes = load_bboxes(cfg)

    cases = []
    for lab in cfg["gradcam"]["labels_to_show"]:
        k = labels.index(lab)
        tp = np.where((y[:, k] == 1) & (p[:, k] >= th[lab]))[0]
        fp = np.where((y[:, k] == 0) & (p[:, k] >= th[lab]))[0]
        n = cfg["gradcam"]["cases_per_label"]
        # prefer TPs that have a radiologist box (lets us sanity-check localisation)
        tp_sorted = sorted(tp, key=lambda i: (imgs[i] not in boxes, -p[i, k]))
        for i in tp_sorted[: max(1, n - 1)]:
            cases.append((lab, i, "true positive"))
        for i in fp[np.argsort(-p[fp, k])][:1]:
            cases.append((lab, i, "false positive"))

    if not cases:
        print("[gradcam] no cases above threshold; nothing to show")
        return
    cols = 4
    rows = int(np.ceil(len(cases) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.9))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (lab, i, kind) in zip(np.atleast_1d(axes).flat, cases):
        img_name = imgs[i]
        gray, cam, prob = cam_for_path(engine, test.at[img_name, "path"], cfg, lab, device)
        ax.imshow(overlay(gray, cam))
        if img_name in boxes:
            draw_boxes(ax, boxes[img_name], cfg)
        truth = test.at[img_name, "findings"]
        ax.set_title(f"{lab} p={prob:.2f} (thr {th[lab]:.2f})\n{kind}\ntruth: {truth[:32]}", fontsize=7)
        plt.imsave(out_dir / f"{lab}_{kind.replace(' ', '_')}_{img_name}", overlay(gray, cam))
    fig.suptitle(f"Grad-CAM key cases: {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam_grid.png", dpi=150)
    plt.close(fig)
    print(f"[gradcam] {len(cases)} cases -> {out_dir}")


def main():
    p = base_parser("Grad-CAM visualisations")
    p.add_argument("--model", default="resnet18")
    p.add_argument("--image")
    p.add_argument("--label")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    device = get_device()
    if a.image:
        model, _ = load_checkpoint(Path(cfg["output_dir"], a.model, "best.pt"), cfg, device)
        gray, cam, prob = cam_for_path(GradCAM(model), a.image, cfg, a.label, device)
        dst = Path(cfg["output_dir"], "gradcam", f"single_{a.label}_{os.path.basename(a.image)}")
        ensure_dir(dst.parent)
        plt.imsave(dst, overlay(gray, cam))
        print(f"{a.label}: p={prob:.3f} -> {dst}")
    else:
        key_cases(cfg, a.model, device)


if __name__ == "__main__":
    main()
