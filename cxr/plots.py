"""Figures for the report.

    python -m cxr.plots

Writes to outputs/figures/: learning_curves.png, auroc_per_label.png, roc_curves_<model>.png,
pr_curves_<model>.png, calibration.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .utils import base_parser, ensure_dir, load_config  # noqa: E402

MODELS = ["resnet18", "vgg19", "custom_cnn"]
NICE = {"resnet18": "ResNet-18", "vgg19": "VGG-19", "custom_cnn": "Custom CNN"}
COLORS = {"resnet18": "#2a6fdb", "vgg19": "#e07b39", "custom_cnn": "#3a9e6f"}


def available(cfg, fname):
    return [m for m in MODELS if Path(cfg["output_dir"], m, fname).exists()]


def learning_curves(cfg, out):
    ms = available(cfg, "history.json")
    if not ms:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in ms:
        h = pd.DataFrame(json.load(open(Path(cfg["output_dir"], m, "history.json"))))
        ax[0].plot(h["epoch"], h["train_loss"], "-o", ms=3, color=COLORS[m], label=f"{NICE[m]} train")
        ax[0].plot(h["epoch"], h["val_loss"], "--o", ms=3, color=COLORS[m], alpha=.6, label=f"{NICE[m]} val")
        ax[1].plot(h["epoch"], h["val_mean_auroc"], "-o", ms=3, color=COLORS[m], label=NICE[m])
    ax[0].set(title="Loss", xlabel="epoch", ylabel="weighted BCE")
    ax[1].set(title="Validation mean AUROC (14 labels)", xlabel="epoch", ylabel="AUROC")
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


def auroc_bars(cfg, out):
    f = Path(cfg["output_dir"], "comparison", "per_label_auroc.csv")
    if not f.exists():
        return
    au = pd.read_csv(f, index_col=0).drop(index="MEAN", errors="ignore")
    ms = [m for m in MODELS if m in au.columns]
    x = np.arange(len(au))
    w = 0.8 / len(ms)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, m in enumerate(ms):
        ax.bar(x + i * w - 0.4 + w / 2, au[m], w, label=f"{NICE[m]} (mean {au[m].mean():.3f})", color=COLORS[m])
    ax.set_xticks(x, au.index, rotation=40, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color="k", lw=.5)
    ax.set_ylabel("test AUROC")
    ax.set_title("Per-label test AUROC by model")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "auroc_per_label.png", dpi=150)
    plt.close(fig)


def roc_pr_curves(cfg, out):
    labels = cfg["labels"]
    for m in available(cfg, "preds_test.npz"):
        d = np.load(Path(cfg["output_dir"], m, "preds_test.npz"), allow_pickle=True)
        y, p = d["y"], d["p"]
        for kind in ("roc", "pr"):
            fig, axes = plt.subplots(3, 5, figsize=(16, 9.5))
            for k, lab in enumerate(labels):
                a = axes.flat[k]
                if y[:, k].min() == y[:, k].max():
                    a.set_title(f"{lab}\n(no positives)")
                    continue
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
                    a.plot(fpr, tpr, color=COLORS[m])
                    a.plot([0, 1], [0, 1], "k--", lw=.5)
                    a.set_xlabel("FPR", fontsize=7)
                    a.set_ylabel("TPR", fontsize=7)
                else:
                    pr, rc, _ = precision_recall_curve(y[:, k], p[:, k])
                    a.plot(rc, pr, color=COLORS[m])
                    a.axhline(y[:, k].mean(), color="k", ls="--", lw=.5)  # random baseline
                    a.set_xlabel("recall", fontsize=7)
                    a.set_ylabel("precision", fontsize=7)
                a.set_title(lab, fontsize=9)
                a.tick_params(labelsize=7)
            axes.flat[-1].axis("off")
            fig.suptitle(f"{NICE[m]}: {'ROC' if kind == 'roc' else 'Precision-recall'} curves (test)")
            fig.tight_layout()
            fig.savefig(out / f"{kind}_curves_{m}.png", dpi=120)
            plt.close(fig)


def calibration(cfg, out):
    ms = available(cfg, "metrics.json")
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=.7, label="perfect")
    for m in ms:
        met = json.load(open(Path(cfg["output_dir"], m, "metrics.json")))
        r = pd.DataFrame(met["reliability"])
        ax.plot(r["mean_pred"], r["frac_pos"], "-o", ms=3, color=COLORS[m], label=f"{NICE[m]} (ECE {met['ece']:.3f})")
    ax.set(xlabel="predicted probability", ylabel="observed frequency", title="Reliability diagram (test, all labels)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)


def main():
    a = base_parser("Make report figures").parse_args()
    cfg = load_config(a.config, a.set)
    out = ensure_dir(Path(cfg["output_dir"], "figures"))
    learning_curves(cfg, out)
    auroc_bars(cfg, out)
    roc_pr_curves(cfg, out)
    calibration(cfg, out)
    print(f"[plots] figures written to {out}")


if __name__ == "__main__":
    main()
