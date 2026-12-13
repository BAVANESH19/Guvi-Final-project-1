"""Evaluate trained models on the held-out TEST patients.

    python -m cxr.evaluate --model resnet18
    python -m cxr.evaluate --model all          # every model that has outputs/<model>/best.pt

Per model (outputs/<model>/):
    preds_val.npz, preds_test.npz   targets + probabilities (reused by plots, Grad-CAM, RAG)
    thresholds.json                 per-label thresholds chosen on VAL (max F1)
    per_label_metrics.csv           AUROC, PR-AUC, prevalence, threshold, F1, precision, recall
    metrics.json                    mean AUROC/PR-AUC, micro/macro F1/P/R, ECE, latency
    failure_cases.csv               most confident false positives / false negatives
Across models: outputs/comparison/model_comparison.csv and per_label_auroc.csv
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import get_splits, make_loader
from .metrics import (choose_thresholds, expected_calibration_error, per_label_ranking_metrics,
                      thresholded_metrics)
from .models import count_params, load_checkpoint
from .train import predict
from .utils import base_parser, ensure_dir, get_device, load_config, save_json, seed_everything

MODELS = ["resnet18", "vgg19", "custom_cnn"]


@torch.no_grad()
def measure_latency(model, device, size, runs=50):
    """Mean ms per single image (batch=1), after warm-up."""
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / runs


def failure_cases(df, y, p, yhat, labels, n):
    rows = []
    for k, lab in enumerate(labels):
        fp = np.where((yhat[:, k] == 1) & (y[:, k] == 0))[0]
        fn = np.where((yhat[:, k] == 0) & (y[:, k] == 1))[0]
        for kind, idx, order in (("false_positive", fp, -p[fp, k]), ("false_negative", fn, p[fn, k])):
            for i in idx[np.argsort(order)][:n]:
                rows.append({"label": lab, "type": kind, "image": df.at[i, "image"],
                             "prob": float(p[i, k]), "true_findings": df.at[i, "findings"],
                             "view": df.at[i, "view"], "age": df.at[i, "age"], "sex": df.at[i, "sex"]})
    return pd.DataFrame(rows)


def evaluate_model(cfg, name, split, device):
    out = Path(cfg["output_dir"], name)
    model, ck = load_checkpoint(out / "best.pt", cfg, device)
    labels = cfg["labels"]
    bs = cfg["models"][name]["batch_size"] * 2
    amp = cfg["train"]["amp"]

    yv, pv = predict(model, make_loader(cfg, split["val"], False, bs), device, amp)
    yt, pt = predict(model, make_loader(cfg, split["test"], False, bs), device, amp)
    np.savez_compressed(out / "preds_val.npz", y=yv, p=pv, images=split["val"]["image"].values)
    np.savez_compressed(out / "preds_test.npz", y=yt, p=pt, images=split["test"]["image"].values)

    th = choose_thresholds(yv, pv, labels, cfg["eval"]["threshold_rule"])
    save_json(th, out / "thresholds.json")

    rank = per_label_ranking_metrics(yt, pt, labels)
    per_thr, agg, yhat = thresholded_metrics(yt, pt, labels, th)
    ece, rel = expected_calibration_error(yt, pt, cfg["eval"]["ece_bins"])
    lat = measure_latency(model, device, cfg["data"]["image_size"], cfg["eval"]["latency_runs"])

    table = pd.DataFrame([{"label": lab, **rank[lab], **per_thr[lab]} for lab in labels])
    table.to_csv(out / "per_label_metrics.csv", index=False)
    metrics = {
        "model": name, "params_M": count_params(model) / 1e6, "best_epoch": ck["epoch"],
        "test_images": len(yt), "test_patients": int(split["test"]["patient_id"].nunique()),
        "mean_auroc": float(np.nanmean(table["auroc"])), "mean_pr_auc": float(np.nanmean(table["pr_auc"])),
        **agg, "ece": ece, "latency_ms_per_image": lat, "device": str(device),
    }
    save_json({**metrics, "reliability": rel}, out / "metrics.json")
    failure_cases(split["test"], yt, pt, yhat, labels, cfg["eval"]["n_failure_cases"]).to_csv(
        out / "failure_cases.csv", index=False)
    print(f"[eval] {name}: mean AUROC {metrics['mean_auroc']:.4f} | mean PR-AUC {metrics['mean_pr_auc']:.4f} | "
          f"micro-F1 {agg['micro_f1']:.3f} | macro-F1 {agg['macro_f1']:.3f} | ECE {ece:.3f} | {lat:.1f} ms/img")
    return metrics, table


def compare(cfg, results):
    out = ensure_dir(Path(cfg["output_dir"], "comparison"))
    pd.DataFrame([m for m, _ in results.values()]).to_csv(out / "model_comparison.csv", index=False)
    au = pd.DataFrame({n: t.set_index("label")["auroc"] for n, (_, t) in results.items()})
    pr = pd.DataFrame({n: t.set_index("label")["pr_auc"] for n, (_, t) in results.items()})
    au.loc["MEAN"] = au.mean()
    pr.loc["MEAN"] = pr.mean()
    au.to_csv(out / "per_label_auroc.csv")
    pr.to_csv(out / "per_label_pr_auc.csv")
    print("\nPer-label test AUROC\n", au.round(3).to_string())


def main():
    p = base_parser("Evaluate models on the test split")
    p.add_argument("--model", default="all", choices=MODELS + ["all"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    device = get_device()
    split = get_splits(cfg)
    names = MODELS if a.model == "all" else [a.model]
    names = [n for n in names if Path(cfg["output_dir"], n, "best.pt").exists()]
    if not names:
        raise SystemExit("No checkpoints found. Train first.")
    results = {n: evaluate_model(cfg, n, split, device) for n in names}
    # comparison over everything evaluated so far (also models evaluated in earlier runs)
    allres = {}
    for n in MODELS:
        f = Path(cfg["output_dir"], n, "per_label_metrics.csv")
        if f.exists():
            import json
            allres[n] = (json.load(open(Path(cfg["output_dir"], n, "metrics.json"))), pd.read_csv(f))
            allres[n][0].pop("reliability", None)
    compare(cfg, allres)


if __name__ == "__main__":
    main()
