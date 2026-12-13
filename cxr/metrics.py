"""Metric helpers: AUROC, PR-AUC, thresholded F1/precision/recall, calibration (ECE)."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def per_label_ranking_metrics(y, p, labels):
    """AUROC and PR-AUC (average precision) per label. NaN if a label has no positives."""
    out = {}
    for k, lab in enumerate(labels):
        if y[:, k].min() == y[:, k].max():
            out[lab] = {"auroc": float("nan"), "pr_auc": float("nan"), "prevalence": float(y[:, k].mean())}
            continue
        out[lab] = {
            "auroc": float(roc_auc_score(y[:, k], p[:, k])),
            "pr_auc": float(average_precision_score(y[:, k], p[:, k])),
            "prevalence": float(y[:, k].mean()),  # PR-AUC of a random model = prevalence
        }
    return out


def mean_auroc(y, p):
    vals = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if y[:, k].min() != y[:, k].max()]
    return float(np.mean(vals)) if vals else float("nan")


def choose_thresholds(y_val, p_val, labels, rule="max_f1"):
    """Pick one threshold per label on the VALIDATION set (never on test)."""
    th = {}
    for k, lab in enumerate(labels):
        if y_val[:, k].sum() == 0:
            th[lab] = 0.5
            continue
        if rule == "max_f1":
            prec, rec, thr = precision_recall_curve(y_val[:, k], p_val[:, k])
            f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
            best = int(np.nanargmax(f1[:-1])) if len(thr) else 0
            th[lab] = float(thr[best]) if len(thr) else 0.5
        elif rule == "fixed_0.5":
            th[lab] = 0.5
        else:
            raise ValueError(rule)
    return th


def thresholded_metrics(y, p, labels, thresholds):
    t = np.array([thresholds[lab] for lab in labels])
    yhat = (p >= t).astype(int)
    per = {}
    for k, lab in enumerate(labels):
        per[lab] = {
            "threshold": float(t[k]),
            "f1": float(f1_score(y[:, k], yhat[:, k], zero_division=0)),
            "precision": float(precision_score(y[:, k], yhat[:, k], zero_division=0)),
            "recall": float(recall_score(y[:, k], yhat[:, k], zero_division=0)),
        }
    agg = {}
    for avg in ("micro", "macro"):
        agg[f"{avg}_f1"] = float(f1_score(y, yhat, average=avg, zero_division=0))
        agg[f"{avg}_precision"] = float(precision_score(y, yhat, average=avg, zero_division=0))
        agg[f"{avg}_recall"] = float(recall_score(y, yhat, average=avg, zero_division=0))
    return per, agg, yhat


def expected_calibration_error(y, p, n_bins=15):
    """ECE over all (image, label) pairs: |accuracy - confidence| averaged over probability bins."""
    y, p = y.ravel(), p.ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        conf, freq = p[m].mean(), y[m].mean()
        ece += m.mean() * abs(conf - freq)
        rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "mean_pred": float(conf),
                     "frac_pos": float(freq), "count": int(m.sum())})
    return float(ece), rows
