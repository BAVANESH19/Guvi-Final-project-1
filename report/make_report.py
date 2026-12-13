"""Build the final PDF report from everything in outputs/.

    python report/make_report.py --author "Your Name"            # -> outputs/final_report.pdf

Run after: training (3 models) -> cxr.evaluate -> cxr.plots -> cxr.gradcam -> rag.index --build
-> rag.interpret -> rag.eval_rag. Sections with missing inputs are skipped with a note.
"""
import argparse
import datetime as dt
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.utils import load_config  # noqa: E402

NICE = {"resnet18": "ResNet-18", "vgg19": "VGG-19 (BN)", "custom_cnn": "Custom CNN"}
SS = getSampleStyleSheet()
H1, H2, BODY = SS["Heading1"], SS["Heading2"], ParagraphStyle("b", parent=SS["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10)
CAP = ParagraphStyle("c", parent=SMALL, textColor=colors.grey, alignment=1)


def P(t, st=BODY):
    return Paragraph(t, st)


def md_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)


def table(df, col_w=None, fs=8):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, colWidths=col_w, repeatRows=1)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", fs), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", fs),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef8")),
          ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
          ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    t.setStyle(TableStyle(st))
    return t


def fig(path, width=17 * cm, caption=None):
    if not Path(path).exists():
        return [P(f"<i>(figure missing: {path})</i>", SMALL)]
    from PIL import Image as PI
    w, h = PI.open(path).size
    out = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        out.append(P(caption, CAP))
    return [KeepTogether(out), Spacer(1, 6)]


def f3(x):
    return f"{x:.3f}" if pd.notna(x) else "n/a"


def build(cfg, author, out_pdf):
    o = Path(cfg["output_dir"])
    story = []
    # ------------------------------------------------------------------ title
    story += [Spacer(1, 3 * cm), P("NIH ChestX-ray14: Multi-label Thoracic Disease Classification with CNNs "
                                   "and a RAG-grounded LLM Interpretation Layer", SS["Title"]),
              P(f"{author} &nbsp;|&nbsp; {dt.date.today():%d %B %Y}", ParagraphStyle("a", parent=BODY, alignment=1)),
              Spacer(1, 1 * cm),
              P("<b>Disclaimer.</b> This is an academic research prototype. It is not a medical device, has not "
                "been clinically validated, and its outputs are not diagnoses.", BODY), PageBreak()]

    # ------------------------------------------------------------------ 1 data
    story.append(P("1. Data and leakage-safe splits", H1))
    stats_f = o / "splits" / "split_stats.json"
    if stats_f.exists():
        st = json.load(open(stats_f))
        story.append(P(
            "Frontal radiographs (PA and AP) from NIH ChestX-ray14 with 14 report-mined labels, treated as a "
            "multi-label problem (14-dim multi-hot target, one sigmoid per label). Splits are made by "
            f"<b>patient</b> ({cfg['data']['split_mode']} mode: NIH's official test list, then a patient-wise "
            "train/validation split), and the code asserts that no patient occurs in two splits. Seed "
            f"{cfg['seed']}; split files are saved and reused by all models."))
        story.append(table(pd.DataFrame([{"split": k, "images": v["images"], "patients": v["patients"],
                                          "No Finding %": f"{v['no_finding_pct']:.1f}"} for k, v in st.items()])))
        story.append(Spacer(1, 6))
        prev = pd.DataFrame({k: {lab: f"{v['prevalence_pct'][lab]:.2f}" for lab in cfg["labels"]} for k, v in st.items()})
        prev.index.name = "label (prevalence %)"
        story.append(table(prev.reset_index()))
    story.append(P(
        f"<b>Preprocessing</b> (identical for all models): grayscale to 3 channels, resize to "
        f"{cfg['data']['resize_to']}, centre crop {cfg['data']['image_size']} (random-resized crop in training), "
        "ImageNet normalisation. Training augmentation: rotation up to 7 degrees, small shifts and zoom, mild "
        "brightness/contrast jitter; no vertical flips and no horizontal flips (cardiac anatomy is not "
        "left-right symmetric)."))

    # ------------------------------------------------------------------ 2 models
    story.append(P("2. Models and training", H1))
    t = cfg["train"]
    rows = []
    for m in ("resnet18", "vgg19", "custom_cnn"):
        mc = cfg["models"][m]
        rows.append({"model": NICE[m], "init": "ImageNet" if mc["pretrained"] else "random",
                     "lr": mc["lr"], "batch": mc["batch_size"], "dropout": mc["dropout"]})
    story.append(table(pd.DataFrame(rows)))
    story.append(P(
        f"Loss: {t['loss']} (positive weight per label = (neg/pos)^{t['pos_weight_power']}) to counter "
        f"imbalance. AdamW (weight decay {t['weight_decay']}), {t['scheduler']} schedule with "
        f"{t['warmup_epochs']} warm-up epoch, up to {t['epochs']} epochs, early stopping on validation mean "
        f"AUROC (patience {t['early_stop_patience']}), mixed precision, gradient clipping {t['grad_clip']}. "
        "VGG-19 uses its convolutional features with global average pooling and a single linear layer instead "
        "of the original 120M-parameter head. The custom CNN has five (conv-BN-ReLU)x2 stages with "
        "squeeze-and-excitation and is trained from scratch."
        + (" Runs were tracked with MLflow." if t.get("tracker") == "mlflow" else "")))
    story += fig(o / "figures" / "learning_curves.png", 16 * cm, "Figure 1. Training/validation loss and validation mean AUROC.")

    # ------------------------------------------------------------------ 3 results
    story.append(P("3. Results on held-out test patients", H1))
    comp_f = o / "comparison" / "model_comparison.csv"
    best = None
    if comp_f.exists():
        mc = pd.read_csv(comp_f)
        best = mc.sort_values("mean_auroc", ascending=False).iloc[0]["model"]
        show = pd.DataFrame({
            "model": mc["model"].map(NICE), "params (M)": mc["params_M"].map(lambda x: f"{x:.1f}"),
            "mean AUROC": mc["mean_auroc"].map(f3), "mean PR-AUC": mc["mean_pr_auc"].map(f3),
            "micro F1": mc["micro_f1"].map(f3), "macro F1": mc["macro_f1"].map(f3),
            "micro P": mc["micro_precision"].map(f3), "micro R": mc["micro_recall"].map(f3),
            "ECE": mc["ece"].map(f3), "ms/img": mc["latency_ms_per_image"].map(lambda x: f"{x:.1f}")})
        story.append(P("<b>Table 1.</b> Summary metrics. Primary metric: mean AUROC over 14 labels. Thresholded "
                       "metrics use one threshold per label chosen on the validation set (max F1). Latency: "
                       f"batch size 1 on {mc['device'].iloc[0]}."))
        story.append(table(show))
        story.append(Spacer(1, 8))
        au = pd.read_csv(o / "comparison" / "per_label_auroc.csv", index_col=0)
        pr = pd.read_csv(o / "comparison" / "per_label_pr_auc.csv", index_col=0)
        both = pd.DataFrame(index=au.index)
        for m in au.columns:
            both[f"{NICE[m]} AUROC"] = au[m].map(f3)
        for m in pr.columns:
            both[f"{NICE[m]} PR-AUC"] = pr[m].map(f3)
        story.append(P("<b>Table 2.</b> Per-label test AUROC and PR-AUC (PR-AUC of a random classifier equals "
                       "the label prevalence)."))
        story.append(table(both.reset_index().rename(columns={"index": "label", "label": "label"}), fs=7))
        story += fig(o / "figures" / "auroc_per_label.png", 17 * cm, "Figure 2. Per-label test AUROC by model.")
        per = pd.read_csv(o / best / "per_label_metrics.csv")
        story.append(P(f"<b>Table 3.</b> Thresholded per-label metrics for the best model ({NICE[best]})."))
        story.append(table(pd.DataFrame({
            "label": per["label"], "prevalence %": (100 * per["prevalence"]).map(lambda x: f"{x:.2f}"),
            "threshold": per["threshold"].map(lambda x: f"{x:.3f}"), "precision": per["precision"].map(f3),
            "recall": per["recall"].map(f3), "F1": per["f1"].map(f3)})))
        story += fig(o / "figures" / f"roc_curves_{best}.png", 17 * cm, f"Figure 3. ROC curves, {NICE[best]}.")
        story += fig(o / "figures" / "calibration.png", 9 * cm,
                     "Figure 4. Reliability diagram. Class-weighted loss inflates scores of rare labels, so "
                     "scores should not be read as calibrated probabilities.")

        # ------------------------------------------------------------------ 4 failure analysis
        story.append(P("4. Failure analysis", H1))
        weakest = per.sort_values("auroc").head(3)
        fc = pd.read_csv(o / best / "failure_cases.csv")
        obs = [f"The weakest labels for {NICE[best]} were " + ", ".join(
            f"{r.label} (AUROC {r.auroc:.3f})" for r in weakest.itertuples()) + "."]
        if len(fc):
            fp = fc[fc["type"] == "false_positive"]
            if len(fp) and "view" in fp:
                obs.append(f"Among the most confident false positives listed below, {100 * (fp['view'] == 'AP').mean():.0f}% "
                           "were AP (often portable) images.")
            fn = fc[fc["type"] == "false_negative"]
            if len(fn):
                obs.append("Confident false negatives often carry several co-occurring labels, where the "
                           "missed label is a secondary finding: " + "; ".join(
                               f"{r.label} missed in [{r.true_findings}]" for r in fn.head(3).itertuples()) + ".")
        obs.append("Known dataset effects that explain part of the errors: report-mined label noise, overlap of "
                   "Infiltration/Consolidation/Pneumonia, very few Hernia positives, and treatment devices "
                   "(e.g. chest drains) acting as shortcuts. <i>Add your own observations after looking at the "
                   "images listed in failure_cases.csv.</i>")
        story += [P(" ".join(obs))]
        if len(fc):
            sh = fc.groupby("type").head(5)[["label", "type", "image", "prob", "true_findings", "view"]]
            sh["prob"] = sh["prob"].map(lambda x: f"{x:.2f}")
            sh["true_findings"] = sh["true_findings"].str.slice(0, 40)
            story.append(table(sh, fs=7))

    # ------------------------------------------------------------------ 5 grad-cam
    story.append(PageBreak())
    story.append(P("5. Explainability: Grad-CAM", H1))
    story.append(P("Grad-CAM on the last convolutional block shows which regions raised a label's logit. For each "
                   "selected label we show the most confident true positive and false positive in the test set. "
                   "Green boxes are NIH radiologist bounding boxes where available. Grad-CAM is coarse (7x7 or "
                   "14x14 maps upsampled) and is a qualitative sanity check, not localisation."))
    for m in ([best] if best else []) + [x for x in ("resnet18", "vgg19", "custom_cnn") if x != best]:
        g = o / "gradcam" / m / "gradcam_grid.png"
        if g.exists():
            story += fig(g, 17 * cm, f"Grad-CAM key cases, {NICE[m]}.")
            break

    # ------------------------------------------------------------------ 6 RAG
    story.append(PageBreak())
    story.append(P("6. RAG-grounded LLM interpretation layer", H1))
    story.append(P(
        "A curated knowledge base (14 label notes, dataset caveats, threshold/uncertainty rules, a safety "
        "policy, and an automatically generated model card holding this project's measured per-label metrics) "
        f"is split by section into ~{cfg['rag']['chunk_words']}-word chunks and embedded "
        "(sentence-transformers MiniLM, TF-IDF fallback) into a cosine-similarity vector index. For each image, "
        "code assigns every label a confidence band from its score and validation threshold; retrieval then "
        "collects label-specific and general snippets, numbered S1..Sn. The LLM must return JSON in which every "
        "statement cites snippet ids and uses a fixed, band-specific phrase. A validator checks citation ids, "
        "lexical support, banned diagnostic wording and coverage of all findings, and asks the LLM to repair "
        "failures once. The disclaimer is inserted by code, not by the LLM."))
    rf = o / "rag" / "rag_eval.json"
    if rf.exists():
        r = json.load(open(rf))
        story.append(table(pd.DataFrame([{"metric": k, "value": f"{v:.3f}" if isinstance(v, float) else v}
                                         for k, v in r.items()])))
        story.append(P("Retrieval relevance is an automatic proxy (does a query for a label retrieve that label's "
                       "note); citation correctness was additionally spot-checked by hand using "
                       "outputs/rag/spot_check.csv.", SMALL))
    sums = sorted(glob.glob(str(o / "rag" / "summaries" / "*.md")))
    for i, s in enumerate(sums[:3], 1):
        story.append(P(f"Example {i}", H2))
        for line in Path(s).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("###"):
                continue
            story.append(P(md_inline(line.lstrip("- ")), SMALL if line.startswith("- [S") else BODY))

    # ------------------------------------------------------------------ 7 limitations
    story.append(P("7. Limitations", H1))
    story.append(P(
        "Labels are mined from reports and are noisy; test labels share this noise, so metrics measure agreement "
        "with report wording rather than with verified disease. All data come from one institution, so external "
        "performance is unknown. Inputs are downsampled to 224 px, which limits small-nodule detection. Scores "
        "are not calibrated probabilities. Grad-CAM is coarse. The knowledge base is small and hand-curated and "
        "its notes should be verified against primary references. The system is assistive and non-diagnostic."))
    SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="NIH ChestX-ray14 CNN + RAG report").build(story)
    print(f"[report] written -> {out_pdf}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--author", default="Student Name")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    build(cfg, a.author, a.out or Path(cfg["output_dir"], "final_report.pdf"))
