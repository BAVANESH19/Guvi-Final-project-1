# NIH ChestX-ray14: Multi-label CNNs + RAG-grounded LLM interpretation

Complete code for the final project: patient-wise data splits, three CNNs (ResNet-18, VGG-19, custom CNN),
imbalance-aware training with experiment tracking, AUROC/PR-AUC/F1/ECE evaluation, Grad-CAM, a RAG
knowledge base with vector search, an LLM layer that writes cited, non-diagnostic summaries (with automatic
citation and safety checks), a FastAPI demo and an automatic PDF report.

> Research prototype for coursework. Not a medical device; outputs are not diagnoses.

---

## 1. How the pieces fit

```
Data_Entry_2017.csv + 112k PNGs
        │  cxr/data.py        multi-hot labels, PATIENT-wise split (+ leakage assert), transforms
        ▼
  cxr/train.py  ──►  ResNet-18 / VGG-19 / Custom CNN   (weighted BCE or focal, AdamW, cosine LR, AMP, MLflow)
        │                       best.pt per model
        ▼
  cxr/evaluate.py     per-label AUROC, PR-AUC, thresholds chosen on VAL → micro/macro F1, P/R on TEST, ECE, latency
  cxr/plots.py        learning curves, per-label bars, ROC/PR curves, calibration
  cxr/gradcam.py      Grad-CAM for true and false positives (+ NIH bounding boxes)
        │
        ▼  14 scores + thresholds
  rag/index.py        KB notes (rag/kb) + auto model card → chunks → embeddings → vector index
  rag/interpret.py    bands (code) → retrieve S1..Sn → LLM JSON with citations → validator → repair → disclaimer
  rag/eval_rag.py     retrieval hit@k / MRR, citation + safety rates, human spot-check sheet
        │
        ├── api/app.py             FastAPI: upload X-ray → scores + Grad-CAM + cited summary
        └── report/make_report.py  final PDF report
```

| Folder | What is inside |
|---|---|
| `configs/` | `default.yaml` (real run), `smoke.yaml` (tiny CPU test). Every value can be overridden with `--set key=value` |
| `cxr/` | vision pipeline (data, models, losses, metrics, train, evaluate, plots, gradcam) |
| `rag/` | knowledge base (`kb/`), index, LLM clients, interpretation + validation, RAG evaluation |
| `api/` | FastAPI demo |
| `report/` | PDF report builder |
| `scripts/` | `preresize.py`, `make_synthetic_data.py`, `run_all.sh` |
| `notebooks/kaggle_pipeline.ipynb` | the whole run as Kaggle cells |
| `tests/` | unit tests incl. a mocked-LLM test of the repair loop |

---

## 2. Step 0 — smoke test on your laptop (no GPU, ~5 minutes)

This proves every stage works before you spend GPU hours. It uses a fake dataset with the exact NIH layout.

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/make_synthetic_data.py --out data/synthetic
bash scripts/run_all.sh configs/smoke.yaml
# open outputs_smoke/final_report.pdf
```
The numbers in that report are meaningless (fake images); only check that every section is filled.

---

## 3. Real run on Kaggle (recommended: free GPU, dataset already hosted)

The dataset is ~45 GB, so do not download it. Kaggle gives about 30 free GPU hours a week and has the
dataset as **"NIH Chest X-rays"** (`nih-chest-xrays/data`). Open `notebooks/kaggle_pipeline.ipynb` in a
Kaggle notebook and run the cells in order. In short:

1. **Setup.** New notebook → *Add Input* → "NIH Chest X-rays". Settings → GPU, Internet on. Upload this
   folder as a Kaggle Dataset (`cxr14-rag-code`) or push it to GitHub and clone it.
2. **Pre-resize once** (`scripts/preresize.py`, 30–60 min). Decoding 1024 px PNGs is the main slowdown;
   256 px copies make training several times faster. Save the notebook version so the folder is reusable.
3. **Splits.** `python -m cxr.data` prints images/patients per split and must print
   `leakage check passed`. Write these numbers in your report.
4. **Sanity run.** 1 epoch on 5% of patients. If validation mean AUROC is above ~0.6, the pipeline works.
5. **Train the three models** (`python -m cxr.train --model ...`). If Kaggle stops at 12 h, run the same
   command with `--resume`. Rough guide on a T4: a few minutes per epoch for ResNet-18 and the custom CNN,
   longer for VGG-19; the full project fits within one week's quota. Use `--set train.epochs=6` if short on time.
6. **Evaluate + figures + Grad-CAM** (`cxr.evaluate`, `cxr.plots`, `cxr.gradcam`).
7. **RAG layer** (`rag.index --build`, `rag.interpret`, `rag.eval_rag`).
8. **Report** (`report/make_report.py --author "Your Name"`) and download `results.zip`.

What to expect: published ImageNet-pretrained CNNs on this dataset typically land around 0.80–0.85 mean
AUROC with patient-wise splits. Expect the custom CNN to be lowest, and Infiltration, Pneumonia and Nodule to
be among the weakest labels. Lower numbers are fine if your splits are honest; explain them.

---

## 4. The LLM: pick one (all optional)

Set `rag.llm.provider` in the config, or pass `--set rag.llm.provider=gemini`.

| provider | cost | setup |
|---|---|---|
| `offline` | free | nothing. Deterministic writer that only stitches retrieved sentences; always grounded. Good fallback and baseline |
| `gemini` | free tier | key from Google AI Studio → env `GEMINI_API_KEY` (on Kaggle: Add-ons → Secrets) |
| `ollama` | free, local | install Ollama, `ollama pull llama3.1:8b`, run on your own machine |
| `openai` / `anthropic` | paid | `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` |

Model names change often, so check the provider's current model list and update `rag.llm.model` in the
config. If an API call fails, the code falls back to the offline writer and marks it in the output.

**How grounding is enforced** (say this in your viva):
1. Confidence bands are computed in code from score vs. threshold; the LLM must use a fixed phrase per band.
2. The LLM sees only numbered snippets and must return JSON where every statement cites `S#` ids.
3. A validator rejects unknown ids, uncited statements, missed findings and diagnostic wording
   ("patient has", "confirms", "rules out"...), measures word overlap with the cited text, and asks for one repair.
4. The disclaimer is inserted by code, so it can never be missing.
5. The model card snippet is generated from your real test metrics, so summaries cite actual numbers.

---

## 5. Run the demo API

```bash
CXR_CONFIG=configs/default.yaml CXR_MODEL=resnet18 uvicorn api.app:app --port 8000
# http://localhost:8000  (upload page)    http://localhost:8000/docs  (Swagger)
curl -F "file=@some_xray.png" http://localhost:8000/predict
```
Copy `outputs/<model>/best.pt`, `thresholds.json` and `outputs/rag_index/` from Kaggle to run it on a laptop (CPU is fine).

Experiment tracking: `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` shows all runs.

---

## 6. Two-week plan (matches the brief)

| Day | Work | Check |
|---|---|---|
| 1 | Smoke test locally; read the code top to bottom | `run_all.sh configs/smoke.yaml` finishes |
| 2 | Kaggle setup, pre-resize, splits | leakage check passes; split table saved |
| 3–4 | Custom CNN baseline; first evaluation | AUROC/PR-AUC table for the baseline |
| 5–7 | ResNet-18 and VGG-19 training | `best.pt` for all three |
| 8 | `evaluate --model all`, plots, failure cases | comparison tables + figures |
| 9 | Grad-CAM; look at failure cases yourself | notes on 5–10 errors |
| 10 | Review/extend the KB notes; build index; get LLM key | `rag_eval.json` |
| 11 | Generate summaries; fill 20 rows of `spot_check.csv` by hand | citation correctness % |
| 12 | Optional: focal loss or more epochs ablation; API demo | |
| 13–14 | Report: add your own observations; rehearse the demo | final PDF |

---

## 7. Deliverables checklist

- [ ] Source code: training, evaluation, inference + Grad-CAM, RAG index build/query (this repo)
- [ ] Checkpoints: `outputs/{resnet18,vgg19,custom_cnn}/best.pt`
- [ ] Report PDF: per-label AUROC/PR-AUC, micro/macro F1, learning curves, Grad-CAM, cited summaries (`outputs/final_report.pdf`)
- [ ] Optional: FastAPI demo (`api/app.py`), MLflow logs (`outputs/mlflow.db`)

Before submitting: verify the KB notes in `rag/kb/` against the references named in each file's `source:`
line, add URLs, and replace the auto-written failure-analysis paragraph with what you actually saw.

---

## 8. Concepts you should be able to explain

- Why **patient-wise** splits (follow-up images of one patient would leak into test and inflate AUROC).
- Why **sigmoid + BCE**, not softmax (labels are not mutually exclusive).
- **pos_weight** = (neg/pos)^0.5: why the square root (full ratio for Hernia ≈ 500 makes training unstable).
- **AUROC vs PR-AUC**: AUROC ignores prevalence; PR-AUC exposes how hard rare labels are.
- **Thresholds chosen on validation, applied to test**: choosing them on test would be cheating.
- **Micro vs macro F1**: micro is dominated by frequent labels; macro treats every label equally.
- **ECE**: weighted loss makes scores uncalibrated, so the RAG layer never calls them probabilities of disease.
- **Grad-CAM**: gradient-weighted sum of the last conv feature maps; coarse, shows shortcuts (e.g. chest drains).
- **RAG**: retrieval gives the LLM verifiable facts; citations + validation make claims auditable.

## 9. Common problems

| Problem | Fix |
|---|---|
| `Data_Entry_2017.csv not found` | set `--set data.root=/kaggle/input/<folder>` (check with `ls /kaggle/input`) |
| CUDA out of memory | lower `models.<name>.batch_size` (e.g. VGG-19 to 16) |
| Training very slow | you are reading 1024 px PNGs: run `preresize.py` and set `data.cache_dir` |
| Kaggle session ended | rerun the same train command with `--resume` |
| `sentence-transformers` cannot download | it falls back to TF-IDF automatically (noted in `meta.json`) |
| LLM HTTP 404 / model not found | update the model name in `rag.llm.model` |
