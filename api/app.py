"""FastAPI demo: upload a chest X-ray -> 14 scores, Grad-CAM, cited non-diagnostic summary.

    uvicorn api.app:app --port 8000
    # optional:  CXR_CONFIG=configs/default.yaml  CXR_MODEL=resnet18
    # browser:   http://localhost:8000          (simple upload page)
    # API docs:  http://localhost:8000/docs
    # curl:      curl -F "file=@xray.png" http://localhost:8000/predict
"""
import base64
import io
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from cxr.data import build_transforms  # noqa: E402
from cxr.gradcam import GradCAM, overlay  # noqa: E402
from cxr.models import load_checkpoint  # noqa: E402
from cxr.utils import get_device, load_config, load_json  # noqa: E402
from rag.index import Retriever  # noqa: E402
from rag.interpret import DISCLAIMER, interpret, select_findings, to_markdown  # noqa: E402

CFG = load_config(os.environ.get("CXR_CONFIG", "configs/default.yaml"))
MODEL_NAME = os.environ.get("CXR_MODEL", "resnet18")
MDIR = Path(CFG["output_dir"], MODEL_NAME)
DEVICE = get_device()
LABELS = CFG["labels"]

app = FastAPI(title="ChestX-ray14 assistive classifier (research demo)",
              description="Not a medical device. " + DISCLAIMER)
STATE = {}


@app.on_event("startup")
def load():
    model, ck = load_checkpoint(MDIR / "best.pt", CFG, DEVICE)
    STATE.update(model=model, cam=GradCAM(model), thresholds=load_json(MDIR / "thresholds.json"),
                 tf=build_transforms(CFG, train=False), epoch=ck["epoch"])
    try:
        STATE["retriever"] = Retriever(CFG)
    except FileNotFoundError:
        STATE["retriever"] = None
        print("[api] RAG index not found: run `python -m rag.index --build`; summaries disabled")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": str(DEVICE),
            "rag": STATE.get("retriever") is not None, "llm_provider": CFG["rag"]["llm"]["provider"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...), summary: bool = True, gradcam_label: str | None = None):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("L")
    except Exception:
        raise HTTPException(400, "Could not read the image. Upload a PNG or JPEG chest X-ray.")
    t0 = time.perf_counter()
    x = STATE["tf"](img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.sigmoid(STATE["model"](x))[0].cpu().numpy()
    latency = 1000 * (time.perf_counter() - t0)
    scores = dict(zip(LABELS, probs.tolist()))
    th = STATE["thresholds"]
    findings = select_findings(scores, th, LABELS, CFG["rag"]["borderline_margin"])

    # Grad-CAM for the requested label, else the label furthest above its threshold
    lab = gradcam_label or max(LABELS, key=lambda k: scores[k] / th[k])
    if lab not in LABELS:
        raise HTTPException(400, f"gradcam_label must be one of {LABELS}")
    cam, _ = STATE["cam"](x, LABELS.index(lab))
    d = CFG["data"]
    gray = np.asarray(T.CenterCrop(d["image_size"])(T.Resize(d["resize_to"])(img)))
    buf = io.BytesIO()
    plt.imsave(buf, overlay(gray, cam), format="png")

    out = {"model": MODEL_NAME, "latency_ms": round(latency, 1),
           "scores": {k: round(v, 4) for k, v in scores.items()}, "thresholds": th, "findings": findings,
           "gradcam_label": lab, "gradcam_png_base64": base64.b64encode(buf.getvalue()).decode(),
           "disclaimer": DISCLAIMER}
    if summary and STATE.get("retriever"):
        res = interpret(CFG, scores, th, STATE["retriever"], file.filename or "upload")
        out.update(interpretation=res["interpretation"], sources=res["sources"],
                   validation=res["validation"], markdown=to_markdown(res), llm_provider=res["provider"])
    return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>CXR14 research demo</title>
<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222}
.warn{background:#fff4e5;border:1px solid #f0b46c;padding:10px 14px;border-radius:6px}
.row{display:flex;gap:24px;flex-wrap:wrap}img{max-width:360px;border-radius:6px}
table{border-collapse:collapse;font-size:14px}td,th{padding:3px 10px;border-bottom:1px solid #eee;text-align:left}
.hit{font-weight:600;color:#b3261e}pre{white-space:pre-wrap;background:#f7f7f9;padding:12px;border-radius:6px}</style>
</head><body><h2>NIH ChestX-ray14 classifier + RAG explanation</h2>
<p class="warn"><b>Research prototype, not for clinical use.</b> Outputs are model scores, not diagnoses.</p>
<input type="file" id="f" accept="image/*"> <button onclick="go()">Analyse</button> <span id="st"></span>
<div class="row"><div id="cam"></div><div id="tab"></div></div><pre id="md"></pre>
<script>
async function go(){const f=document.getElementById('f').files[0];if(!f)return;
document.getElementById('st').textContent='running...';const fd=new FormData();fd.append('file',f);
const r=await fetch('/predict',{method:'POST',body:fd});const j=await r.json();
if(!r.ok){document.getElementById('st').textContent=j.detail;return}
document.getElementById('st').textContent=j.latency_ms+' ms';
document.getElementById('cam').innerHTML='<p>Grad-CAM: '+j.gradcam_label+'</p><img src="data:image/png;base64,'+j.gradcam_png_base64+'">';
let t='<table><tr><th>label</th><th>score</th><th>threshold</th></tr>';
for(const k in j.scores){const h=j.scores[k]>=j.thresholds[k];t+='<tr class="'+(h?'hit':'')+'"><td>'+k+'</td><td>'+j.scores[k].toFixed(3)+'</td><td>'+j.thresholds[k].toFixed(3)+'</td></tr>'}
document.getElementById('tab').innerHTML=t+'</table>';document.getElementById('md').textContent=j.markdown||j.disclaimer}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
