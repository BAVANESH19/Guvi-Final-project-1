"""Evaluate the RAG/LLM layer.

    python -m rag.eval_rag

1. Retrieval relevance (automatic proxy): for each of the 14 labels, query
   "<label> radiographic appearance" with NO label boost and check whether a chunk from
   that label's note is in the top-k (hit@k) and at which rank (MRR).
2. Citation correctness + safety: aggregated from outputs/rag/summaries/*.json
   (valid citation ids, every statement cited, lexical support, banned phrases, disclaimer).
3. Spot-check sheet: spot_check.csv lists every statement next to the text it cites, with an
   empty 'supported (y/n)' column. Fill it in by hand for ~20 rows and report the rate:
   this is the human citation-correctness check the project brief asks for.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.utils import base_parser, ensure_dir, load_config, save_json

from .index import Retriever
from .interpret import _statements


def retrieval_eval(cfg, retriever, k):
    rows = []
    for lab in cfg["labels"]:
        res = retriever.search(f"{lab.replace('_', ' ')} radiographic appearance", k=10)
        ranks = [i for i, h in enumerate(res, 1) if h["label"] == lab]
        r = ranks[0] if ranks else None
        rows.append({"label": lab, "first_relevant_rank": r, f"hit@{k}": int(r is not None and r <= k),
                     "reciprocal_rank": 1.0 / r if r else 0.0, "top1_chunk": res[0]["chunk_id"]})
    return pd.DataFrame(rows)


def summary_eval(cfg):
    files = sorted(glob.glob(str(Path(cfg["output_dir"], "rag", "summaries", "*.json"))))
    agg, spot = [], []
    for f in files:
        o = json.load(open(f))
        v = o["validation"]
        src = {s["id"]: s for s in o["sources"]}
        n_st = len(_statements(o["interpretation"]))
        agg.append({"image": o["image"], "statements": n_st, "uncited": len(v["uncited"]),
                    "unknown_citations": len(v["unknown_citations"]), "banned": len(v["banned_phrases"]),
                    "mean_support": v["mean_support"], "disclaimer": v["disclaimer_present"], "passed": v["passed"]})
        for kind, s in _statements(o["interpretation"]):
            spot.append({"image": o["image"], "part": kind, "statement": s.get("statement", ""),
                         "citations": ",".join(s.get("citations", [])),
                         "cited_text": " || ".join(src[c]["text"] for c in s.get("citations", []) if c in src),
                         "supported (y/n)": ""})
    return pd.DataFrame(agg), pd.DataFrame(spot)


def main():
    a = base_parser("Evaluate the RAG layer").parse_args()
    cfg = load_config(a.config, a.set)
    k = cfg["rag"]["top_k"]
    out = ensure_dir(Path(cfg["output_dir"], "rag"))
    ret = retrieval_eval(cfg, Retriever(cfg), k)
    ret.to_csv(out / "retrieval_eval.csv", index=False)
    agg, spot = summary_eval(cfg)
    spot.to_csv(out / "spot_check.csv", index=False)
    res = {"retrieval_hit_at_k": float(ret[f"hit@{k}"].mean()), "k": k,
           "retrieval_mrr": float(ret["reciprocal_rank"].mean())}
    if len(agg):
        tot = agg["statements"].sum()
        res.update({
            "n_summaries": int(len(agg)),
            "statements": int(tot),
            "statements_with_citation_pct": float(100 * (1 - agg["uncited"].sum() / max(1, tot))),
            "invalid_citation_ids": int(agg["unknown_citations"].sum()),
            "mean_lexical_support": float(np.mean(agg["mean_support"])),
            "safety_compliance_pct": float(100 * (agg["banned"] == 0).mean()),
            "disclaimer_present_pct": float(100 * agg["disclaimer"].mean()),
            "validation_pass_pct": float(100 * agg["passed"].mean()),
        })
    save_json(res, out / "rag_eval.json")
    print(json.dumps(res, indent=2))
    print(f"[rag] fill in the 'supported (y/n)' column of {out / 'spot_check.csv'} for the human spot-check")


if __name__ == "__main__":
    main()
