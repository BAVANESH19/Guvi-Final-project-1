"""Build and query the knowledge-base vector index.

    python -m rag.index --build                 # (re)build after training + evaluation
    python -m rag.index --query "pneumothorax chest drain caveat"

Pipeline: markdown notes (rag/kb/**.md, each with id/title/source front matter)
  + an auto-generated model card with YOUR real metrics (outputs/...)
  -> split by section -> word windows (chunk_words, chunk_overlap)
  -> embeddings (sentence-transformers MiniLM; TF-IDF fallback when offline)
  -> L2-normalised matrix; cosine similarity search (FAISS if installed, else numpy)
"""
import glob
import json
import pickle
import re
from pathlib import Path

import numpy as np

from cxr.utils import base_parser, ensure_dir, load_config

# --------------------------------------------------------------------------- documents
FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


def parse_doc(text, fallback_id):
    meta, body = {}, text
    m = FRONT.match(text)
    if m:
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
        body = text[m.end():]
    meta.setdefault("id", fallback_id)
    meta.setdefault("title", meta["id"])
    meta.setdefault("source", "unspecified")
    return meta, body


def load_documents(cfg):
    files = sorted(glob.glob(str(Path(cfg["rag"]["kb_dir"], "**", "*.md")), recursive=True))
    files += sorted(glob.glob(str(Path(cfg["rag"]["index_dir"], "kb_generated", "*.md"))))
    docs = []
    for f in files:
        meta, body = parse_doc(Path(f).read_text(encoding="utf-8"), Path(f).stem)
        docs.append({**meta, "body": body, "file": f})
    return docs


def write_model_card(cfg):
    """Turn evaluation results into a KB note, so summaries can cite real numbers."""
    out = Path(cfg["output_dir"])
    comp = out / "comparison" / "model_comparison.csv"
    if not comp.exists():
        print("[rag] no evaluation results yet; model card skipped")
        return None
    import pandas as pd
    mc = pd.read_csv(comp)
    au = pd.read_csv(out / "comparison" / "per_label_auroc.csv", index_col=0).drop(index="MEAN", errors="ignore")
    best = mc.sort_values("mean_auroc", ascending=False).iloc[0]
    b = best["model"]
    per = pd.read_csv(out / b / "per_label_metrics.csv").set_index("label")
    srt = per["auroc"].sort_values()
    lines = [
        "---", "id: model_card", "title: Model card and measured performance (this project)",
        "source: Generated automatically from this project's test-set evaluation (outputs/comparison)", "---",
        "# Models compared",
        " ".join(f"{r.model} reached a mean test AUROC of {r.mean_auroc:.3f} and mean PR-AUC of {r.mean_pr_auc:.3f} "
                 f"(micro-F1 {r.micro_f1:.3f}, macro-F1 {r.macro_f1:.3f})." for r in mc.itertuples()),
        f"The model used for the interpretation layer is {b}.",
        "# Strongest and weakest labels",
        f"For {b}, the labels with the highest test AUROC were "
        + ", ".join(f"{lab} ({v:.3f})" for lab, v in srt[::-1][:3].items())
        + "; the lowest were " + ", ".join(f"{lab} ({v:.3f})" for lab, v in srt[:3].items())
        + ". Scores for the weakest labels deserve the most caution.",
        "# Per-label test performance",
        " ".join(f"{lab}: AUROC {r.auroc:.3f}, PR-AUC {r.pr_auc:.3f}, prevalence {100 * r.prevalence:.1f}%, "
                 f"threshold {r.threshold:.2f}, recall {r.recall:.2f}, precision {r.precision:.2f}."
                 for lab, r in per.iterrows()),
        "# Calibration and limits",
        f"The expected calibration error of {b} on the test set was {best['ece']:.3f}. "
        "Test metrics come from patients of the same hospital source as the training data, so they "
        "are likely optimistic for other hospitals. AUROC values across models: "
        + "; ".join(f"{lab} " + ", ".join(f"{m} {au.at[lab, m]:.3f}" for m in au.columns) for lab in au.index[:14]) + ".",
    ]
    path = Path(cfg["rag"]["index_dir"], "kb_generated", "model_card.md")
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[rag] model card written -> {path}")
    return path


# --------------------------------------------------------------------------- chunking
def chunk_documents(docs, chunk_words=120, overlap=30):
    chunks = []
    for d in docs:
        sections = re.split(r"\n(?=#+ )", "\n" + d["body"].strip())
        n = 0
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            head, _, rest = sec.partition("\n")
            heading = head.lstrip("# ").strip() if head.startswith("#") else ""
            words = (rest if heading else sec).split()
            step = max(1, chunk_words - overlap)
            for s in range(0, max(1, len(words)), step):
                piece = words[s:s + chunk_words]
                if not piece:
                    break
                chunks.append({
                    "chunk_id": f"{d['id']}#{n}", "doc_id": d["id"], "title": d["title"],
                    "section": heading, "label": d.get("label", ""), "source": d["source"],
                    "text": " ".join(piece),
                })
                n += 1
                if s + chunk_words >= len(words):
                    break
    return chunks


def chunk_embedding_text(c):
    return f"{c['title']}. {c['section']}. {c['text']}"


# --------------------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self, name):
        self.name, self.backend, self.model = name, None, None

    def fit(self, texts):
        if self.name != "tfidf":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.name)
                self.backend = "sbert"
            except Exception as e:  # no internet / package missing
                print(f"[rag] sentence-transformers unavailable ({type(e).__name__}); using TF-IDF")
        if self.backend is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self.model.fit(texts)
            self.backend = "tfidf"
        return self.encode(texts)

    def encode(self, texts):
        if self.backend == "sbert":
            v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            v = self.model.transform(texts).toarray()
        v = np.asarray(v, dtype=np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def build_index(cfg):
    write_model_card(cfg)
    r = cfg["rag"]
    docs = load_documents(cfg)
    chunks = chunk_documents(docs, r["chunk_words"], r["chunk_overlap"])
    emb = Embedder(r["embedder"])
    vecs = emb.fit([chunk_embedding_text(c) for c in chunks])
    out = ensure_dir(r["index_dir"])
    np.save(out / "embeddings.npy", vecs)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    meta = {"backend": emb.backend, "embedder": r["embedder"], "n_chunks": len(chunks), "n_docs": len(docs)}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    if emb.backend == "tfidf":
        pickle.dump(emb.model, open(out / "tfidf.pkl", "wb"))
    print(f"[rag] indexed {len(chunks)} chunks from {len(docs)} documents ({emb.backend}) -> {out}")


class Retriever:
    def __init__(self, cfg):
        d = Path(cfg["rag"]["index_dir"])
        self.meta = json.load(open(d / "meta.json"))
        self.chunks = [json.loads(line) for line in open(d / "chunks.jsonl", encoding="utf-8")]
        self.vecs = np.load(d / "embeddings.npy")
        self.emb = Embedder(self.meta["embedder"])
        self.emb.backend = self.meta["backend"]
        if self.emb.backend == "tfidf":
            self.emb.model = pickle.load(open(d / "tfidf.pkl", "rb"))
        else:
            from sentence_transformers import SentenceTransformer
            self.emb.model = SentenceTransformer(self.meta["embedder"])
        self.faiss = None
        try:
            import faiss
            self.faiss = faiss.IndexFlatIP(self.vecs.shape[1])
            self.faiss.add(self.vecs)
        except ImportError:
            pass

    def search(self, query, k=4, label=None):
        """Cosine search. If label is given, results from that label's note are boosted
        (metadata filtering), which keeps e.g. 'Mass' queries from drifting to 'Nodule'."""
        q = self.emb.encode([query])
        if self.faiss is not None:
            s, i = self.faiss.search(q, len(self.chunks))
            scores = np.empty(len(self.chunks), dtype=np.float32)
            scores[i[0]] = s[0]
        else:
            scores = self.vecs @ q[0]
        if label:
            scores = scores + 0.15 * np.array([c["label"] == label for c in self.chunks], dtype=np.float32)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[j], "score": float(scores[j])} for j in top]


def main():
    p = base_parser("Build or query the RAG index")
    p.add_argument("--build", action="store_true")
    p.add_argument("--query")
    p.add_argument("--k", type=int, default=4)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    if a.build:
        build_index(cfg)
    if a.query:
        for h in Retriever(cfg).search(a.query, a.k):
            print(f"{h['score']:.3f}  {h['chunk_id']:32s} {h['text'][:90]}...")


if __name__ == "__main__":
    main()
