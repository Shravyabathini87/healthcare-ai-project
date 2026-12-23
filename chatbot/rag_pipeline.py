import faiss, pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.helpers import DATA
NONE = "The knowledge base does not cover this. Please ask a qualified health professional."
class MediBot:
    def __init__(self, folder=DATA/"knowledge"):
        self.chunks = []
        for f in sorted(folder.glob("*")):
            if f.suffix.lower() == ".pdf":
                parts = [(f"{f.name}, page {i}", p.extract_text() or "") for i,p in enumerate(PdfReader(f).pages,1)]
            elif f.suffix.lower() in (".md",".txt"):
                head, *body = f.read_text(encoding="utf-8").split("\n\n")
                src = f"{f.name} | {head.replace('Source: ','')}"
                parts = [(src, b) for b in body]
            else: continue
            for src, t in parts:
                w = t.split()
                self.chunks += [(src, " ".join(w[i:i+120])) for i in range(0, len(w), 100)]
        if folder == DATA/"knowledge":
            d = pd.read_csv(DATA/"disease"/"description.csv")
            p = pd.read_csv(DATA/"disease"/"precautions_df.csv")
            p["Disease"] = p.Disease.str.split().str.join(" ").str.lower()
            for name, desc in zip(d.Disease, d.Description):
                row = p[p.Disease == " ".join(name.split()).lower()]
                tips = [v for k,v in row.iloc[0].items() if k.startswith("Precaution") and pd.notna(v)] if len(row) else []
                self.chunks.append(("disease reference dataset", f"{name}: {desc} Precautions: {', '.join(tips)}."))
        if not self.chunks: raise ValueError("Add documents to data/knowledge.")
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        X = self.vec.fit_transform([t for _,t in self.chunks]).toarray().astype("float32")
        self.index = faiss.IndexFlatIP(X.shape[1]); self.index.add(X)
    def answer(self, question, threshold=0.18):
        if (question or "").strip().lower().strip("!.?") in ("hi","hello","hey"):
            return "Hello! Ask me about a disease, its precautions, or healthy living.", []
        q = self.vec.transform([question or ""]).toarray().astype("float32")
        s, ids = self.index.search(q, 3)
        hits = [(self.chunks[i], float(v)) for v,i in zip(s[0], ids[0]) if i >= 0 and v >= threshold]
        if not hits: return NONE, []
        hits = [h for h in hits[:2] if h[1] >= 0.8*hits[0][1]]
        return "\n\n".join(t for (_,t),_ in hits), sorted({c[0] for c,_ in hits})
