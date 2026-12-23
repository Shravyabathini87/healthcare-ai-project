import re, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.helpers import DATA
class DrugRecommender:
    def __init__(self):
        d = pd.read_csv(DATA/"drug_dataset.csv").dropna(subset=["Drug_Name","Reason","Description"])
        self.df = d.drop_duplicates("Drug_Name").reset_index(drop=True)
        self.names = self.df.Drug_Name.tolist()
        # Brand names are removed from the text so name overlap cannot drive the score
        text = []
        for n, r, s in zip(self.df.Drug_Name, self.df.Reason, self.df.Description):
            for t in re.findall(r"[a-z]{3,}", n.lower()): s = re.sub(rf"\b{t}\b", " ", s, flags=re.I)
            text.append(s)
        self.X = TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True).fit_transform(text)
    def recommend(self, name, k=5):
        low = [n.lower() for n in self.names]
        q = (name or "").strip().lower()
        if q not in low: raise ValueError("Medicine not found. Pick a name from the list.")
        i = low.index(q)
        scores = cosine_similarity(self.X[i], self.X)[0]
        d = self.df.assign(Similarity=scores).drop(i)
        d = d[(d.Reason == self.df.Reason[i]) & (d.Similarity > 0.05)]
        return d.nlargest(k, "Similarity")[["Drug_Name","Reason","Similarity","Description"]]
    def search(self, text):
        t = (text or "").strip().lower()
        return [n for n in self.names if t in n.lower()] if t else []
    def conditions(self): return sorted(self.df.Reason.str.strip().unique())
    def by_condition(self, condition, k=10):
        d = self.df[self.df.Reason.str.strip() == condition]
        return d.head(k)[["Drug_Name","Description"]]
