import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from models.heart_model import NUM, CAT
from utils.helpers import DATA, SAVED, ROOT
OUT = ROOT/"reports"/"model_evaluation"
def fit(name, model, X, y):
    a,b,c,d = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model.fit(a, c); pred = model.predict(b)
    p,r,f,_ = precision_recall_fscore_support(d, pred, average="macro", zero_division=0)
    m = dict(accuracy=accuracy_score(d,pred), precision=p, recall=r, f1=f, train_rows=len(a), test_rows=len(b))
    (OUT/f"{name}.json").write_text(json.dumps(m, indent=2))
    fig, ax = plt.subplots(figsize=(14,14) if name=="disease" else (5,4))
    ConfusionMatrixDisplay.from_predictions(d, pred, ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout(); fig.savefig(OUT/f"{name}_confusion.png", dpi=80); plt.close(fig)
    print(name, m); return model
def main():
    SAVED.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA/"disease"/"Training.csv").drop_duplicates()
    X, y = d.drop(columns="prognosis"), d.prognosis.str.strip()
    X = X.drop(columns=[c for c in X if c.endswith(".1")]); X.columns = [c.replace(" ","") for c in X]
    m = fit("disease", RandomForestClassifier(300, random_state=42), X, y)
    joblib.dump({"model":m, "features":list(X.columns)}, SAVED/"disease.joblib")
    h = pd.read_csv(DATA/"heart_dataset.csv").drop_duplicates()
    for c in ["cholesterol","resting_bp_s","st_slope"]: h[c] = h[c].replace(0, np.nan)
    pre = ColumnTransformer([("n", SimpleImputer(strategy="median"), NUM),
        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), CAT)])
    m = fit("heart", make_pipeline(pre, RandomForestClassifier(300, min_samples_leaf=4, random_state=42)), h[NUM+CAT], h.target.astype(int))
    joblib.dump(m, SAVED/"heart.joblib")
if __name__ == "__main__": main()
