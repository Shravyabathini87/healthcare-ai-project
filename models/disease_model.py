import joblib, pandas as pd
from utils.helpers import DATA, SAVED
def load(): return joblib.load(SAVED/"disease.joblib")
def predict(bundle, symptoms):
    cols, model = bundle["features"], bundle["model"]
    known = [s for s in symptoms if s in cols]
    if not known: raise ValueError("Select at least one recognised symptom.")
    x = pd.DataFrame([[int(c in known) for c in cols]], columns=cols)
    p = model.predict_proba(x)[0]
    return [(model.classes_[i], float(p[i])) for i in p.argsort()[::-1][:3]]
def info(disease):
    def row(f, col):
        d = pd.read_csv(DATA/"disease"/f)
        return d[d[col].str.split().str.join(" ").str.lower() == " ".join(disease.split()).lower()]
    a, b = row("description.csv","Disease"), row("precautions_df.csv","Disease")
    desc = a.Description.iloc[0] if len(a) else "No description in dataset."
    prec = [v for k,v in b.iloc[0].items() if k.startswith("Precaution") and pd.notna(v)] if len(b) else []
    return desc, prec
