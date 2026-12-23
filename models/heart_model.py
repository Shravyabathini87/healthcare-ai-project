import joblib, pandas as pd
from utils.helpers import SAVED
NUM = ["age","resting_bp_s","cholesterol","max_heart_rate","oldpeak"]
CAT = ["sex","chest_pain_type","fasting_blood_sugar","resting_ecg","exercise_angina","st_slope"]
RANGES = {"age":(18,100),"resting_bp_s":(70,250),"cholesterol":(80,650),"max_heart_rate":(60,220),"oldpeak":(-3,7)}
CODES = {"sex":[0,1],"chest_pain_type":[1,2,3,4],"fasting_blood_sugar":[0,1],"resting_ecg":[0,1,2],"exercise_angina":[0,1],"st_slope":[1,2,3]}
def load(): return joblib.load(SAVED/"heart.joblib")
def predict(model, v):
    for k,(lo,hi) in RANGES.items():
        if k not in v or not lo <= v[k] <= hi: raise ValueError(f"{k} must be between {lo} and {hi}")
    for k,a in CODES.items():
        if v.get(k) not in a: raise ValueError(f"{k} must be one of {a}")
    return float(model.predict_proba(pd.DataFrame([v])[NUM+CAT])[0,1])
