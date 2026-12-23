import streamlit as st
from models import heart_model as hm
from utils.helpers import page
page("Heart Risk Assessment","❤️")
model = st.cache_resource(hm.load)()
NUMS = {"age":"Age (years)","resting_bp_s":"Resting systolic BP (mm Hg)","cholesterol":"Cholesterol (mg/dL)","max_heart_rate":"Maximum heart rate","oldpeak":"ST depression (oldpeak)"}
SEL = {"sex":("Sex",["Female","Male"]),"chest_pain_type":("Chest pain",["Typical angina","Atypical angina","Non-anginal","Asymptomatic"]),
 "fasting_blood_sugar":("Fasting blood sugar above 120 mg/dL",["No","Yes"]),"resting_ecg":("Resting ECG",["Normal","ST-T abnormality","LV hypertrophy"]),
 "exercise_angina":("Exercise-induced angina",["No","Yes"]),"st_slope":("ST slope",["Up","Flat","Down"])}
LOW = dict(age=30,resting_bp_s=110,cholesterol=180,max_heart_rate=185,oldpeak=0,sex=0,chest_pain_type=2,fasting_blood_sugar=0,resting_ecg=0,exercise_angina=0,st_slope=1)
HIGH = dict(age=63,resting_bp_s=150,cholesterol=280,max_heart_rate=110,oldpeak=2.5,sex=1,chest_pain_type=4,fasting_blood_sugar=1,resting_ecg=0,exercise_angina=1,st_slope=2)
def fill(e):
    for k in NUMS: st.session_state[k] = float(e[k])
    for k,(_,o) in SEL.items(): st.session_state[k] = o[e[k]-hm.CODES[k][0]]
if "age" not in st.session_state: fill(LOW)
x, y = st.columns(2)
x.button("Fill low-risk example", on_click=fill, args=(LOW,))
y.button("Fill high-risk example", on_click=fill, args=(HIGH,))
st.info("The form starts with example data. Replace it with real values before reading the result.")
with st.form("h"):
    cols = st.columns(2)
    v = {k: cols[0].number_input(l, *map(float, hm.RANGES[k]), key=k) for k,l in NUMS.items()}
    for k,(l,o) in SEL.items(): v[k] = hm.CODES[k][o.index(cols[1].selectbox(l, o, key=k))]
    go = st.form_submit_button("Assess risk", type="primary")
if go:
    p = hm.predict(model, v)
    st.metric("Model score for heart disease", f"{p:.0%}"); st.progress(p)
    (st.error if p >= .5 else st.success)("Higher-risk pattern: see a doctor." if p >= .5 else "Lower-risk pattern. This does not rule out disease.")
    st.caption("Trained on a small, older research dataset; not a calibrated personal probability.")
