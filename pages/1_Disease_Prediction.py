import pandas as pd, plotly.express as px, streamlit as st
from models import disease_model as dm
from utils.helpers import page
page("Disease Prediction","🩺")
b = st.cache_resource(dm.load)()
s = st.multiselect("Symptoms", b["features"], format_func=lambda x: x.replace("_"," "))
if st.button("Predict", type="primary"):
    if not s: st.error("Select at least one symptom.")
    else:
        with st.spinner("Predicting"): res = dm.predict(b, s)
        if len(s) < 3: st.warning("Fewer than 3 symptoms: this result is very unreliable.")
        name, p = res[0]
        st.subheader(f"{name} (model score {p:.0%})")
        st.plotly_chart(px.bar(pd.DataFrame(res, columns=["Condition","Score"]), x="Score", y="Condition", orientation="h"))
        desc, prec = dm.info(name)
        st.write(desc)
        st.markdown("**Precautions listed in the dataset**\n" + "".join(f"\n- {x}" for x in prec))
        st.info("Rest, stay hydrated, note when symptoms began, and see a doctor, urgently for chest pain or breathing difficulty.")
