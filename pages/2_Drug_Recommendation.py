import streamlit as st
from models.drug_model import DrugRecommender
from utils.helpers import page
page("Medicine Recommendations","💊")
r = st.cache_resource(DrugRecommender)()
st.warning("Information only. The data has no ingredients or doses. Ask a doctor or pharmacist before taking or changing any medicine.")
a, b = st.tabs(["Alternatives to a medicine","Browse by condition"])
with a:
    n = st.selectbox("Medicine name (type to search)", r.names, index=0)
    k = st.slider("Number of results", 3, 15, 5)
    out = r.recommend(n, k)
    cur = r.df[r.df.Drug_Name == n].iloc[0]
    st.markdown(f"**{n}** is listed for: {cur.Reason}")
    st.caption(str(cur.Description))
    if out.empty: st.info("No sufficiently similar medicine found. Try another one.")
    for _, x in out.iterrows():
        with st.container(border=True):
            st.markdown(f"**{x.Drug_Name}**")
            st.progress(min(float(x.Similarity),1.0), text=f"Text similarity {x.Similarity:.0%}")
            st.write(x.Description)
with b:
    c = st.selectbox("Condition", r.conditions())
    st.dataframe(r.by_condition(c), hide_index=True)
