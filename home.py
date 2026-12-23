import streamlit as st
from utils.helpers import page
page("Healthcare Intelligence Network","🏥")
st.write("Four learning tools. Choose one from the sidebar.")
items = [("Disease prediction","Symptoms to likely conditions (Random Forest)."),("Similar medicines","Matched on recorded use and description."),
         ("Heart risk","Estimate from 11 clinical measurements."),("MediBot","Answers retrieved from local documents, with sources.")]
for col,(t,s) in zip(st.columns(4), items):
    with col.container(border=True): st.subheader(t); st.write(s)
st.subheader("About and contact")
st.write("College final-year project developed by **Bathini Shravya**.")
st.write("Department of Computer Science and Engineering, Malla Reddy Engineering College for Women, Hyderabad.")
st.write("Email: bathinishravyagoud@gmail.com")
