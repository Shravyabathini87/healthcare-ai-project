import streamlit as st
from chatbot.rag_pipeline import MediBot
from utils.helpers import page
page("MediBot","🤖")
bot = st.cache_resource(MediBot)()
st.caption("Try: What is malaria? / Precautions for dengue / How much exercise do adults need?")
log = st.session_state.setdefault("log", [])
if q := st.chat_input("Ask about a disease, prevention or healthy living"):
    a, src = bot.answer(q)
    log += [("user", q, []), ("assistant", a, src)]
for role, text, src in log:
    with st.chat_message(role):
        st.write(text)
        for x in src: st.caption(f"Source: {x}")
