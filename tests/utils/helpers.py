from pathlib import Path
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
DATA, SAVED = ROOT/"data", ROOT/"models"/"saved"
def page(title, icon):
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(f"<style>{(ROOT/'assets/styles.css').read_text()}</style>", unsafe_allow_html=True)
    st.title(f"{icon} {title}")
    st.caption("Educational demo only. Not a diagnosis or prescription. In an emergency call 108 (India) or your local number.")
