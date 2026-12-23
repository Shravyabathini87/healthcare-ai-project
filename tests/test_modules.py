import pytest
from streamlit.testing.v1 import AppTest
from models import disease_model as dm, heart_model as hm
from models.drug_model import DrugRecommender
from chatbot.rag_pipeline import MediBot, NONE
from utils.helpers import ROOT, DATA
import pandas as pd

def test_disease():
    b = dm.load()
    assert dm.predict(b, ["itching","skin_rash","nodal_skin_eruptions"])[0][0] == "Fungal infection"
    for bad in ([], ["not_real"]):
        with pytest.raises(ValueError): dm.predict(b, bad)
def test_disease_info_complete():
    for name in dm.load()["model"].classes_:
        desc, prec = dm.info(name); assert prec and not desc.startswith("No "), name
def test_drug():
    r = DrugRecommender(); n = r.names[0]; out = r.recommend(n)
    assert len(out) and n not in set(out.Drug_Name) and set(out.Reason) == {r.df.Reason[0]}
    with pytest.raises(ValueError): r.recommend("zzz")
V = dict(age=63,resting_bp_s=150,cholesterol=280,max_heart_rate=110,oldpeak=2.5,sex=1,chest_pain_type=4,fasting_blood_sugar=1,resting_ecg=0,exercise_angina=1,st_slope=2)
def test_heart():
    m = hm.load(); low = dict(V,age=30,resting_bp_s=110,cholesterol=180,max_heart_rate=185,oldpeak=0,sex=0,chest_pain_type=2,fasting_blood_sugar=0,exercise_angina=0,st_slope=1)
    assert hm.predict(m,V) > 0.5 > hm.predict(m,low)
    with pytest.raises(ValueError): hm.predict(m, dict(V, age=5))
def test_chatbot():
    bot = MediBot(); a, src = bot.answer("What are symptoms of diabetes?")
    assert "thirst" in a and src
    assert bot.answer("How do I repair a car engine?") == (NONE, [])
@pytest.mark.parametrize("f", ["home.py"]+[f"pages/{p.name}" for p in (ROOT/"pages").glob("*.py")])
def test_pages(f):
    at = AppTest.from_file(str(ROOT/f), default_timeout=60).run(); assert not at.exception
def test_page_interactions():
    at = AppTest.from_file(str(ROOT/"pages/1_Disease_Prediction.py"), default_timeout=60).run()
    at.button[0].click().run(); assert at.error
    at.multiselect[0].select("itching").select("skin_rash").run(); at.button[0].click().run(); assert at.subheader and not at.exception
    at = AppTest.from_file(str(ROOT/"pages/3_Heart_Risk_Assessment.py"), default_timeout=60).run()
    assert at.number_input[0].value == 30
    at.button[1].click().run(); assert at.number_input[0].value == 63
    at.button[2].click().run(); assert at.metric[0].value > "50" and not at.exception
    at = AppTest.from_file(str(ROOT/"pages/4_MediBot.py"), default_timeout=60).run()
    at.chat_input[0].set_value("How much exercise do adults need?").run(); assert at.caption and not at.exception
def test_chat_topics():
    bot = MediBot()
    for q,w in [("What is malaria?","Malaria"),("precautions for dengue","Dengue"),("tell me about asthma","Asthma"),("what is hypertension","ypertension"),("hello","Hello")]:
        assert w in bot.answer(q)[0], q
