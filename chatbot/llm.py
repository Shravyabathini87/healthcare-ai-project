import os, requests
from chatbot.rag_pipeline import NONE
SYSTEM = ("You are MediBot, a warm, friendly health education assistant. Reply in plain everyday language, "
 "briefly, and ask one follow-up question when it helps. Use the notes when they are relevant. You may add "
 "well-established general health knowledge, but say when the notes do not cover it. Never diagnose or "
 "prescribe or give doses. For warning signs, tell the person to get urgent care (108 in India).")
def reply(bot, question, history, key=""):
    found, sources = bot.answer(question)
    if key:
        msgs = [{"role":"system","content":SYSTEM + "\n\nNotes:\n" + ("none" if found == NONE else found)}]
        msgs += [{"role":r,"content":t} for r,t,_ in history[-6:]] + [{"role":"user","content":question}]
        try:
            res = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=30,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": os.getenv("GROQ_MODEL","openai/gpt-oss-120b"), "messages": msgs})
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"], sources or ["AI general knowledge, not from the notes"]
        except (requests.RequestException, KeyError, ValueError) as e:
            note = f"_AI mode failed ({type(e).__name__}: check the key and internet). Showing notes instead._\n\n"
    else:
        note = ""
    q = question.strip().lower().strip("!.? ")
    if q in ("thanks","thank you","ok","okay"): return "You're welcome! Anything else you'd like to ask?", []
    if found == NONE:
        return note + "Sorry, I don't have notes on that yet. Try naming a symptom or condition, like *fever* or *asthma*.", []
    if not sources: return note + found, []
    return note + f"Here's what I found:\n\n{found}\n\nWould you like to ask about anything else?", sources
