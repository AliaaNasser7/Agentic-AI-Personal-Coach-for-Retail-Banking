"""
Chat agent v2.
- Reads the cached dashboard, so it never re-runs the agents (fast).
- Common questions (advice, the gap) are answered straight from the agents' own text.
- Everything else makes ONE LLM call, and the reply is rejected if it uses a number
  that is not in the data (then a plain fact-based reply is returned instead).
"""
import re

import requests

from agent_stubs import LLM_MODEL, clean_llm_text
from dash_cache import get_dashboard_data

OLLAMA_URL = "http://localhost:11434/api/chat"
INTENTS = {
    "gap": ["gap", "shortfall", "two numbers", "different number"],
    "advice": ["what should i", "recommend", "advice", "suggest", "how can i", "improve"],
    "spending": ["spend", "expense", "overspend", "money go"],
    "goals": ["goal", "saving", "save", "emergency", "installment"],
    "future": ["future", "project", "forecast", "balance", "simulat", "interest", "deposit", "grow"],
}
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def detect(text):
    t = text.lower()
    return [k for k, words in INTENTS.items() if any(w in t for w in words)]


def _allowed(text):
    out = set()
    for n in _NUM.findall(text):
        n = n.replace(",", "")
        out.add(n)
        out.add(str(round(float(n))))  # rounded versions are fine too
    return out


def direct_answer(intents, D):
    """Instant answers built from the agents' own numbers/text - no LLM, always consistent."""
    T = D["tabs"]
    s, sim = T.get("spending"), T.get("simulation")
    if "gap" in intents and D.get("gap_explained"):
        return " ".join(g["explanation"] for g in D["gap_explained"])
    if "advice" in intents:
        o = T.get("overview") or {}
        recs = o.get("recommendations") or []
        if recs:
            r = recs[0]
            return f'{o.get("summary", "")} My top suggestion: {r["action"]} {r["estimated_impact"]}'.strip()
    if intents == ["spending"] and s and "error" not in s:
        text = (f"On average you earn {s['avg_monthly_income']:,.1f} EGP and spend {s['avg_monthly_spending']:,.1f} EGP "
                f"per month, leaving a surplus of {s['monthly_surplus']:,.1f} EGP.")
        for o in s.get("overspending_categories", [])[:1]:
            text += f" Watch out: {o['category']} spending in {o['month']} was {o['vs_avg_pct']}% above your usual."
        return text
    if intents == ["future"] and sim and "error" not in sim:
        bp = sim["baseline_projection"]
        last = bp["projection"][-1]
        text = (f"Your latest balance in the data is {bp['last_known_balance']:,.1f} EGP (as of {bp['last_known_date']}). "
                f"At your current pace it should reach {last['projected_balance']:,.1f} EGP by {last['date']}, "
                f"{len(bp['projection'])} months later.")
        if sim.get("top_scenarios"):
            text += f" The best way to free up cash adds {sim['top_scenarios'][0]['monthly_gain']:,.1f} EGP per month."
        return text
    return None


def facts(intents, D):
    """Plain fact sentences for the sections the question is about (all sections if unclear)."""
    T, out = D["tabs"], []
    s, g, sim = T.get("spending"), T.get("goals"), T.get("simulation")
    if s and "error" not in s and (not intents or "spending" in intents):
        out.append(f"Average monthly income {s['avg_monthly_income']:,.1f}, spending {s['avg_monthly_spending']:,.1f}, "
                   f"surplus {s['monthly_surplus']:,.1f} EGP.")
        for o in s.get("overspending_categories", [])[:2]:
            out.append(f"In {o['month']}, {o['category']} spending was {o['vs_avg_pct']}% above usual.")
    if g and "error" not in g and (not intents or "goals" in intents):
        for x in g.get("goals", []):
            out.append(f"Goal '{x['goal_name']}': target {x['target_amount']:,.1f}, needs {x['monthly_required']:,.1f} "
                       f"per month, status {x['status']}.")
    if sim and "error" not in sim and (not intents or "future" in intents):
        bp = sim["baseline_projection"]
        last = bp["projection"][-1]
        out.append(f"Balance on {bp['last_known_date']} was {bp['last_known_balance']:,.1f}, projected {last['projected_balance']:,.1f} by {last['date']}.")
        if sim.get("top_scenarios"):
            out.append(f"Best way to free up cash adds {sim['top_scenarios'][0]['monthly_gain']:,.1f} per month.")
        flex = sim.get("top_products", {}).get("flexible") or []
        if flex:
            out.append(f"Best flexible savings option: {flex[0]['product']}, interest about {flex[0]['interest_earned']:,.1f}.")
    return out


def ask_llm(question, lines):
    prompt = (
        "You are a friendly personal finance coach for a bank customer. Currency is EGP.\n"
        f'Customer question: "{question}"\n\nFacts (use ONLY these numbers, never invent any):\n- '
        + "\n- ".join(lines)
        + "\n\nRules: 2-4 sentences, warm and direct. If the facts do not answer the question, say so. "
          "Do not do any arithmetic or show calculations; just state the facts. No greeting, no sign-off, no [placeholders]."
    )
    r = requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                                        "stream": False}, timeout=90)
    r.raise_for_status()
    return clean_llm_text(r.json()["message"]["content"])


def chat_with_coach(customer_id, user_text):
    D = get_dashboard_data(customer_id)
    if "error" in D:
        return {"customer_id": customer_id, "reply": "I couldn't find that customer.", "source": "error",
                "used_fallback": True}
    intents = detect(user_text)
    direct = direct_answer(intents, D)
    if direct:
        return {"customer_id": customer_id, "reply": direct, "source": "direct", "topics": intents,
                "used_fallback": False}

    lines = facts(intents, D) or facts([], D)
    fallback = " ".join(lines) or "I don't have enough data to answer that right now."
    try:
        reply = ask_llm(user_text, lines)
        if not reply or (_allowed(reply) - _allowed(" ".join(lines) + " " + user_text)):
            raise ValueError("reply was empty or used numbers that are not in the data")
        source = "llm"
    except Exception as e:
        print(f"[CHAT] using fact-based reply: {e}")
        reply, source = fallback, "fallback"
    return {"customer_id": customer_id, "reply": reply, "source": source, "topics": intents,
            "used_fallback": source == "fallback"}
