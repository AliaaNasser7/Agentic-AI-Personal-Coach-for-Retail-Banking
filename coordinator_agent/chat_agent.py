"""
Chat agent v3.
- Reads the cached dashboard, so it never re-runs the agents (fast).
- Questions about a month ("how were my expenses in October?") are answered by CODE from that
  month's actual transactions: no LLM, no averages, always consistent with the Spending tab.
- Questions that have nothing to do with the customer's money get an instant, fixed reply.
- Common questions (advice, the gap) are answered straight from the agents' own text.
- Everything else makes ONE short LLM call, and the reply is rejected if it uses a number
  that is not in the data (then a plain fact-based reply is returned instead).
"""
import re

import pandas as pd
import requests

from agent_stubs import LLM_MODEL, clean_llm_text
from dash_cache import get_dashboard_data
from spending_agent_tools import SpendingAgentError, get_month_summary

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_TIMEOUT_SECONDS = 25  # a slow model must never keep the customer waiting; we fall back to facts

INTENTS = {
    "subscriptions": ["cancel", "unsubscribe", "which subscription", "too many subscription", "overlap",
                      "netflix", "shahid", "watch it", "anghami", "spotify", "streaming"],
    "gap": ["gap", "shortfall", "two numbers", "different number"],
    "advice": ["what should i", "recommend", "advice", "suggest", "how can i", "how may i", "how do i",
               "improve", "spend less", "cut ", "reduce"],
    "spending": ["spend", "spent", "expense", "overspend", "money go"],
    "goals": ["goal", "saving", "save", "emergency", "installment"],
    "future": ["future", "project", "forecast", "balance", "simulat", "interest", "deposit", "grow"],
}
# Words that show a question is about the customer's money even when no intent matched.
FINANCE_STEMS = ["money", "income", "salary", "bank", "account", "loan", "invest", "budget", "subscription",
                 "cash", "rent", "bill", "egp", "afford", "payment", "cost", "categor", "shopping", "dining",
                 "grocer", "transport", "debt", "credit", "pay "]
CATEGORY_WORDS = {
    "dining": "Dining/Restaurants", "restaurant": "Dining/Restaurants", "food": "Dining/Restaurants",
    "talabat": "Dining/Restaurants", "grocer": "Groceries", "shopping": "Shopping", "transport": "Transportation",
    "uber": "Transportation", "subscription": "Subscriptions", "entertainment": "Entertainment",
    "cinema": "Entertainment", "cash": "Cash Withdrawal", "health": "Healthcare", "pharmacy": "Healthcare",
    "rent": "Rent/Installment", "utilit": "Utilities", "bills": "Utilities", "education": "Education",
}
OUT_OF_SCOPE_REPLY = ("I'm your personal finance coach, so I can only help with your own money: your spending, "
                      "your goals, your savings and your balance forecast. For example, try asking "
                      "\"How did I spend in October?\" or \"Am I on track for my goal?\"")

_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_MONTH_WORD = re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
                         r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b")
_MAY_AS_MONTH = re.compile(r"\b(?:in|during|for|of|since|from|until|last|this)\s+may\b")
_ISO_MONTH = re.compile(r"\b(20\d\d)[-/](\d{1,2})\b")


def detect(text):
    t = text.lower()
    return [k for k, words in INTENTS.items() if any(w in t for w in words)]


def detect_month(text):
    """The month the customer asks about: 'oct', '2026-10', 'this month', 'last month' or None.
    'this month' means the latest month in the data."""
    t = text.lower()
    m = _ISO_MONTH.search(t)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    if re.search(r"\blast month\b", t):
        return "last month"
    if re.search(r"\b(this|current) month\b", t):
        return "this month"
    m = _MONTH_WORD.search(t)
    if m and (m.group(1) != "may" or _MAY_AS_MONTH.search(t)):
        return m.group(1)[:3]
    return None


def detect_category(text):
    t = text.lower()
    return next((cat for word, cat in CATEGORY_WORDS.items() if word in t), None)


def in_scope(text, intents, month, category):
    t = text.lower()
    return bool(intents or month or category or any(w in t for w in FINANCE_STEMS))


def _allowed(text):
    out = set()
    for n in _NUM.findall(text):
        n = n.replace(",", "")
        out.add(n)
        out.add(str(round(float(n))))  # rounded versions are fine too
    return out


def month_answer(customer_id, month_token, category=None):
    """Plain-language summary of one month, computed by code from the transactions."""
    try:
        m = get_month_summary(customer_id, month_token)
    except SpendingAgentError as e:
        span = re.findall(r"20\d\d-\d\d", str(e).split("Available months:")[-1])
        if len(span) == 2:
            first, last = (pd.Period(x).strftime("%B %Y") for x in span)
            return f"I only have your data from {first} to {last}, so I can't tell you about that month."
        return "I don't have data for that month."
    label = pd.Period(m["month"]).strftime("%B %Y")
    if m["is_partial"]:
        label += f" (so far, through {pd.Timestamp(m['data_through']).strftime('%d %B')})"
    cmp_cats = (m["compared_with_earlier_months"] or {}).get("by_category", {})

    if category:
        amount = m["by_category"].get(category, 0.0)
        text = f"In {label} you spent {amount:,.0f} EGP on {category}."
        usual = cmp_cats.get(category, {}).get("usual")
        if usual:
            text += f" Your usual month is about {usual:,.0f} EGP."
        return text

    text = (f"In {label} you earned {m['income']:,.0f} EGP, spent {m['spending']:,.0f} EGP "
            f"and moved {m['saved']:,.0f} EGP to savings. ")
    if m["left_over"] >= 0:
        text += f"{m['left_over']:,.0f} EGP stayed in your account."
    else:
        text += f"You spent {abs(m['left_over']):,.0f} EGP more than you brought in."
    top = list(m["by_category"].items())[:3]
    if top:
        text += " Your biggest categories were " + ", ".join(f"{c} ({a:,.0f})" for c, a in top) + "."
    higher = sorted(
        ((c, v["this_month"], v["usual"]) for c, v in cmp_cats.items()
         if v["usual"] > 0 and v["this_month"] >= 1.3 * v["usual"] and v["this_month"] - v["usual"] >= 300),
        key=lambda x: x[1] - x[2], reverse=True)[:2]
    if higher:
        text += " Higher than your usual: " + "; ".join(f"{c} {a:,.0f} vs {u:,.0f} usual" for c, a, u in higher) + "."
    elif cmp_cats:
        text += " Nothing stood out compared with your earlier months."
    return text


def direct_answer(intents, D, customer_id=None, month=None, category=None):
    """Instant answers built from the agents' own numbers/text - no LLM, always consistent."""
    T = D["tabs"]
    sim = T.get("simulation")
    if "subscriptions" in intents:
        review = D.get("subscription_review")
        if review:
            return review["summary"]
    if "gap" in intents and D.get("gap_explained"):
        return " ".join(g["explanation"] for g in D["gap_explained"])
    if "advice" in intents:
        o = T.get("overview") or {}
        recs = o.get("recommendations") or []
        if recs:
            r = recs[0]
            return f'{o.get("summary", "")} My top suggestion: {r["action"]} {r["estimated_impact"]}'.strip()
    if customer_id and (month or (category and "spending" in intents) or intents == ["spending"]):
        return month_answer(customer_id, month or "this month", category)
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


def facts(intents, D, customer_id=None):
    """Plain fact sentences for the sections the question is about (all sections if unclear)."""
    T, out = D["tabs"], []
    s, g, sim = T.get("spending"), T.get("goals"), T.get("simulation")
    if s and "error" not in s and (not intents or "spending" in intents):
        if customer_id:
            out.append(month_answer(customer_id, "this month"))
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
                                        "stream": False, "keep_alive": "30m",
                                        "options": {"temperature": 0, "num_predict": 200}},
                      timeout=LLM_TIMEOUT_SECONDS)
    r.raise_for_status()
    return clean_llm_text(r.json()["message"]["content"])


def warm_up():
    """Loads the model into memory. Call once when the server starts so the first chat answer is not slow."""
    try:
        requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "messages": [{"role": "user", "content": "hi"}],
                                        "stream": False, "keep_alive": "30m", "options": {"num_predict": 1}},
                      timeout=120)
    except Exception as e:
        print(f"[CHAT] model warm-up skipped: {e}")


def chat_with_coach(customer_id, user_text):
    D = get_dashboard_data(customer_id)
    if "error" in D:
        return {"customer_id": customer_id, "reply": "I couldn't find that customer.", "source": "error",
                "used_fallback": True}
    intents, month, category = detect(user_text), detect_month(user_text), detect_category(user_text)

    if not in_scope(user_text, intents, month, category):
        return {"customer_id": customer_id, "reply": OUT_OF_SCOPE_REPLY, "source": "out_of_scope",
                "topics": [], "used_fallback": False}

    direct = direct_answer(intents, D, customer_id, month, category)
    if direct:
        return {"customer_id": customer_id, "reply": direct, "source": "direct", "topics": intents,
                "used_fallback": False}

    lines = facts(intents, D, customer_id) or facts([], D, customer_id)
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
