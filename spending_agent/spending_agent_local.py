"""
Setup :
    1. Install Ollama: https://ollama.com
    2. Download a model: ollama pull llama3.1:8b
"""

import json

import requests

import pandas as pd

from spending_agent_tools import (
    _load_customers,
    detect_overspending_categories,
    get_month_summary,
    get_monthly_breakdown,
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.1:8b"  

def _context(customer_id: str) -> dict:
    """Everything the message may talk about: the latest month's ACTUAL numbers (never averages)."""
    month = get_month_summary(customer_id, "this month")
    flags = [f for f in detect_overspending_categories(customer_id, scope="latest_month")][:3]
    top = list(month["by_category"].items())[:3]
    return {
        "month": month,
        "label": pd.Period(month["month"]).strftime("%B %Y"),
        "flags": flags,
        "top": top,
        "history_months": len(get_monthly_breakdown(customer_id)),
    }


# Building the prompt
def build_prompt(customer_id: str, ctx: dict = None) -> str:
    ctx = ctx or _context(customer_id)
    customers = _load_customers()
    customer_row = customers[customers["customer_id"] == customer_id].iloc[0]
    m, flags = ctx["month"], ctx["flags"]

    flags_block = (
        json.dumps([{"category": f["category"], "this_month": f["month_amount"],
                     "usual": f["avg_other_months"], "above_usual_pct": f["vs_avg_pct"]} for f in flags], indent=2)
        if flags
        else "NONE. Spending this month is consistent with the customer's usual habits. Do not mention any specific category or amount as a concern."
    )
    if m["left_over"] >= 0:
        left = f"{m['left_over']} EGP stayed in the account"
    else:
        left = f"the customer spent {abs(m['left_over'])} EGP MORE than they earned"
    top_block = ", ".join(f"{c} {a} EGP" for c, a in ctx["top"])

    prompt = f"""You are a friendly, encouraging personal finance coach for a retail bank customer.

Customer profile:
- Name: {customer_row['name']}
- Age: {customer_row['age']}
- Job: {customer_row['job']}

Actual numbers for {ctx['label']} (calculated from their real transactions, not averages):
- Income: {m['income']} EGP
- Spending (without savings transfers): {m['spending']} EGP
- Moved to savings: {m['saved']} EGP
- Left over: {left}
- Biggest spending categories: {top_block}
- Months of history available: {ctx['history_months']}

Overspending flags (categories where this month is notably above the customer's own usual month):
{flags_block}

STRICT RULES - follow these exactly:
- You may ONLY reference numbers, categories, and facts that appear explicitly above.
- If the overspending flags say NONE, you must NOT describe any category as a concern and you must NOT
  invent any amount. Acknowledge the month in a positive way and give ONE generic, category-agnostic tip
  (e.g. about growing savings or building an emergency fund).
- If the overspending flags list ONE OR MORE categories, you MUST explicitly name at least the top one and
  its percentage. You must NOT say spending is "consistent with their usual habits", "normal", or "on track"
  when real overspending flags are listed above.
- If the months of history is less than 3, say that you only have that many months of data so far, so your
  read is early.
- Never state a number that was not given to you above. Never mention averages.

Write a short coaching message (3-5 sentences) directly to the customer:
1. Start with something positive or neutral (don't lead with criticism).
2. If there ARE overspending flags above, mention the most significant one specifically, using the real
   numbers, in a supportive (not judgmental) tone.
3. End with one concrete, encouraging suggestion.
4. Keep the tone warm and human - like a coach, not a bank statement.
"""
    return prompt


# Calling the model via Ollama
def call_llm(prompt: str) -> str:
    #Sends the prompt to a locally running Ollama server.
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,  # get the full response at once instead of token-by-token
    }

    try:
        response = requests.post(OLLAMA_URL, json=body, timeout=120)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Could not reach the local Ollama server at http://localhost:11434.\n"
            "Make sure Ollama is installed and running:\n"
            "  1. Install from https://ollama.com\n"
            "  2. Run: ollama pull llama3.1:8b\n"
            "  3. Run: ollama serve  (or just open the Ollama app)"
        )

    data = response.json()
    return data["message"]["content"].strip()


#Lightweight guardrail check
KNOWN_CATEGORIES = [
    "Rent/Installment", "Utilities", "Groceries", "Transportation",
    "Dining/Restaurants", "Entertainment", "Shopping", "Subscriptions",
    "Healthcare", "Savings Transfer", "Cash Withdrawal", "Education",
]


def check_for_hallucinated_categories(message: str, overspending_summary: list, allowed_extra=()) -> list:
    """
    Cheap sanity check: if the LLM's message names a spending category
    that was NOT in the actual overspending flags we gave it, that's a
    red flag the model may have invented a concern. Returns a list of
    suspicious category names found (empty list = looks clean).
    This is NOT a full guardrail agent , just a fast local check useful
    during development. A production system should validate more rules.
    """
    # categories the prompt itself listed (flags + biggest categories) are fair to mention
    flagged_categories = {item["category"] for item in overspending_summary} | set(allowed_extra)
    suspicious = []

    message_lower = message.lower()
    for category in KNOWN_CATEGORIES:
        # crude keyword match (e.g. "Dining/Restaurants" -> "dining")
        keyword = category.split("/")[0].lower()
        if keyword in message_lower and category not in flagged_categories:
            suspicious.append(category)
    return suspicious

"""
# Phrases that claim spending is normal/consistent used to catch the model falsely reassuring the customer when a real flag was ignored.
_REASSURANCE_PHRASES = [
    "consistent with your usual", "consistent with their usual",
    "in line with your usual", "normal spending", "usual habits",
    "spending is consistent", "everything looks good", "on track",
]"""


def check_for_ignored_real_flags(message: str, overspending_summary: list) -> list:
    """
    the more dangerous direction: if there are real overspending flags,
    but the message uses reassuring language without naming any of the
    actually flagged categories, the model likely ignored a real
    warning. Returns the list of real flagged categories that were
    silently dropped (empty list = looks clean, or there was nothing to
    flag in the first place).
    """
    if not overspending_summary:
        return []  # nothing real was flagged, so nothing can be "ignored"

    message_lower = message.lower()
    flagged_categories = {item["category"] for item in overspending_summary}

    mentioned = {
        category for category in flagged_categories
        if category.split("/")[0].lower() in message_lower
    }

    if not mentioned:
        return sorted(flagged_categories)

    return []


def check_for_surplus_deficit_contradiction(message: str, monthly_surplus: float):  # monthly_surplus = this month's left_over
    """
    Returns a warning string if the message uses financially contradictory
    language relative to the customer's real monthly_surplus value, else None.
    """
    message_lower = message.lower()

    if monthly_surplus > 0 and "deficit" in message_lower:
        return (f"Message uses the word 'deficit' but the customer actually has "
                f"a positive surplus of {monthly_surplus} EGP.")

    if monthly_surplus < 0 and "surplus" in message_lower and "deficit" not in message_lower:
        return (f"Message implies a surplus but the customer actually has "
                f"a deficit of {monthly_surplus} EGP.")

    return None




# Full pipeline
def generate_coach_message(customer_id: str) -> dict:
    ctx = _context(customer_id)
    prompt = build_prompt(customer_id, ctx)
    message = call_llm(prompt)

    flags = ctx["flags"]
    allowed = [c for c, _ in ctx["top"]]
    hallucinated = check_for_hallucinated_categories(message, flags, allowed)
    ignored = check_for_ignored_real_flags(message, flags)
    contradiction = check_for_surplus_deficit_contradiction(message, ctx["month"]["left_over"])

    warnings = []
    if hallucinated:
        warnings.append(f"Message mentions categories not present in the actual data: {hallucinated}")
    if ignored:
        warnings.append(
            f"Message reassures the customer everything is normal but IGNORES real "
            f"overspending flags: {ignored}"
        )
    if contradiction:
        warnings.append(contradiction)

    return {
        "customer_id": customer_id,
        "coach_message": message,
        "guardrail_warning": " | ".join(warnings) if warnings else None,
    }

#manual test
if __name__ == "__main__":
    customers = _load_customers()
    sample_id = customers.iloc[0]["customer_id"]

    print(f"Generating coach message for customer: {sample_id} (local model via Ollama)\n")

    print("Prompt sent to the model")
    print(build_prompt(sample_id))

    print("\nCoach message")
    try:
        result = generate_coach_message(sample_id)
        print(result["coach_message"])
        if result["guardrail_warning"]:
            print(f"\n[GUARDRAIL WARNING] {result['guardrail_warning']}")
    except ConnectionError as e:
        print(f"[Skipped LLM call] {e}")