"""
simulation_agent/narration.py

Step 6: turn the computed report into natural language for the customer.

Every number is built in Python first (build_fact_sentences) - the LLM, if
used, is only ever allowed to rephrase those already-correct sentences into
a flowing paragraph, never to compute or invent a number itself. This was a
deliberate fix after an earlier free-form-generation version was tested
against real output and found to hallucinate a month count, misread a
percentage, and invent a time horizon that wasn't in the data.
"""

import os
import requests
import re

# Which local model to use for narration polishing. Configurable via env
# var so it's not hardcoded per-agent - Spending (llama3.1:8b) and Goals
# (llama3.2) currently use different models than this agent's default;
# worth the team agreeing on one model (or one env var name) before demo
# so behavior is consistent and reproducible across agents.
DEFAULT_MODEL = os.environ.get("SIMULATION_LLM_MODEL", "llama3.1:8b")
LLM_TIMEOUT = int(os.environ.get("SIMULATION_LLM_TIMEOUT", "150"))

def build_fact_sentences(report):
    sentences = []
    cf = report["cash_flow"]
    sentences.append(
        f"You're earning about {cf['avg_monthly_income']:,.0f} per month and spending about "
        f"{cf['avg_monthly_spend']:,.0f}, leaving a net of {cf['avg_monthly_net']:,.0f} per month."
    )

    bp = report["baseline_projection"]
    last = bp["projection"][-1]
    months_ahead = len(bp["projection"])
    sentences.append(
        f"Your balance is currently {bp['last_known_balance']:,.0f} as of {bp['last_known_date']}, "
        f"and at this pace it should reach about {last['projected_balance']:,.0f} by {last['date']}."
    )

    for g in report["goals"]["per_goal"]:
        months_txt = (
            f"about {g['actual_months_needed']:.0f} months"
            if g["actual_months_needed"] is not None
            else "an unclear amount of time at the current pace"
        )
        sentences.append(
            f"Your '{g['goal_name']}' goal is currently {g['status']}: at your current saving rate "
            f"it would take {months_txt}, versus the {g['planned_months']}-month plan."
        )

    overall = report["goals"]["overall"]
    if overall["status"] == "no_goals_set":
        sentences.append(
            f"You haven't set any savings goals yet. With about {cf['avg_monthly_net']:,.0f} left over "
            f"each month, you're in a good position to start one."
        )
    elif overall["status"] == "behind":
        sentences.append(
            f"Overall, you're saving {overall['avg_monthly_saved']:,.0f} per month toward your goals "
            f"but would need {overall['total_required_monthly']:,.0f} per month - "
            f"a shortfall of {overall['monthly_shortfall']:,.0f} per month."
        )
    else:
        sentences.append("Overall, you're on pace to meet your combined savings goals.")

    if report["top_scenarios"]:
        best = report["top_scenarios"][0]
        cat, pct = list(best["scenario"].items())[0] if len(best["scenario"]) == 1 else (None, None)
        if cat:
            pct_txt = f"{abs(pct) * 100:.0f}%"
            direction = "cutting" if pct < 0 else "increasing"
            sentences.append(
                f"Your best option to free up cash: {direction} {cat} spending by {pct_txt} would add "
                f"{best['monthly_gain']:,.0f} to your monthly net, reaching about "
                f"{best['projection'][-1]['projected_balance']:,.0f} in {months_ahead} months instead of "
                f"{last['projected_balance']:,.0f}."
            )
        else:
            sentences.append(
                f"Your best option to free up cash would add {best['monthly_gain']:,.0f} to your monthly net, "
                f"reaching about {best['projection'][-1]['projected_balance']:,.0f} in {months_ahead} months "
                f"instead of {last['projected_balance']:,.0f}."
            )

    flexible = report["top_products"]["flexible"]
    locked = report["top_products"]["locked"]
    if flexible:
        best_flex = flexible[0]
        sentences.append(
            f"For easy-access savings, the best option found is {best_flex['contribution_type']} contributions "
            f"of {best_flex['contribution_amount']:,.0f} into the {best_flex['product']}, earning about "
            f"{best_flex['interest_earned']:,.0f} in interest over {best_flex['months_simulated']} months, "
            f"with no lock-in period."
        )
    if locked:
        best_locked = locked[0]
        sentences.append(
            f"For a higher return with funds locked away, {best_locked['contribution_type']} contributions "
            f"of {best_locked['contribution_amount']:,.0f} into the {best_locked['product']} would earn about "
            f"{best_locked['interest_earned']:,.0f} in interest over {best_locked['months_simulated']} months."
        )

    return sentences


_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _numbers_in(text):
    """Numbers in the text, ignoring commas and YYYY-MM-DD dates."""
    text = _ISO_DATE.sub(" ", text)
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def check_llm_numbers(facts_text, llm_text):
    """None if the LLM text uses exactly the numbers in the facts, else a short reason."""
    if "[" in llm_text or "]" in llm_text:
        return "placeholder text found"
    allowed = _numbers_in(facts_text)
    used = _numbers_in(llm_text)
    invented = used - allowed
    missing = allowed - used
    if invented:
        return f"new numbers appeared: {sorted(invented)}"
    if missing:
        return f"numbers dropped: {sorted(missing)}"
    return None


def narrate_report(report, model=DEFAULT_MODEL, host="http://localhost:11434", use_llm_polish=True):
    """
    Builds the guaranteed-correct fact sentences first. Optionally asks the LLM to
    smooth them into a paragraph, then CHECKS that the LLM used exactly the same
    numbers. If the LLM is slow, unreachable, or changed a number, the fact
    sentences are returned instead - always correct, just less fluid.
    """
    facts = build_fact_sentences(report)
    fallback = " ".join(facts)

    if not use_llm_polish:
        return fallback

    facts_block = "\n".join(f"- {s}" for s in facts)
    prompt = f"""You are a retail banking assistant. Below are factual sentences that are
ALREADY CORRECT and already contain every number the customer needs to see.

Your ONLY job is to combine them into one warm, flowing paragraph (3-5 sentences).

STRICT RULES:
- Do NOT change, round, recalculate, or rephrase any number, percentage, date, or month count.
- Every digit that appears below must appear identically in your output.
- Keep every date exactly as written (YYYY-MM-DD).
- You may only change connecting words, sentence order, and tone.
- Do not add any number, fact, or claim that is not already listed below.
- Do not add a greeting, a sign-off, or any [placeholder].

FACTS:
{facts_block}

Write the paragraph now:"""

    try:
        response = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt,
                  "stream": False, "options": {"temperature": 0.2}},
            timeout=LLM_TIMEOUT,
        )
        response.raise_for_status()
        polished = response.json()["response"].strip()
    except Exception as e:
        print(
            f"[Simulation narration] LLM polish skipped, using fact sentences: {e}")
        return fallback

    problem = check_llm_numbers(fallback, polished)
    if problem:
        print(
            f"[Simulation narration] LLM text rejected ({problem}), using fact sentences")
        return fallback
    return polished
