"""
Explains why the Goals and Simulation agents report different "gap" numbers
for the same goal. Neither is wrong - they answer different questions:

  Simulation: needed per month  minus  what the customer ACTUALLY saves now
  Goals:      needed per month  minus  what is AVAILABLE after essential expenses

The part of the bigger gap that sits between the two is money that is available
but is not being saved today. All numbers come from the two agents' own outputs.
"""


def _sim_goal(simulation, goal_name):
    for g in simulation.get("goals", {}).get("per_goal", []):
        if g.get("goal_name") == goal_name:
            return g
    return None


def build_gap_explained(goals, simulation):
    if not goals or not simulation or "error" in goals or "error" in simulation:
        return []

    shared_note = len(goals.get("goals", [])) > 1
    result = []
    for g in goals.get("goals", []):
        name = g.get("goal_name")
        sim = _sim_goal(simulation, name)
        if sim is None:
            continue

        required = float(g["monthly_required"])
        available = float(g["disposable_income"])
        saving_now = float(sim["allocated_monthly_savings"])

        # Simulation's view
        gap_now = max(0.0, required - saving_now)
        gap_left = min(gap_now, max(0.0, float(
            g["monthly_gap"])))     # Goals' view
        # available but not saved
        closable = gap_now - gap_left

        if gap_now == 0:
            text = (f'You already save about {saving_now:,.2f} per month, '
                    f'which covers the {required:,.2f} needed for "{name}".')
        else:
            text = (f'To reach "{name}" you need {required:,.2f} per month and you currently '
                    f'save about {saving_now:,.2f}, a gap of {gap_now:,.2f}. ')
            if closable > 0:
                text += (f'About {closable:,.2f} of that gap could be closed with money you '
                         f'already have available after essential expenses ({available:,.2f} per month). ')
            if gap_left > 0:
                text += f'Even then, {gap_left:,.2f} per month would still be missing.'
            else:
                text += 'Saving what is available would be enough to close it.'
            if shared_note:
                text += ' The available amount is shared across all your goals.'

        result.append({
            "goal_name": name,
            "needed_per_month": round(required, 2),
            "saving_now_per_month": round(saving_now, 2),
            "available_after_essentials": round(available, 2),
            # = Simulation's shortfall
            "gap_at_current_saving": round(gap_now, 2),
            "closable_by_saving_available_cash": round(closable, 2),
            # = Goals' monthly_gap
            "gap_left_after_saving_available_cash": round(gap_left, 2),
            "explanation": text.strip(),
        })
    return result


def build_subscription_review(spending, simulation):
    """
    Turns the Spending Agent's subscription list into a review the customer can act on.
    It never picks what to cancel (only the customer knows what they watch): it shows what each choice
    frees up per month and how much of the monthly goal gap that covers. All numbers come from the
    two agents' own outputs.
    """
    subs = (spending or {}).get("subscriptions")
    if not subs or not subs.get("services"):
        return None

    shortfall = 0.0
    if simulation and "error" not in simulation:
        shortfall = float(simulation.get("goals", {}).get("overall", {}).get("monthly_shortfall", 0) or 0)

    def share(saves):
        return round(min(100.0, saves / shortfall * 100), 1) if shortfall > 0 else None

    overlaps = []
    for o in subs.get("overlaps", []):
        most = o["keep_only_one_saves"]["most"]
        least = o["keep_only_one_saves"]["least"]
        names = ", ".join(o["services"])
        text = (f'You pay for {len(o["services"])} {o["label"].lower()} services ({names}) for '
                f'{o["monthly_total"]:,.0f} EGP per month. Keeping just one would free up between '
                f'{least:,.0f} and {most:,.0f} EGP per month')
        if shortfall > 0:
            text += (f', which covers about {share(least):.0f}% to {share(most):.0f}% of the '
                     f'{shortfall:,.0f} EGP per month you are short for your goals')
        text += ". Which one to keep is your call: it depends on what you actually watch or listen to."
        overlaps.append({**o, "yearly_saving_range": [round(least * 12, 2), round(most * 12, 2)],
                         "share_of_goal_gap_pct": [share(least), share(most)], "explanation": text})

    if overlaps:
        summary = " ".join(o["explanation"] for o in overlaps)
    else:
        summary = (f'You pay {subs["total_monthly"]:,.0f} EGP per month for {len(subs["services"])} subscription(s) '
                   f'and none of them overlap, so there is nothing obvious to cut.')
    return {"month": subs["month"], "total_monthly": subs["total_monthly"], "services": subs["services"],
            "monthly_goal_shortfall": round(shortfall, 2), "overlaps": overlaps, "summary": summary}
