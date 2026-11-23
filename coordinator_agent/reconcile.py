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
