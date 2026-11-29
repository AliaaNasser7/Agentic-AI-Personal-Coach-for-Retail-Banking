from data_access import get_customer
from agent_stubs import (
    run_spending_agent,
    run_goals_agent,
    run_simulation_agent,
    run_recommendation_agent,
)
from reconcile import build_gap_explained, build_subscription_review


def load_dashboard(customer_id):
    customer = get_customer(customer_id)
    if customer is None:
        return {"error": f"No customer found with id {customer_id}"}

    spending = run_spending_agent(customer_id)
    goals = run_goals_agent(customer_id)
    simulation = run_simulation_agent(customer_id, spending, goals)
    recommendation = run_recommendation_agent(spending, goals, simulation)

    monthly = spending.get("monthly") or []
    reference = None
    if monthly:
        reference = {"month": monthly[-1]["month"], "data_through": spending.get("data_through"),
                     "is_partial": monthly[-1]["is_partial"], "months_of_history": len(monthly)}

    return {
        "customer": customer,
        "reference_month": reference,
        "tabs": {
            "spending": spending,
            "goals": goals,
            "simulation": simulation,
            "overview": recommendation,
        },
        "gap_explained": build_gap_explained(goals, simulation),
        "subscription_review": build_subscription_review(spending, simulation),
    }


if __name__ == "__main__":
    import json
    dashboard = load_dashboard("CUSTE2483D")
    print(json.dumps(dashboard, indent=2))
