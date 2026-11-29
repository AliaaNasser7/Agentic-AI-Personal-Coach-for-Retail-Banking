import os
import re
import pandas as pd

# One source of truth for turning a description into a category (see data_prep.py).
from data_prep import categorize_description

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _data_file(name):
    """spending_agent/output/<name> if it exists, otherwise <project root>/output/<name>."""
    local = os.path.join(_BASE_DIR, "output", name)
    if os.path.exists(local):
        return local
    return os.path.join(os.path.dirname(_BASE_DIR), "output", name)


TRANSACTIONS_PATH = _data_file("transactions.csv")
CUSTOMERS_PATH = _data_file("customers.csv")


class SpendingAgentError(Exception):
    """Raised for any Spending Agent data/lookup problem (missing customer,
    missing files, etc.) so the Coordinator can catch one clear exception
    type instead of guessing which built-in error might come out."""
    pass

_TX_CACHE = {}


def _load_transactions():
    if not os.path.exists(TRANSACTIONS_PATH):
        raise SpendingAgentError(
            f"transactions.csv not found at {TRANSACTIONS_PATH}. "
            f"Make sure it's in the same folder as this script, or re-run generate_all_data.py."
        )
    key = (TRANSACTIONS_PATH, os.path.getmtime(TRANSACTIONS_PATH))
    if _TX_CACHE.get("key") == key:
        return _TX_CACHE["df"]
    try:
        df = pd.read_csv(TRANSACTIONS_PATH, parse_dates=["date"])
    except Exception as e:
        raise SpendingAgentError(f"Failed to read transactions.csv: {e}")

    required_cols = {"customer_id", "date", "amount", "direction"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SpendingAgentError(f"transactions.csv is missing expected columns: {missing}")

    # The agent works out the category itself from the description. A "category" column,
    # if the file still has one, is ignored.
    if "description" not in df.columns:
        if "category" not in df.columns:
            raise SpendingAgentError("transactions.csv needs a 'description' column to work out categories.")
    else:
        df["category"] = [categorize_description(d, r) for d, r in zip(df["description"], df["direction"])]
    _TX_CACHE.update(key=key, df=df)
    return df


def _load_customers():
    if not os.path.exists(CUSTOMERS_PATH):
        raise SpendingAgentError(
            f"customers.csv not found at {CUSTOMERS_PATH}. "
            f"Make sure it's in the same folder as this script, or re-run generate_all_data.py."
        )
    try:
        return pd.read_csv(CUSTOMERS_PATH)
    except Exception as e:
        raise SpendingAgentError(f"Failed to read customers.csv: {e}")


#get customer transactions
def get_customer_transactions(customer_id: str, months: int = None) -> pd.DataFrame:
    #Returns all transactions for a given customer, optionally limited to the last N months.
    if not customer_id or not isinstance(customer_id, str):
        raise SpendingAgentError(f"customer_id must be a non-empty string, got: {customer_id!r}")
    df = _load_transactions()
    cust_txns = df[df["customer_id"] == customer_id].sort_values("date")

    if cust_txns.empty:
        raise SpendingAgentError(
            f"No transactions found for customer_id='{customer_id}'. "
            f"Check the ID is correct and exists in transactions.csv."
        )
    if months:
        cutoff = cust_txns["date"].max() - pd.DateOffset(months=months)
        cust_txns = cust_txns[cust_txns["date"] > cutoff]

    return cust_txns.reset_index(drop=True)


#calculate monthly surplus
def calculate_monthly_surplus(customer_id: str) -> dict:
    #Calculates average monthly income, average monthly spending,and the resulting surplus (or deficit) for a customer.
    txns = get_customer_transactions(customer_id)
    txns["month"] = txns["date"].dt.to_period("M")

    monthly = txns.groupby(["month", "direction"])["amount"].sum().unstack(fill_value=0)

    monthly_income = monthly.get("credit", pd.Series(dtype=float)).mean()
    monthly_spending = monthly.get("debit", pd.Series(dtype=float)).mean()
    surplus = round(float(monthly_income - monthly_spending), 2)

    return {
        "customer_id": customer_id,
        "avg_monthly_income": round(float(monthly_income), 2),
        "avg_monthly_spending": round(float(monthly_spending), 2),
        "monthly_surplus": surplus,
        "months_analyzed": int(len(monthly)),
    }


# detect overspending categories
def detect_overspending_categories(customer_id: str, threshold_pct: float = 30.0,scope: str = "any_month") -> list:
    """
    Detects categories where a customer's spending in a given month is
    significantly higher (threshold_pct) than their own average for that
    category across the OTHER months
    scope:
    "any_month"    -> checks every month in history and flags each month/category combo that stands out (default;
    catches an unusual spike wherever it happened).
    "latest_month" -> only checks the most recent month vs the rest(useful for a "what happened this month" view).
    Returns a list of dicts, one per flagged month/category combo,
    sorted by how far above baseline it is.
    """
    txns = get_customer_transactions(customer_id)
    txns = txns[txns["direction"] == "debit"]
    txns["month"] = txns["date"].dt.to_period("M")

    by_month_cat = txns.groupby(["month", "category"])["amount"].sum().unstack(fill_value=0)

    if len(by_month_cat) < 2:
        return []  # not enough history to compare

    months_to_check = [by_month_cat.index.max()] if scope == "latest_month" else list(by_month_cat.index)

    flagged = []
    for month in months_to_check:
        other_months = by_month_cat.drop(index=month)
        for category in by_month_cat.columns:
            month_amt = by_month_cat.loc[month, category]
            avg_other = other_months[category].mean()

            if avg_other == 0:
                continue

            pct_change = ((month_amt - avg_other) / avg_other) * 100
            if pct_change >= threshold_pct:
                flagged.append({
                    "month": str(month),
                    "category": category,
                    "month_amount": round(float(month_amt), 2),
                    "avg_other_months": round(float(avg_other), 2),
                    "vs_avg_pct": round(float(pct_change), 1),
                })

    return sorted(flagged, key=lambda x: x["vs_avg_pct"], reverse=True)


# ---------------------------------------------------------------------------
# Actual numbers for each month (no averaging)
# ---------------------------------------------------------------------------
# Definitions (shown to the customer in the dashboard):
#   income      = all credits in the month (salary + other income)
#   spending    = all debits EXCEPT transfers to the customer's own savings
#   saved       = transfers to the customer's own savings in the month
#   left_over   = income - spending - saved   (money that stayed in the current account)
# The data is a snapshot. Its last month (October, last transaction on the 28th) is treated as a
# complete month, so numbers are never labelled "so far". Set to False to flag it as partial.
TREAT_LAST_MONTH_AS_COMPLETE = True

_MONTH_NAMES = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _month_rows(customer_id: str) -> pd.DataFrame:
    txns = get_customer_transactions(customer_id).copy()
    txns["month"] = txns["date"].dt.to_period("M")
    return txns


def _dataset_end_date():
    """Last date in the whole file: a month that ends after it is incomplete ("so far")."""
    return _load_transactions()["date"].max()


def _summarize_month(month_df: pd.DataFrame, month: pd.Period, data_end) -> dict:
    credits = month_df[month_df["direction"] == "credit"]
    debits = month_df[month_df["direction"] == "debit"]
    saved_mask = debits["category"] == "Savings Transfer"
    income = float(credits["amount"].sum())
    spending = float(debits.loc[~saved_mask, "amount"].sum())
    saved = float(debits.loc[saved_mask, "amount"].sum())
    by_cat = (debits.loc[~saved_mask].groupby("category")["amount"].sum()
              .sort_values(ascending=False).round(2))
    last_day = month.end_time.normalize()
    return {
        "month": str(month),
        "income": round(income, 2),
        "spending": round(spending, 2),
        "saved": round(saved, 2),
        "left_over": round(income - spending - saved, 2),
        "by_category": {k: float(v) for k, v in by_cat.items()},
        "transactions": int(len(month_df)),
        "is_partial": bool(data_end < last_day) and not (
            TREAT_LAST_MONTH_AS_COMPLETE and month == data_end.to_period("M")),
        "data_through": str(min(data_end, last_day).date()),
    }


def get_monthly_breakdown(customer_id: str) -> list:
    """The real numbers for every month the customer has, oldest first."""
    txns = _month_rows(customer_id)
    end = _dataset_end_date()
    return [_summarize_month(g, m, end) for m, g in txns.groupby("month")]


def resolve_month(customer_id: str, text) -> str:
    """'2026-10', 'October', 'oct' or 'last month' -> '2026-10' (a month the customer has data for)."""
    months = [m["month"] for m in get_monthly_breakdown(customer_id)]
    t = str(text).strip().lower()
    if t in months:
        return t
    if t in ("latest", "this month", "current", "last month"):
        return months[-1] if t != "last month" or len(months) < 2 else months[-2]
    m = re.search(r"(20\d\d)[-/](\d{1,2})", t)
    if m:
        cand = f"{m.group(1)}-{int(m.group(2)):02d}"
        if cand in months:
            return cand
    for name, num in _MONTH_NAMES.items():
        if t.startswith(name) or re.search(rf"\b{name}", t):
            matches = [x for x in months if x.endswith(f"-{num:02d}")]
            if matches:
                return matches[-1]
    raise SpendingAgentError(f"No data for month {text!r}. Available months: {months[0]} to {months[-1]}.")


def get_month_summary(customer_id: str, month) -> dict:
    """One month's actual numbers, compared with the customer's earlier full months."""
    key = resolve_month(customer_id, month)
    rows = get_monthly_breakdown(customer_id)
    this = next(r for r in rows if r["month"] == key)
    earlier = [r for r in rows if r["month"] < key and not r["is_partial"]]
    compare = None
    if earlier:
        cats = set(this["by_category"]) | {c for r in earlier for c in r["by_category"]}
        compare = {
            "earlier_months_used": len(earlier),
            "avg_spending": round(sum(r["spending"] for r in earlier) / len(earlier), 2),
            "by_category": {
                c: {
                    "this_month": this["by_category"].get(c, 0.0),
                    "usual": round(sum(r["by_category"].get(c, 0.0) for r in earlier) / len(earlier), 2),
                } for c in sorted(cats)
            },
        }
    return {"customer_id": customer_id, **this, "compared_with_earlier_months": compare}


# ---------------------------------------------------------------------------
# Subscriptions: what the customer pays for every month, and where services overlap
# ---------------------------------------------------------------------------
# type -> (label shown to the customer, words that identify the service)
SUBSCRIPTION_TYPES = {
    "video": ("Video streaming", ["shahid", "netflix", "watch it", "osn"]),
    "music": ("Music streaming", ["anghami", "spotify"]),
    "video_music": ("Video + music", ["youtube premium"]),
    "fitness": ("Gym", ["gym"]),
}
# Types where having two or more services means paying twice for much the same thing.
OVERLAP_TYPES = ["video", "music"]


def _service_type(name: str) -> str:
    low = name.lower()
    for stype, (_, words) in SUBSCRIPTION_TYPES.items():
        if any(w in low for w in words):
            return stype
    return "other"


def detect_subscriptions(customer_id: str, month=None) -> dict:
    """
    The services this customer is charged for in a month (default: the latest), with the monthly cost of
    each and the groups where they pay for 2+ similar services. It never decides which one to cancel:
    that depends on what the customer actually uses. It only shows what each choice would free up.
    """
    key = resolve_month(customer_id, month or "this month")
    txns = _month_rows(customer_id)
    subs = txns[(txns["category"] == "Subscriptions") & (txns["direction"] == "debit")].copy()
    subs["service"] = subs["merchant"] if "merchant" in subs.columns else subs["description"]
    subs["service"] = subs["service"].fillna(subs["description"]).astype(str)

    this_month = subs[subs["month"].astype(str) == key]
    services = []
    for name, g in this_month.groupby("service"):
        stype = _service_type(name)
        services.append({
            "service": name,
            "type": stype,
            "type_label": SUBSCRIPTION_TYPES.get(stype, ("Other subscription", []))[0],
            "monthly_cost": round(float(g["amount"].sum()), 2),
            "months_charged": int(subs[subs["service"] == name]["month"].nunique()),
        })
    services.sort(key=lambda s: s["monthly_cost"], reverse=True)

    overlaps = []
    has_youtube = any(s["type"] == "video_music" for s in services)
    for stype in OVERLAP_TYPES:
        group = [s for s in services if s["type"] == stype]
        if len(group) < 2:
            continue
        total = round(sum(s["monthly_cost"] for s in group), 2)
        costs = [s["monthly_cost"] for s in group]
        overlaps.append({
            "type": stype,
            "label": SUBSCRIPTION_TYPES[stype][0],
            "services": [s["service"] for s in group],
            "monthly_total": total,
            "drop_one_saves": [{"service": s["service"], "saves_per_month": s["monthly_cost"]} for s in group],
            "keep_only_one_saves": {"least": round(total - max(costs), 2), "most": round(total - min(costs), 2)},
            "note": ("YouTube Premium also covers this." if has_youtube else None),
        })
    return {
        "customer_id": customer_id,
        "month": key,
        "total_monthly": round(sum(s["monthly_cost"] for s in services), 2),
        "services": services,
        "overlaps": overlaps,
        "has_overlap": bool(overlaps),
    }


#categorize_transaction_description
def categorize_transaction_description(description: str) -> str:
    """Classifies one raw description (rules in data_prep.py). "Uncategorized" if nothing matches:
    safer to say "unknown" than to guess in a banking context."""
    if not description or not isinstance(description, str):
        return "Uncategorized"
    return categorize_description(description, "debit")


#analyze_customer (unified interface for the Coordinator)
def analyze_customer(customer_id: str, threshold_pct: float = 30.0) -> dict:
    """
    Single entry point the Coordinator agent can call to get the FULL
    spending analysis for a customer in one call.
    Returns a dict ready to be merged into the shared state, or raises
    SpendingAgentError with a clear message if anything goes wrong,
    the Coordinator should catch SpendingAgentError specifically.
    """
    surplus_data = calculate_monthly_surplus(customer_id)
    overspending = detect_overspending_categories(customer_id, threshold_pct=threshold_pct)

    return {
        "customer_id": customer_id,
        "avg_monthly_income": surplus_data["avg_monthly_income"],
        "avg_monthly_spending": surplus_data["avg_monthly_spending"],
        "monthly_surplus": surplus_data["monthly_surplus"],
        "months_analyzed": surplus_data["months_analyzed"],
        "overspending_categories": overspending,
        "monthly": get_monthly_breakdown(customer_id),
        "subscriptions": detect_subscriptions(customer_id),
        "data_through": str(_dataset_end_date().date()),
        "analyzed_by": "Spending Agent",
    }


# Quick manual test
if __name__ == "__main__":
    customers = _load_customers()
    sample_id = customers.iloc[0]["customer_id"]
    print(f"Testing Spending Agent tools on customer: {sample_id}\n")

    print("get_customer_transactions (last 2 months preview):")
    print(get_customer_transactions(sample_id, months=2).head(5).to_string(index=False))

    print("\ncalculate_monthly_surplus:")
    print(calculate_monthly_surplus(sample_id))

    print("\ndetect_overspending_categories:")
    result = detect_overspending_categories(sample_id)
    if result:
        for r in result:
            print(" -", r)
    else:
        print(" No overspending categories flagged for this customer.")
    print("\n categorize_transaction_description (spot checks):")
    for desc in ["MCDONALDS #482", "ACH DEBIT - RENT PAYMENT", "UBER *TRIP 213", "SOME RANDOM TEXT"]:
        print(f"  '{desc}' -> {categorize_transaction_description(desc)}")

    print("\n analyze_customer (unified Coordinator-ready output):")
    print(analyze_customer(sample_id))

    print("\n Error handling check (invalid customer_id):")
    try:
        get_customer_transactions("THIS_ID_DOES_NOT_EXIST")
    except SpendingAgentError as e:
        print(f"  Caught expected SpendingAgentError: {e}")