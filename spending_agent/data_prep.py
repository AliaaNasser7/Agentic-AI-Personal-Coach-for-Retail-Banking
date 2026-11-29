"""
Turns raw bank-style transactions (description only) into transactions with a category.

The raw file does not need a category column: the category is derived from the
transaction description. If the raw file still has one, it is ignored and only used
to report how often the derived category agrees with it.

Rules first (fast, exact, explainable). An optional local-LLM fallback can classify
descriptions the rules do not know; it must answer with one of the known categories,
otherwise the transaction stays "Uncategorized".
"""
import re
from pathlib import Path

import pandas as pd
import requests

# Order matters: the first matching category wins.
KEYWORDS = {
    "Salary": ["salary", "payroll"],
    "Cash Withdrawal": ["atm withdrawal", "cash withdrawal"],
    "Savings Transfer": ["savings"],
    "Rent/Installment": ["rent", "installment", "mortgage"],
    "Education": ["school fees", "tuition", "university", "nursery", "online course"],
    "Utilities": ["fawry", "electricity bill", "water bill", "gas bill", "internet bill", "mobile bill"],
    "Groceries": ["carrefour", "spinneys", "seoudi", "kazyon", "hyper one", "metro market", "supermarket", "grocery"],
    "Transportation": ["uber", "careem", "indrive", "swvl", "misr petroleum", "wataniya", "cairo metro", "petrol", "parking"],
    "Dining/Restaurants": ["talabat", "elmenus", "mcdonald", "hardee", "kfc", "starbucks", "cilantro", "koshary", "zooba", "restaurant", "cafe", "pizza"],
    "Entertainment": ["vox cinemas", "cinema", "tazkarti", "playstation", "concert", "bowling"],
    "Subscriptions": ["shahid", "netflix", "watch it", "anghami", "spotify", "youtube premium", "osn", "gym", "membership", "subscription"],
    "Shopping": ["noon", "amazon", "jumia", "zara", "defacto", "lc waikiki", "ikea"],
    "Healthcare": ["pharmacy", "el ezaby", "seif", "al mokhtabar", "alfa lab", "vezeeta", "clinic", "hospital"],
}
CATEGORIES = list(KEYWORDS)
_PATTERNS = {c: re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + ")") for c, words in KEYWORDS.items()}


def categorize_description(description, direction="debit"):
    text = re.sub(r"[^a-z0-9. ]+", " ", str(description).lower())
    for category, pattern in _PATTERNS.items():
        if pattern.search(text):
            return category
    return "Other Income" if direction == "credit" else "Uncategorized"


def llm_category(description, model="llama3.2", host="http://localhost:11434"):
    prompt = (f"Classify this bank transaction description into exactly one of: {', '.join(CATEGORIES)}.\n"
              f"Description: {description}\nAnswer with the category name only.")
    try:
        r = requests.post(f"{host}/api/generate", timeout=30,
                          json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}})
        r.raise_for_status()
        answer = r.json()["response"].strip().lower()
    except Exception:
        return "Uncategorized"
    return next((c for c in CATEGORIES if c.lower() == answer), "Uncategorized")


def ensure_categorized(raw_path, out_path, use_llm=False):
    """Writes out_path (raw file plus a derived category column) if it is missing or older than raw_path."""
    raw_path, out_path = Path(raw_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_mtime >= raw_path.stat().st_mtime:
        return out_path
    df = pd.read_csv(raw_path)
    mapping = {}
    for desc, direction in df[["description", "direction"]].drop_duplicates().itertuples(index=False):
        category = categorize_description(desc, direction)
        if category == "Uncategorized" and use_llm:
            category = llm_category(desc)
        mapping[(desc, direction)] = category
    derived = pd.Series([mapping[k] for k in zip(df["description"], df["direction"])], index=df.index)
    msg = f"[DATA] categorized {len(df):,} transactions from their descriptions; {(derived == 'Uncategorized').sum()} unknown"
    if "category" in df.columns:
        msg += f"; matches the original labels on {(derived == df['category']).mean():.1%}"
    print(msg)
    df["category"] = derived
    df.to_csv(out_path, index=False)
    return out_path
