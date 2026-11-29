import json
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _native(o):
    """json fallback: numpy numbers become plain numbers (not strings)."""
    return o.item() if hasattr(o, "item") else str(o)


def _file(customer_id):
    if not customer_id.isalnum():  # blocks path tricks like ../
        return None
    return CACHE_DIR / f"{customer_id}.json"


def is_cached(customer_id):
    f = _file(customer_id)
    return bool(f and f.exists())


def get_cached(customer_id):
    f = _file(customer_id)
    if f and f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return None


def save_cached(customer_id, data):
    f = _file(customer_id)
    if f:
        f.write_text(json.dumps(data, default=_native), encoding="utf-8")


def get_dashboard_data(customer_id, refresh=False):
    """Cache-first dashboard. A result where any agent failed is not cached."""
    if not refresh:
        cached = get_cached(customer_id)
        if cached:
            return cached
    from orchestrator import load_dashboard  # local import avoids import cycles

    result = load_dashboard(customer_id)
    tabs = result.get("tabs", {})
    failed = any(isinstance(t, dict) and "error" in t and not t.get("no_goals") for t in tabs.values())
    if "error" not in result and not failed:
        save_cached(customer_id, result)
    return result
