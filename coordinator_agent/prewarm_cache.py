"""
Builds the dashboard cache for every customer BEFORE the presentation, so each customer opens instantly.

Run from the coordinator_agent folder, with Ollama running:
    python prewarm_cache.py            # only customers that are not cached yet
    python prewarm_cache.py --refresh  # rebuild everyone (use after any change to the code or the data)
    python prewarm_cache.py CUSTDEMO01 CUSTDEMO07   # only these customers
"""
import sys
import time

from dash_cache import get_dashboard_data, is_cached
from data_access import load_customers


def main(argv):
    refresh = "--refresh" in argv
    wanted = [a for a in argv if not a.startswith("--")]
    ids = wanted or list(load_customers()["customer_id"])
    problems = []
    for cid in ids:
        if is_cached(cid) and not refresh:
            print(f"[skip] {cid} already cached")
            continue
        start = time.time()
        result = get_dashboard_data(cid, refresh=True)
        ok = is_cached(cid)
        print(f"[{'ok' if ok else 'NOT CACHED'}] {cid} in {time.time() - start:.1f}s")
        if not ok:
            problems.append(cid)
    print(f"\nDone. {len(ids) - len(problems)} cached" + (f", problems: {problems}" if problems else "."))


if __name__ == "__main__":
    main(sys.argv[1:])
