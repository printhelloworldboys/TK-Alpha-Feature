"""Pre-compute all 101 alpha backtests and export as JSON for static site."""

import json
import sys
sys.path.insert(0, ".")

from engine import fetch_data, run_alpha
from alphas import ALPHA_CATALOG, list_alphas

print("Fetching S&P 100 data (2020-2026)...")
data = fetch_data(start="2020-01-01")

results = {}
catalog = []

for info in sorted(ALPHA_CATALOG.values(), key=lambda x: x["num"]):
    n = info["num"]
    print(f"  Computing Alpha #{n}...", end=" ", flush=True)
    try:
        result = run_alpha(info["func"], data)
        if result:
            # Serialize equity curve and drawdown
            eq = result["equity"]
            dd = result["drawdown"]
            monthly = result["monthly_returns"]

            results[str(n)] = {
                "equity": {
                    "dates": [d.strftime("%Y-%m-%d") for d in eq.index],
                    "values": [round(float(v), 4) for v in eq.values],
                },
                "drawdown": {
                    "dates": [d.strftime("%Y-%m-%d") for d in dd.index],
                    "values": [round(float(v), 4) for v in dd.values],
                },
                "monthly": {
                    "dates": [d.strftime("%Y-%m") for d in monthly.index],
                    "values": [round(float(v), 4) for v in monthly.values],
                },
                "metrics": result["metrics"],
                "top_holdings": {
                    str(k): round(float(v), 4)
                    for k, v in result["top_holdings"].items()
                },
                "bottom_holdings": {
                    str(k): round(float(v), 4)
                    for k, v in result["bottom_holdings"].items()
                },
            }
            print(f"OK (Sharpe: {result['metrics']['Sharpe Ratio']})")
        else:
            print("SKIP (no data)")
    except Exception as e:
        print(f"ERROR: {e}")

    catalog.append({
        "num": n,
        "name": info["name"],
        "category": info["category"],
        "description": info["description"],
        "formula": info["formula"],
        "has_result": str(n) in results,
    })

output = {
    "catalog": catalog,
    "results": results,
}

with open("static/data.json", "w") as f:
    json.dump(output, f)

print(f"\nDone: {len(results)}/{len(catalog)} alphas with results")
print(f"Output: static/data.json ({len(json.dumps(output)) // 1024} KB)")
