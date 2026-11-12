"""Write the catalog-to-fallback parameter-contract matrix (pure; no body, planner, model or network).
Usage: python tools/fallback/param_contract_matrix.py [out.json]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crossbot.fallback.contract import catalog_matrix

out = sys.argv[1] if len(sys.argv) > 1 else "docs/evidence/fallback_20261112/param_contract_matrix.json"
m = catalog_matrix()
with open(out, "w") as f:
    json.dump(m, f, indent=1, sort_keys=True)
    f.write("\n")
for r in m["rows"]:
    print(f"{r['robot']:15s} {r['source']:28s} {r['skill']:17s} {r['outcome']:9s} {r.get('reason') or r.get('declined_if_adapter_lacks') or ''}"[:200])
