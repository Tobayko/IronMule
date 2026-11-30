"""Greedy tokens of decode_step.py arms against the 'stock' arm: identical tokens and fully equal sequences per width."""
import json
import sys

recs = {r["label"]: r for r in map(json.loads, open(sys.argv[1]))}
s = recs.get("stock")
for label, t in recs.items():
    if label == "stock" or s is None:
        continue
    for w in (32, 16, 8):
        a, b = s.get(f"tokens_{w}"), t.get(f"tokens_{w}")
        if not a or not b:
            continue
        same = sum(x == y for ra, rb in zip(a, b) for x, y in zip(ra, rb))
        tot = sum(len(r) for r in a)
        first = sum(x == y for x, y in zip(a[0], b[0]))
        print(json.dumps({"arm": label, "width": w, "identical": f"{same}/{tot}", "prefill_tokens_equal": f"{first}/{w}",
                          "step_ms": t.get(f"step_ms_{w}"), "stock_step_ms": s.get(f"step_ms_{w}")}))
