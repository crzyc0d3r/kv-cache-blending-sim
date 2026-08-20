"""Run every cache policy against every workload and report the results.

Metrics per (workload, policy):

- prefill tokens      — tokens whose KV entries had to be computed
- reuse rate          — share of prompt tokens served from cache
- TTFT proxy          — mean prefill tokens per request, normalized to
                        full recompute = 1.00 (prefill latency scales
                        with tokens prefilled)

Usage:
    python simulate.py            # table on stdout
    python simulate.py --json     # machine-readable results
"""

from __future__ import annotations

import json
import sys

from policies import make_policies
from workload import WORKLOADS


def run() -> list[dict]:
    results = []
    for wname, factory in WORKLOADS.items():
        requests = factory()
        total = sum(r.total_tokens for r in requests)
        baseline_mean = total / len(requests)
        for policy in make_policies():
            prefill = sum(policy.prefill_tokens(r) for r in requests)
            results.append({
                "workload": wname,
                "policy": policy.name,
                "requests": len(requests),
                "prompt_tokens": total,
                "prefill_tokens": prefill,
                "reuse_rate": round(1 - prefill / total, 3),
                "ttft_proxy": round((prefill / len(requests)) / baseline_mean, 3),
            })
    return results


def print_table(results: list[dict]) -> None:
    cols = ["workload", "policy", "prompt_tokens", "prefill_tokens",
            "reuse_rate", "ttft_proxy"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in results)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    last_w = None
    for r in results:
        if last_w and r["workload"] != last_w:
            print()
        last_w = r["workload"]
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print(
        "\nreuse_rate = share of prompt tokens served from cache "
        "(higher is better)\nttft_proxy = mean prefill per request vs full "
        "recompute (lower is better)"
    )


if __name__ == "__main__":
    res = run()
    if "--json" in sys.argv:
        print(json.dumps(res, indent=2))
    else:
        print_table(res)
