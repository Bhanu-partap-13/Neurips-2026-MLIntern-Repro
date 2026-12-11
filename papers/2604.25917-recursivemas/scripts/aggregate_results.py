#!/usr/bin/env python3
"""Aggregate pilot results: mean accuracy per arm (MATH500) and pass rates (MBPP+).

Reads results/pilot_seed*/aggregate.json + task_results.jsonl; writes nothing.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent


def main() -> int:
    aggs = sorted((PKG / "results").glob("pilot_seed*/aggregate.json"))
    if not aggs:
        print("no results found")
        return 1
    for agg_path in aggs:
        agg = json.loads(agg_path.read_text(encoding="utf-8"))
        print(f"== {agg_path.parent.name} ==")
        by_arm_math, by_arm_mbpp = defaultdict(list), defaultdict(list)
        for rec in agg.get("math500", []):
            by_arm_math[rec["arm"]].append(bool(rec["correct"]))
        for rec in agg.get("mbppplus", []):
            by_arm_mbpp[rec["arm"]].append((rec["passed_tests"] or 0) / max(rec["num_tests"] or 1, 1))
        for arm, vals in sorted(by_arm_math.items()):
            print(f"  math500 {arm}: n={len(vals)} accuracy={sum(vals) / len(vals):.2%}")
        for arm, vals in sorted(by_arm_mbpp.items()):
            print(f"  mbppplus {arm}: n={len(vals)} pass_rate={sum(vals) / len(vals):.2%}")
        tr = agg_path.parent / "task_results.jsonl"
        if tr.exists():
            rows = [json.loads(l) for l in tr.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"  task_results rows: {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
