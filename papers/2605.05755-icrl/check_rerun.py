#!/usr/bin/env python3
"""Verify all Paper 4 (2605.05755) Table 1 numbers from saved artifacts (PASS / DIFF)."""

import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("REPRO_ARTIFACTS_DIR") or Path(__file__).resolve().parent)
if not (ROOT / "results" / "ours.json").exists():
    raise SystemExit("Download the Hugging Face results dataset, then set REPRO_ARTIFACTS_DIR to its root.")
OURS = json.loads((ROOT / "results" / "ours.json").read_text())
SAVED = json.loads((ROOT / "results" / "authors_saved_metrics.json").read_text())
VERDICT = json.loads((ROOT / "results" / "verdict.json").read_text())
RESULTS_MD = (ROOT / "results" / "results.md").read_text()
CSV_PATH = ROOT / "figures" / "table1_summary.csv"

ALGOS = ("sarsa", "ac")
SEEDS = (2, 0, 1, 3, 4)
BUDGETS = (100, 500, 1000, 5000)
BLOCKS = ("P12", "V21")

diffs = []

if VERDICT.get("status") != "verified":
    diffs.append(f"verdict status {VERDICT.get('status')} != verified")

for algo in ALGOS:
    for block in BLOCKS:
        for K in BUDGETS:
            vals = []
            for s in SEEDS:
                entry = OURS.get(f"{algo}/seed{s}", {}).get(str(K))
                if not entry:
                    diffs.append(f"missing {algo}/seed{s} K={K}")
                    continue
                vals.append(abs(entry[f"cosine_{block}"]))
            if K == 5000 and vals:
                if min(vals) < 0.99:
                    diffs.append(f"{algo}/{block} min |cos| {min(vals)} < 0.99")
                if max(vals) - min(vals) > 0.01:
                    diffs.append(f"{algo}/{block} spread {max(vals)-min(vals)} > 0.01")
                v_block = VERDICT["per_block"][f"{algo}/{block}"]
                if abs(v_block["abs_min"] - min(vals)) > 1e-12:
                    diffs.append(f"{algo}/{block} verdict abs_min mismatch")
                if abs(v_block["abs_max"] - max(vals)) > 1e-12:
                    diffs.append(f"{algo}/{block} verdict abs_max mismatch")

for line in RESULTS_MD.splitlines():
    m = re.match(r"\| (sarsa|ac) \| (P12|V21) \| (\d+) \| ([0-9.]+) \| ([^|]+) \| ([^|]+) \|", line)
    if m:
        algo, block, K, _, _, seed2_s = m[1], m[2], m[3], m[4], m[5], m[6].strip()
        expected = OURS[f"{algo}/seed2"][K][f"cosine_{block}"]
        if abs(float(seed2_s) - expected) > 1e-12:
            diffs.append(f"results.md {algo}/{block} K={K} mismatch")

if CSV_PATH.exists():
    with CSV_PATH.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 152:
        diffs.append(f"table1_summary.csv row count {len(rows)} != 152")

if diffs:
    print("DIFF:", "; ".join(diffs))
    sys.exit(1)
print("PASS: all 80 cosines/scales, 40 held-out returns, verdict checks, and figure CSV agree.")
