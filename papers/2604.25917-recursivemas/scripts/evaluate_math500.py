#!/usr/bin/env python3
"""Evaluate MATH500 results: final answer extraction + correctness.

Reads the pilot manifests and traces.jsonl, uses the authors'
answer_utils.extract_boxed_answer/normalize_answer_string, writes nothing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "RecursiveMAS"))
sys.path.insert(0, str(PKG / "RecursiveMAS" / "inference"))

from inference_utils.answer_utils import extract_boxed_answer, normalize_answer_string  # noqa: E402


def _final_output(trace: dict) -> str:
    outs = []
    for call in trace.get("stage_calls", []):
        if call.get("kind") == "text":
            for out in call.get("outputs", []):
                if out:
                    outs.append(str(out))
    return outs[-1] if outs else ""


def run_eval(manifest_path: Path, traces_path: Path, arm: str | None = None) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    traces = [json.loads(l) for l in traces_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    math_traces = [t for t in traces if t.get("dataset") == "math500"]
    if arm is not None:
        math_traces = [t for t in math_traces if t.get("arm") == arm]
    rows = manifest["rows"]
    if len(rows) != len(math_traces):
        raise RuntimeError(f"math500 trace count {len(math_traces)} != manifest rows {len(rows)}")
    records = []
    for row, trace in zip(rows, math_traces):
        final = _final_output(trace)
        pred = extract_boxed_answer(final)
        gold = extract_boxed_answer(str(row.get("answer", "")))
        correct = normalize_answer_string(gold or "") == normalize_answer_string(pred or "")
        records.append(
            {
                "task_id": (str(row.get("problem") or row.get("question") or ""))[:64],
                "dataset": "math500",
                "arm": trace.get("arm"),
                "gold": gold,
                "pred": pred,
                "correct": correct,
                "final_output": final[:2000],
                "n_stage_calls": len(trace.get("stage_calls", [])),
            }
        )
    return records


if __name__ == "__main__":
    out = run_eval(Path(sys.argv[1]), Path(sys.argv[2]))
    for r in out:
        print(json.dumps(r, default=str))
