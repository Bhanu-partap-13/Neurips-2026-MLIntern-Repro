#!/usr/bin/env python3
"""Evaluate MBPP+ results: pass/fail per sample via the authors' script tester.

Uses inference_utils.lcb_utils.build_mbppplus_sample_meta (prompt + test_script)
and run_mbppplus_script_tests. Reads pilot manifests and traces.jsonl only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "RecursiveMAS"))
sys.path.insert(0, str(PKG / "RecursiveMAS" / "inference"))

from inference_utils.lcb_utils import build_mbppplus_sample_meta, run_mbppplus_script_tests  # noqa: E402

TEST_TIMEOUT_S = 30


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
    mbpp_traces = [t for t in traces if t.get("dataset") == "mbppplus"]
    if arm is not None:
        mbpp_traces = [t for t in mbpp_traces if t.get("arm") == arm]
    rows = manifest["rows"]
    if len(rows) != len(mbpp_traces):
        raise RuntimeError(f"mbppplus trace count {len(mbpp_traces)} != manifest rows {len(rows)}")
    records = []
    for row, trace in zip(rows, mbpp_traces):
        meta = build_mbppplus_sample_meta(row)
        final = _final_output(trace)
        eval_sample = {
            "fn_name": meta.get("fn_name"),
            "mode": "mbppplus_script",
            "testtype": "python_script",
            "test_script": meta.get("test_script", ""),
            "num_tests": int(meta.get("num_tests") or 1),
        }
        result = run_mbppplus_script_tests(final, str(meta.get("test_script", "")), TEST_TIMEOUT_S,
                                           num_tests=eval_sample["num_tests"])
        records.append(
            {
                "task_id": str(row.get("prompt", ""))[:64],
                "dataset": "mbppplus",
                "arm": trace.get("arm"),
                "fn_name": meta.get("fn_name"),
                "num_tests": eval_sample["num_tests"],
                "passed_tests": result.get("passed_tests"),
                "all_passed": bool(result.get("all_passed")),
                "error_type": result.get("error_type"),
                "final_output": final[:2000],
            }
        )
    return records


if __name__ == "__main__":
    out = run_eval(Path(sys.argv[1]), Path(sys.argv[2]))
    for r in out:
        print(json.dumps(r, default=str))
