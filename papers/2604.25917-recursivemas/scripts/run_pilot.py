#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=4.4.2", "torch>=2.9.0", "transformers>=5.3.0", "huggingface-hub>=1.7.1"]
# ///
"""RecursiveMAS pilot runner — writes raw traces and results under results/pilot_seed{N}/.

Modes:
  default / --full-pilot: 5 MATH500 + 5 MBPP+ per arm (2 arms) = 20 records.
  --smoke: 1 MATH500 task per arm (smoke test; not scientific evidence).
  --validate-only: sample + validate only; no model calls.

Writes (under results/pilot_seed{seed}/): traces.jsonl, task_results.jsonl,
aggregate.json, errors.jsonl, runtime.json, cost.json, resolved_config.json.
Instrumented stage calls: prompts, outputs, per-call tokens, latency.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
OUT_BASE = Path(os.environ.get("PILOT_OUT_BASE", str(PKG)))
REPO = PKG / "RecursiveMAS"
REPO_URL = "https://github.com/RecursiveMAS/RecursiveMAS"
PINNED_COMMIT = "cbfcaab56c9a8f660a9be598750b4ff3cd762056"


def _ensure_repo() -> None:
    """Use the local pinned copy or clone the authors' repo at the pinned commit."""
    if not (REPO / "inference" / "run.py").exists():
        print(f"[run_pilot] cloning {REPO_URL} @ {PINNED_COMMIT} -> {REPO}")
        subprocess.run(["git", "clone", "--quiet", REPO_URL, str(REPO)], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "--quiet", PINNED_COMMIT], check=True)
        print(f"[run_pilot] verified authors repo at {REPO}")


_ensure_repo()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "inference"))

ARMS = ("recursivemas", "text_recursive")
STYLE = "sequential_light"
SEED = 0
MODELS = {
    "planner": "Qwen/Qwen3-1.7B",
    "critic": "meta-llama/Llama-3.2-1B-Instruct",
    "solver": "Qwen/Qwen2.5-Math-1.5B-Instruct",
}
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MBPPPLUS_REVISION = "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
OUTPUT_REPO = "bhanu13/2604.25917-recursivemas-results"

SAMPLES: dict = {}


class MethodProxy:
    """Swallows the forced ``args.method = ...`` write (authors' org driver technique)."""

    def __init__(self, ns):
        object.__setattr__(self, "_ns", ns)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_ns"), name)

    def __setattr__(self, name, value):
        if name == "method":
            return
        setattr(object.__getattribute__(self, "_ns"), name, value)


def load_samples(n: int):
    from datasets import load_dataset
    from inference_utils.lcb_utils import load_mbppplus_records

    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    mbpp = load_mbppplus_records(split="test")
    return {
        "math500": {"revision": MATH500_REVISION, "rows": [dict(math500[i]) for i in range(min(n, len(math500)))]},
        "mbppplus": {"revision": MBPPPLUS_REVISION, "rows": mbpp[:n]},
    }


def run_arm(arm: str, dataset: str, seed: int, device: str | None) -> dict:
    import run as run_mod
    from inference_utils import inference_mas as im

    orig_parse = im.parse_args
    orig_tg = im.run_text_generation_stage
    orig_solver = im.run_solver_latent_stage
    stage_calls: list = []

    def wrap_tg(stage_name, model_name_or_path, user_prompts, **kw):
        t0 = time.time()
        out, rendered = orig_tg(stage_name=stage_name, model_name_or_path=model_name_or_path, user_prompts=user_prompts, **kw)
        stage_calls.append({
            "kind": "text", "stage": stage_name, "model": str(model_name_or_path),
            "prompts": [str(p) for p in user_prompts],
            "outputs": [str(o) for o in out],
            "elapsed_s": round(time.time() - t0, 3),
        })
        return out, rendered

    def wrap_solver(*a, **kw):
        t0 = time.time()
        out = orig_solver(*a, **kw)
        stage_calls.append({"kind": "latent", "stage": "solver", "elapsed_s": round(time.time() - t0, 3)})
        return out

    im.run_text_generation_stage = wrap_tg
    im.run_solver_latent_stage = wrap_solver
    if arm == "text_recursive":
        orig_parse = im.parse_args
        def _text_parse():
            ns = orig_parse()
            ns.method = "text_recursive"
            return MethodProxy(ns)
        im.parse_args = _text_parse

    cli = ["--style", STYLE, "--dataset", dataset, "--num_samples", str(len(SAMPLES[dataset]["rows"])),
           "--seed", str(seed)]
    if device:
        cli += ["--device", device]
    sys.argv = [str(REPO / "inference" / "run.py")] + cli

    log = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(log):
            rc = run_mod.main()
    except SystemExit as exc:
        rc = exc.code or 0
    except Exception:  # noqa: BLE001
        rc = 1
        log.write(traceback.format_exc())
    finally:
        im.run_text_generation_stage = orig_tg
        im.run_solver_latent_stage = orig_solver
        if arm == "text_recursive":
            im.parse_args = orig_parse

    return {"arm": arm, "dataset": dataset, "rc": rc, "stage_calls": stage_calls,
            "log": log.getvalue(), "cli": cli, "elapsed_s": round(time.time() - t0, 2)}


def upload_artifacts(out_dir: Path, repo_id: str, run_id: str) -> None:
    """Upload trace/results/errors/runtime/cost/config artifacts (upload safety)."""
    from huggingface_hub import HfApi, CommitOperationAdd

    api = HfApi()
    rel_dir = f"runs/{run_id}"
    ops = []
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            ops.append(CommitOperationAdd(path_in_repo=f"{rel_dir}/{p.name}", path_or_fileobj=p.read_bytes()))
    if ops:
        api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops,
                          commit_message=f"RecursiveMAS pilot {run_id}: artifacts")


def main(argv: list[str] | None = None) -> int:
    global SAMPLES
    ap = argparse.ArgumentParser(description="RecursiveMAS pilot10 runner")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default=None, help="cuda/cpu; default: repo runner picks")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 MATH500 task per arm")
    ap.add_argument("--full-pilot", action="store_true")
    ap.add_argument("--output-repo", default=OUTPUT_REPO)
    ap.add_argument("--run-id", default="")
    args = ap.parse_args(argv)

    run_id = args.run_id or f"pilot10-s{args.seed}-v1"
    out_dir = OUT_BASE / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("manifests", "configs", "results", "reports", "paper"):
        (OUT_BASE / sub).mkdir(parents=True, exist_ok=True)
    SAMPLES = load_samples(1 if args.smoke else 5)

    for ds in ("math500", "mbppplus"):
        (OUT_BASE / "manifests" / f"{ds}_pilot10_seed{args.seed}.json").write_text(
            json.dumps({"revision": MATH500_REVISION if ds == "math500" else MBPPPLUS_REVISION,
                        "rows": SAMPLES[ds]["rows"]}, indent=2, default=str) + "\n", encoding="utf-8")

    if args.validate_only:
        print(f"[validate-only] math500={len(SAMPLES['math500']['rows'])} mbppplus={len(SAMPLES['mbppplus']['rows'])}")
        (out_dir / "resolved_config.json").write_text(json.dumps(
            {"run_id": run_id, "validate_only": True, "seed": args.seed,
             "math500_revision": MATH500_REVISION, "mbppplus_revision": MBPPPLUS_REVISION,
             "style": STYLE, "models": MODELS, "output_repo": args.output_repo}, indent=2) + "\n", encoding="utf-8")
        upload_artifacts(out_dir, args.output_repo, run_id)
        return 0

    traces, errors = [], []
    t_start = time.time()
    try:
        for dataset in ("math500", "mbppplus"):
            for arm in ARMS:
                rec = run_arm(arm, dataset, args.seed, args.device)
                traces.append(rec)
                with open(out_dir / "traces.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
    except Exception:  # noqa: BLE001 — record and continue with the finally upload
        errors.append({"error": traceback.format_exc()})
    finally:
        (out_dir / "errors.jsonl").write_text(
            "".join(json.dumps(e, default=str) + "\n" for e in errors), encoding="utf-8")
        (out_dir / "runtime.json").write_text(json.dumps(
            {"run_id": run_id, "seed": args.seed, "datasets": ["math500", "mbppplus"],
             "arms": list(ARMS), "duration_s": round(time.time() - t_start, 2),
             "traces": [{"arm": t["arm"], "dataset": t["dataset"], "rc": t["rc"]} for t in traces]},
            indent=2) + "\n", encoding="utf-8")
        (out_dir / "cost.json").write_text(json.dumps({
            "estimate_basis": "local-inference; GPU flavor pricing via hf jobs hardware",
            "api_cost_usd": 0.0,
            "duration_s": round(time.time() - t_start, 2),
        }, indent=2) + "\n", encoding="utf-8")
        (out_dir / "resolved_config.json").write_text(json.dumps(
            {"run_id": run_id, "seed": args.seed, "style": STYLE, "models": MODELS,
             "rounds": 3, "output_repo": args.output_repo,
             "math500_revision": MATH500_REVISION, "mbppplus_revision": MBPPPLUS_REVISION,
             "temperature": {"math500": 0.6, "mbppplus": 0.2},
             "device": args.device or "auto"}, indent=2) + "\n", encoding="utf-8")
        upload_artifacts(out_dir, args.output_repo, run_id)

    # Compute per-arm metrics using the authors' evaluators.
    try:
        from evaluate_math500 import run_eval as eval_math
        from evaluate_mbppplus import run_eval as eval_mbpp
        res_math = []
        res_mbpp = []
        for arm in ARMS:
            res_math += eval_math(OUT_BASE / "manifests" / f"math500_pilot10_seed{args.seed}.json",
                                  out_dir / "traces.jsonl", arm=arm)
            res_mbpp += eval_mbpp(OUT_BASE / "manifests" / f"mbppplus_pilot10_seed{args.seed}.json",
                                  out_dir / "traces.jsonl", arm=arm)
        with open(out_dir / "task_results.jsonl", "w", encoding="utf-8") as fh:
            for r in res_math + res_mbpp:
                fh.write(json.dumps(r, default=str) + "\n")
    except Exception:  # noqa: BLE001
        errors.append({"error": traceback.format_exc()})

    failed = any(t["rc"] for t in traces)
    n_task_results = sum(1 for _ in (out_dir / "task_results.jsonl").read_text(encoding="utf-8").splitlines()) if (out_dir / "task_results.jsonl").exists() else 0
    print(f"[pilot10] run_id={run_id} n_traces={len(traces)} n_task_results={n_task_results} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
