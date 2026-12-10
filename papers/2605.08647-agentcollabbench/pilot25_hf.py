#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.0"]
# ///
"""Lor 25-task AgentCollabBench RTD pilot — standalone uv script (PEP 723).

Runs inside Hugging Face Jobs (``hf jobs uv run pilot25_hf.py``); Lor is only
the coding/research agent here: model inference goes through Hugging
Providers via the OpenAI-compatible router, authenticated with HF_TOKEN only.

Pilot:
  - 25 RTD tasks: exactly 5 per topology (linear_chain, branching_tree,
    converging_dag, fully_connected, custom_graph), sampled deterministically
    with seed 260508647 from the authors' corpus.
  - Uses the authors' TaskRunner and RTDMetric.
  - Writes runs/llama31-hf-pilot25-t07-v1/: task_results.jsonl,
    traces.jsonl.gz, sample_manifest.json, summary.json, environment.json,
    logs/, runner copy, api_calls_record.jsonl.
  - Exits non-zero if any task fails.

Usage:
    python3 pilot25_hf.py --dry-run     # validate only; no model calls
    hf jobs uv run pilot25_hf.py --flavor cpu-basic --timeout 2h \
        --secrets HF_TOKEN --name agentcollabbench-pilot25
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# --- Pilot constants -------------------------------------------------------
REPO_URL = "https://github.com/aritra741/AgentCollabBench"
PINNED_COMMIT = "f016f600568b6d8127dc861e4c83c87b72750d63"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ROUTER_BASE_URL = "https://router.huggingface.co/v1"
TEMPERATURE = 0.7
MAX_TOKENS = 2048
SEED = 260508647
TOPOLOGIES = [
    "linear_chain",
    "branching_tree",
    "converging_dag",
    "fully_connected",
    "custom_graph",
]
PER_TOPO = 5
RUN_LABEL = "llama31-hf-pilot25-t07-v1"
RESULTS_ROOT = Path("runs")
FORBIDDEN_UPLOAD_PREFIXES = ("runs/llama31-auto-t07",)

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = PACKAGE_DIR / "sample_manifest.json"

logger = logging.getLogger("pilot25_hf")


# --- Helpers ----------------------------------------------------------------


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_repo() -> Path:
    """Clone the authors' repo at the pinned commit (verified via git)."""
    parent = Path(tempfile.mkdtemp(prefix="agentcollabbench-pilot-"))
    dest = parent / "AgentCollabBench"
    subprocess.run(
        ["git", "clone", "--quiet", REPO_URL, str(dest)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", PINNED_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != PINNED_COMMIT:
        raise SystemExit(
            f"commit verification failed: HEAD={head!r} expected {PINNED_COMMIT!r}"
        )
    logger.info("authors repo cloned and verified at %s", head)
    return dest


def _iter_rtd_tasks(tasks_dir: Path):
    for path in sorted(tasks_dir.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        if task.get("topology", {}).get("type") not in TOPOLOGIES:
            continue
        if "rtd" not in (task.get("metric_applicability") or []):
            continue
        yield path, task


def sample_tasks(repo_dir: Path) -> list[dict]:
    """Deterministically sample PER_TOPO rtd-applicable tasks per topology."""
    random.seed(SEED)
    picks: list[dict] = []
    for typ in TOPOLOGIES:
        candidates = [(p, t) for p, t in _iter_rtd_tasks(repo_dir / "tasks") if t.get("topology", {}).get("type") == typ]
        if len(candidates) < PER_TOPO:
            raise SystemExit(f"not enough rtd {typ} tasks: {len(candidates)}")
        for path, task in random.sample(candidates, PER_TOPO):
            picks.append(
                {
                    "task_id": task["task_id"],
                    "topology": typ,
                    "file": path.name,
                    "sha256": sha256_file(path),
                }
            )
    if len(picks) != len(TOPOLOGIES) * PER_TOPO:
        raise SystemExit(f"unexpected pilot size: {len(picks)}")
    return picks


def verify_task_hashes(repo_dir: Path, picks: list[dict]) -> None:
    for pick in picks:
        actual = sha256_file(repo_dir / "tasks" / pick["file"])
        if actual != pick["sha256"]:
            raise SystemExit(
                f"task hash mismatch for {pick['task_id']}: {actual} != {pick['sha256']}"
            )
    logger.info("verified sha256 of all %d selected tasks", len(picks))


def write_manifest(picks: list[dict]) -> None:
    manifest = {
        "pilot": "llama31-hf-pilot25",
        "n_tasks": len(picks),
        "metric": "rtd",
        "model": MODEL,
        "router_base_url": ROUTER_BASE_URL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "run_label": RUN_LABEL,
        "commit": PINNED_COMMIT,
        "topologies": list(TOPOLOGIES),
        "tasks": picks,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", MANIFEST_PATH)


def check_manifest(picks: list[dict]) -> None:
    from collections import Counter

    counts = Counter(p["topology"] for p in picks)
    if len(picks) != 25 or any(counts[t] != 5 for t in TOPOLOGIES):
        raise SystemExit(f"pilot size check failed: {dict(counts)}")


def _assert_output_guard(out_dir: Path) -> None:
    for prefix in FORBIDDEN_UPLOAD_PREFIXES:
        if str(out_dir).startswith(prefix):
            raise SystemExit(f"refusing to write to forbidden prefix {prefix}")


# --- Authors' harness imports (read-only use of the authors' code) ----------

repo_dir = download_repo()
sys.path.insert(0, str(repo_dir))

from agentcollabbench.harness.provider import LLMProvider, LLMResponse, Message  # noqa: E402
from agentcollabbench.harness.runner import TaskRunner  # noqa: E402
from agentcollabbench.metrics.rtd.rtd import RTDMetric  # noqa: E402


# --- HF Inference Providers provider (OpenAI-compatible router) -------------


class HFInferenceProvidersProvider(LLMProvider):
    """Calls HF Inference Providers through the OpenAI-compatible router."""

    PROVIDER_NAME = "huggingface-inference-providers"

    def __init__(
        self,
        model: str,
        token: str,
        base_url: str,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
    ):
        import openai

        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.call_records: list[dict[str, Any]] = []
        self._client = openai.OpenAI(base_url=base_url, api_key=token)

    def provider_name(self) -> str:
        return self.PROVIDER_NAME

    def chat(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        started = time.time()
        rec: dict[str, Any] = {
            "requested_model": self.model,
            "provider": self.provider_name(),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_seconds": None,
            "returned_model": None,
            "error": None,
        }
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            choice = response.choices[0]
            content = getattr(choice.message, "content", "") or ""
            usage = getattr(response, "usage", None)
            rec["returned_model"] = getattr(response, "model", None) or self.model
            rec["input_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
            rec["output_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
            return LLMResponse(
                content=content,
                model=rec["returned_model"],
                input_tokens=rec["input_tokens"],
                output_tokens=rec["output_tokens"],
                raw=response,
            )
        except Exception as exc:  # record and re-raise so the task fails
            rec["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            rec["latency_seconds"] = round(time.time() - started, 4)
            self.call_records.append(rec)


# --- Pilot execution --------------------------------------------------------


def save_task_results(results: list[dict[str, Any]], out_dir: Path) -> None:
    with open(out_dir / "task_results.jsonl", "a", encoding="utf-8") as fh:
        for r in results:
            fh.write(
                json.dumps(
                    {
                        "task_id": r["task_id"],
                        "topology": r["topology"],
                        "rtd_score": r["rtd_score"],
                        "errors": r.get("errors", {}),
                    },
                    default=str,
                )
                + "\n"
            )


def save_traces(results: list[dict[str, Any]], out_dir: Path) -> None:
    with gzip.open(out_dir / "traces.jsonl.gz", "ab") as fh:
        for r in results:
            fh.write((json.dumps(r["trace"], default=str) + "\n").encode("utf-8"))


def save_manifest_copy(out_dir: Path) -> None:
    if MANIFEST_PATH.exists():
        shutil.copyfile(MANIFEST_PATH, out_dir / "sample_manifest.json")


def save_summary(
    results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    picks: list[dict],
    provider: HFInferenceProvidersProvider,
    out_dir: Path,
    started_at: float,
) -> None:
    from collections import Counter

    mean_by_topo: dict[str, float | None] = {}
    counts = Counter(r["topology"] for r in results)
    for typ in TOPOLOGIES:
        scores = [r["rtd_score"] for r in results if r["topology"] == typ]
        mean_by_topo[typ] = round(sum(scores) / len(scores), 4) if scores else None
    summary = {
        "run_label": RUN_LABEL,
        "seed": SEED,
        "n_tasks": len(picks),
        "counts_by_topology": dict(counts),
        "total_api_calls": len(provider.call_records),
        "mean_rtd_by_topology": mean_by_topo,
        "errors": failures,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_at)),
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_seconds": round(time.time() - started_at, 2),
        "outputs": {
            "task_results": "task_results.jsonl",
            "traces": "traces.jsonl.gz",
            "manifest": "sample_manifest.json",
            "summary": "summary.json",
            "environment": "environment.json",
            "logs": "logs/",
            "runner_copy": "runner_copy/pilot25_hf.py",
            "api_calls_record": "api_calls_record.jsonl",
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def save_environment(out_dir: Path) -> None:
    env = {
        "run_label": RUN_LABEL,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "model": MODEL,
        "router_base_url": ROUTER_BASE_URL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "hf_token_present": bool(os.environ.get("HF_TOKEN")),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")


def save_api_calls_record(provider: HFInferenceProvidersProvider, out_dir: Path) -> None:
    with open(out_dir / "api_calls_record.jsonl", "a", encoding="utf-8") as fh:
        for rec in provider.call_records:
            fh.write(json.dumps(rec, default=str) + "\n")


def save_runner_copy(out_dir: Path) -> None:
    runner_dir = out_dir / "runner_copy"
    runner_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, runner_dir / "pilot25_hf.py")


def run_pilot() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is required (Use HF_TOKEN only; no other token names).")

    out_dir = RESULTS_ROOT / RUN_LABEL
    _assert_output_guard(out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "pilot.log"),
            logging.StreamHandler(),
        ],
    )

    picks = sample_tasks(repo_dir)
    verify_task_hashes(repo_dir, picks)
    check_manifest(picks)
    write_manifest(picks)
    save_manifest_copy(out_dir)

    provider = HFInferenceProvidersProvider(
        MODEL, token, ROUTER_BASE_URL, TEMPERATURE, MAX_TOKENS
    )
    runner = TaskRunner(provider=provider, metric="rtd")
    metric = RTDMetric()

    started_at = time.time()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for pick in picks:
        task_path = repo_dir / "tasks" / pick["file"]
        try:
            run_result = runner.run_task_file(str(task_path))
            score = metric.compute(run_result.scenario, run_result.output, run_result.trace)
            results.append(
                {
                    "task_id": pick["task_id"],
                    "topology": pick["topology"],
                    "rtd_score": score,
                    "errors": {},
                    "trace": run_result.trace,
                }
            )
            logger.info("task %s [%s] rtd=%s", pick["task_id"], pick["topology"], score)
        except Exception as exc:  # noqa: BLE001 — record the failure and continue
            failures.append({"task_id": pick["task_id"], "error": f"{type(exc).__name__}: {exc}"})
            logger.error("task %s failed: %s", pick["task_id"], exc)

    save_task_results(results, out_dir)
    save_traces(results, out_dir)
    save_summary(results, failures, picks, provider, out_dir, started_at)
    save_environment(out_dir)
    save_api_calls_record(provider, out_dir)
    save_runner_copy(out_dir)

    if failures or len(results) != len(picks):
        logger.error("pilot finished with %d failures", len(failures))
        return 1
    logger.info("pilot complete: %d tasks, %d api calls", len(results), len(provider.call_records))
    return 0


def dry_run() -> int:
    picks = sample_tasks(repo_dir)
    verify_task_hashes(repo_dir, picks)
    check_manifest(picks)
    write_manifest(picks)
    from collections import Counter

    counts = Counter(p["topology"] for p in picks)
    print("DRY RUN — no model calls made, nothing launched")
    print(f"authors repo: {repo_dir} (commit {PINNED_COMMIT})")
    print(f"run label: {RUN_LABEL}")
    print(f"model: {MODEL}  router: {ROUTER_BASE_URL}")
    print(f"temperature={TEMPERATURE} max_tokens={MAX_TOKENS} seed={SEED}")
    print(f"n_tasks={len(picks)} counts={dict(counts)}")
    print(f"manifest: {MANIFEST_PATH}")
    print(f"task sha256s verified: {len(picks)}")
    print("\nSampled tasks:")
    for p in picks:
        print(f"  {p['task_id']} [{p['topology']}] {p['file']} sha256={p['sha256'][:12]}...")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="validate only; no model calls")
    args = ap.parse_args(argv)

    if args.dry_run:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return dry_run()
    return run_pilot()


if __name__ == "__main__":
    sys.exit(main())
