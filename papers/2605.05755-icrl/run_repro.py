#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy==2.0.2",
#   "torch==2.8.0",
#   "scipy==1.13.1",
#   "matplotlib==3.9.4",
#   "huggingface_hub==2.5.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""End-to-end reproduction of Table 1 (Appendix K.2) of arXiv:2605.05755v2.

Runs fresh training from scratch using the authors' pinned repository at
commit e9ad857a9603f89f69fa47a40bae45d4cc4757db on Hugging Face Jobs (CPU),
verifies author-file SHA-256 digests, computes unrounded Frobenius cosines and
least-squares scale factors, evaluates 100 test MDPs at K=5000, checks sign
symmetry (P, V) -> (-P, -V), and uploads all logs/checkpoints/reports.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

COMMIT = "e9ad857a9603f89f69fa47a40bae45d4cc4757db"
TARBALL = f"https://github.com/harris-liang/Transformer-in-context-RL/archive/{COMMIT}.tar.gz"
REPO_DIR = Path("author-code")
SEEDS = [2, 0, 1, 3, 4]  # seed 2 = paper default
ALGOS = ["sarsa", "ac"]
BUDGETS = [100, 500, 1000, 5000]
AUTHORS_RUNS = REPO_DIR / "runs" / "2026-11-06"

AUTHOR_SHA256 = {
    "model.py": "e49ee4a7236e1c158c5d03d71218734846883501ddf23d6e08149040cdafa0c1",
    "environments.py": "0831fbc71c5af5fe400abe0075c6f8c197825d06a0bb2595452de894ecd0a8a9",
    "protocol.py": "e1d6611bc4c0370ce92406f9e7ab4abab968e1f55bc4bdcda38733f64bfa4bdb",
    "train.py": "669908856dffb45bb8e11975a3640494b4f832f504b4362f42234cb93623d686",
    "evaluate.py": "0c2856ed57a6fb4097d213bf20c29fe58793bce1a5e5bc7c0a227ad1352c97f1",
    "LICENSE": "be2d120fd76c5f10cdb1b2831f3f831971d4ba2c6060b5041af738d67e338315",
}

PAPER_TABLE1 = {
    ("sarsa", "P12"): {100: 0.411, 500: 0.980, 1000: 0.997, 5000: 1.000},
    ("sarsa", "V21"): {100: 0.856, 500: 0.964, 1000: 0.993, 5000: 1.000},
    ("ac", "P12"): {100: 0.571, 500: 0.973, 1000: 0.993, 5000: 1.000},
    ("ac", "V21"): {100: 0.934, 500: 0.988, 1000: 0.995, 5000: 1.000},
}
BLOCK_KEYS = (("P12", "cosine_P12", "scale_P12"), ("V21", "cosine_V21", "scale_V21"))
CHECK_LABELS = {
    "C1_abs_cosine_below_0.99_at_K5000":
        "C1 (falsifies): |cos| < 0.99 at K=5000 for any block or seed",
    "C2_abs_cosine_seed_spread_gt_0.01":
        "C2 (refutes): K=5000 |cos| spread across seeds > 0.01",
    "C3_abs_cosine_not_increasing_with_K":
        "C3 (refutes): |cos| not increasing with K for some seed or block",
    "note_negative_scale_c_seeds":
        "Note (informational, not a falsification): seeds recovering c < 0",
}


def _parse_cli():
    p = argparse.ArgumentParser(description="Reproduce Table 1 of arXiv:2605.05755v2.")
    p.add_argument("--workers", type=int, default=int(os.environ.get("MAX_WORKERS", "8")))
    p.add_argument("--out", default="runs/repro-table1")
    p.add_argument("--results-repo", default="")
    p.add_argument("--path-in-repo", default="runs/repro-table1")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    return p.parse_args()


_ARGS = _parse_cli()
OUT = Path(_ARGS.out)
RESULTS_REPO = _ARGS.results_repo
PATH_IN_REPO = _ARGS.path_in_repo.strip("/") or "."
SMOKE = _ARGS.smoke or os.environ.get("SMOKE", "") == "1"
MAX_WORKERS = max(1, _ARGS.workers)
SKIP_TRAIN = _ARGS.skip_train or os.environ.get("SKIP_TRAIN") == "1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_author_code():
    if not REPO_DIR.exists():
        print(f"Downloading author code at {COMMIT[:9]} ...", flush=True)
        data = urllib.request.urlopen(TARBALL, timeout=120).read()
        with tarfile.open(fileobj=__import__("io").BytesIO(data), mode="r:gz") as tar:
            top = tar.getmembers()[0].name.split("/")[0]
            tar.extractall(filter="data")
        extracted = Path(top)
        assert COMMIT[:9] in top, f"unexpected tarball layout: {top}"
        extracted.rename(REPO_DIR)
        print(f"Author code extracted to {REPO_DIR}/", flush=True)

    for fname, expected in AUTHOR_SHA256.items():
        got = sha256_file(REPO_DIR / fname)
        assert got == expected, f"SHA-256 mismatch for {fname}: {got} != {expected}"
    print(f"Verified SHA-256 digests for all {len(AUTHOR_SHA256)} pinned author files.", flush=True)

    repo_abs = str(REPO_DIR.resolve())
    if repo_abs not in sys.path:
        sys.path.insert(0, repo_abs)


def record_environment():
    import platform
    import numpy
    import torch

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "commit_pinned": COMMIT,
        "author_sha256": AUTHOR_SHA256,
        "parallel_workers": MAX_WORKERS,
        "hf_job_id": os.environ.get("HF_JOB_ID") or os.environ.get("JOB_ID") or "",
        "hf_job_flavor": os.environ.get("HF_JOB_FLAVOR") or "",
    }
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    info["pip_freeze"] = freeze.stdout
    (OUT / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Environment:", json.dumps({k: v for k, v in info.items() if k not in ("pip_freeze", "author_sha256")}), flush=True)
    return info


def sh(args, log_path, cwd):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.time() - t0


def block_stats(model, config):
    from model import theoretical_matrices

    d, m = config["d"], config["m"]
    r = 2 * d + m + 1
    P, V = theoretical_matrices(config["algorithm"], d, m, config["alpha"], config["beta"])
    pairs = (
        ("P12", model.P[0][:r, r:], P[:r, r:]),
        ("V21", model.V[0][r + 1:, :r], V[r + 1:, :r]),
    )
    stats = {}
    for name, learned, target in pairs:
        lf = learned.detach().cpu().flatten().double()
        tf_ = target.flatten().double()
        stats[name] = {
            "cosine": float((lf @ tf_) / (lf.norm() * tf_.norm())),
            "scale": float((lf @ tf_) / (tf_ @ tf_)),
        }
    return stats


def analyze_checkpoints(run_dir, config, budgets):
    from train import load_checkpoint

    analysis = {}
    for K in budgets:
        path = run_dir / f"checkpoint_{K}.pt"
        if not path.exists():
            analysis[str(K)] = None
            continue
        model, cfg = load_checkpoint(path)
        built_in = model.cosine_similarity(cfg["alpha"], cfg["beta"])
        mine = block_stats(model, cfg)
        analysis[str(K)] = {
            "cosine_P12": mine["P12"]["cosine"],
            "cosine_V21": mine["V21"]["cosine"],
            "scale_P12": mine["P12"]["scale"],
            "scale_V21": mine["V21"]["scale"],
            "builtin_cosine_P12": built_in.get("P12"),
            "builtin_cosine_V21": built_in.get("V21"),
        }
    (run_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    return analysis


def run_one(algo, seed, timings, failures):
    run_dir = OUT / f"{algo}_seed{seed}"
    log_dir = OUT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{algo}_seed{seed}.log"
    cmd_tasks = ["--tasks", "100"] if SMOKE else []
    done_ckpt = run_dir / f"checkpoint_{BUDGETS[-1]}.pt"
    reuse = SKIP_TRAIN and done_ckpt.exists() and not SMOKE
    if reuse:
        print(f"=== REUSE {algo} seed={seed} ===", flush=True)
        code, seconds = 0, 0.0
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        args = [
            sys.executable, "train.py", algo,
            "--seed", str(seed),
            "--out", str(run_dir.resolve()),
            "--threads", "1",
        ] + cmd_tasks
        print(f"=== TRAIN {algo} seed={seed} ===", flush=True)
        code, seconds = sh(args, log_path, cwd=REPO_DIR)
        timings[f"train/{algo}/seed{seed}"] = seconds

    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(log_path, run_dir / "train.log")
    if code != 0:
        failures[f"train/{algo}/seed{seed}"] = f"exit {code}, see train.log"
        print(f"TRAIN FAILED {algo} seed={seed} (exit {code})", flush=True)
        return None

    config = json.loads((run_dir / "config.json").read_text())
    budgets = [100] if SMOKE else BUDGETS
    analysis = analyze_checkpoints(run_dir, config, budgets)
    result = {"analysis": analysis, "heldout": None}

    if not SMOKE:
        stem = f"{algo}_checkpoint_5000_control"
        if not (run_dir / f"{stem}.json").exists():
            print(f"=== EVAL {algo} seed={seed} (K=5000 checkpoint, 100 test MDPs) ===", flush=True)
            ecode, esec = sh(
                [sys.executable, "evaluate.py", str((run_dir / "checkpoint_5000.pt").resolve()), "--out", str(run_dir.resolve())],
                run_dir / "eval.log",
                cwd=REPO_DIR,
            )
            timings[f"eval/{algo}/seed{seed}"] = esec
            if ecode != 0:
                failures[f"eval/{algo}/seed{seed}"] = f"exit {ecode}, see eval.log"
                print(f"EVAL FAILED {algo} seed={seed} (exit {ecode})", flush=True)
                return result
        meta = json.loads((run_dir / f"{stem}.json").read_text())
        result["heldout"] = meta["results"]
    return result


def push_artifacts(failures):
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_folder(
            folder_path=str(OUT),
            repo_id=RESULTS_REPO,
            repo_type="dataset",
            path_in_repo=PATH_IN_REPO,
            commit_message=f"Repro artifacts ({PATH_IN_REPO}) at {COMMIT[:9]}",
        )
        print(f"Artifacts pushed to https://huggingface.co/datasets/{RESULTS_REPO}/tree/main/{PATH_IN_REPO}", flush=True)
    except Exception as exc:
        print(f"Artifact push failed: {exc}", flush=True)
        failures["push"] = str(exc)


def authors_saved_metrics():
    AUTHORS_RUNS.mkdir(parents=True, exist_ok=True)
    saved = {}
    for algo in ALGOS:
        path = AUTHORS_RUNS / algo / "metrics.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/harris-liang/Transformer-in-context-RL/{COMMIT}/runs/2026-11-06/{algo}/metrics.json"
            try:
                path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
            except Exception as exc:
                print(f"authors' saved metrics for {algo}: unavailable ({exc})", flush=True)
                saved[algo] = None
                continue
        saved[algo] = json.loads(path.read_text())
    return saved


def sign_symmetry_check():
    import torch
    from train import load_checkpoint

    results = {}
    for algo in ALGOS:
        for s in SEEDS:
            ck = OUT / f"{algo}_seed{s}" / "checkpoint_5000.pt"
            if not ck.exists():
                continue
            model, cfg = load_checkpoint(ck)
            stats = block_stats(model, cfg)
            if stats["P12"]["cosine"] >= 0 or stats["V21"]["cosine"] >= 0:
                continue
            torch.manual_seed(0)
            H = torch.randn(model.D, 21)
            with torch.no_grad():
                out0 = model(H)
                for mat in (model.P[0], model.V[0]):
                    mat.data.mul_(-1.0)
                out1 = model(H)
            diff = float((out0 - out1).abs().max())
            print(f"Sign-symmetry check on {algo} seed {s} (K=5000): max |forward diff| = {diff:.3e}", flush=True)
            results[algo] = {
                "checkpoint": f"{algo}/seed{s}, K=5000",
                "max_abs_forward_diff": diff,
                "symmetry_confirmed": bool(diff < 1e-5),
            }
            break
    return results


def evaluate_verdict(ours):
    checks = {
        "C1_abs_cosine_below_0.99_at_K5000": {"violations": []},
        "C2_abs_cosine_seed_spread_gt_0.01": {"violations": []},
        "C3_abs_cosine_not_increasing_with_K": {"violations": []},
        "note_negative_scale_c_seeds": {"violations": []},
    }
    per_block = {}
    for algo in ALGOS:
        for block, ckey, _ in BLOCK_KEYS:
            finals, series_by_seed = [], {}
            for s in SEEDS:
                entry = ours.get(f"{algo}/seed{s}", {})
                if entry.get("5000"):
                    finals.append((s, entry["5000"][ckey]))
                    series_by_seed[s] = [(K, entry[str(K)][ckey]) for K in BUDGETS if entry.get(str(K))]
            if not finals:
                checks["C1_abs_cosine_below_0.99_at_K5000"]["violations"].append(f"{algo}/{block}: no K=5000 data")
                continue
            avalues = [abs(v) for _, v in finals]
            negative_seeds = [s for s, v in finals if v < 0]
            if negative_seeds:
                checks["note_negative_scale_c_seeds"]["violations"].append(
                    f"{algo}/{block}: seeds {negative_seeds} recovered c < 0 (signed cosine = -1; |cosine| = 1, exact member)"
                )
            per_block[f"{algo}/{block}"] = {
                "K5000_signed_by_seed": {str(s): v for s, v in finals},
                "K5000_abs_by_seed": {str(s): abs(v) for s, v in finals},
                "abs_min": min(avalues),
                "abs_max": max(avalues),
                "abs_spread": max(avalues) - min(avalues),
                "seeds_with_negative_c": negative_seeds,
            }
            for s, v in finals:
                if abs(v) < 0.99:
                    checks["C1_abs_cosine_below_0.99_at_K5000"]["violations"].append(
                        f"{algo}/{block} seed {s}: K=5000 |cosine| {abs(v)!r} < 0.99 (signed {v!r})"
                    )
            if max(avalues) - min(avalues) > 0.01:
                checks["C2_abs_cosine_seed_spread_gt_0.01"]["violations"].append(
                    f"{algo}/{block}: K=5000 |cosine| spread {max(avalues) - min(avalues)!r} > 0.01"
                )
            for s, series in series_by_seed.items():
                aseries = [abs(v) for _, v in series]
                if len(aseries) == len(BUDGETS) and any(aseries[i + 1] <= aseries[i] for i in range(len(aseries) - 1)):
                    checks["C3_abs_cosine_not_increasing_with_K"]["violations"].append(
                        f"{algo}/{block} seed {s}: |cosine| series {[f'{v:.6f}' for v in aseries]}"
                    )
    failed = [name for name, c in checks.items() if c["violations"] and name != "note_negative_scale_c_seeds"]
    if "C1_abs_cosine_below_0.99_at_K5000" in failed:
        status = "falsified"
    elif failed:
        status = "refuted"
    elif any("no K=5000 data" in v for c in checks.values() for v in c["violations"]):
        status = "inconclusive"
    else:
        status = "verified"
    return {"status": status, "checks": checks, "per_block": per_block}


def build_report(saved, ours, failures, verdict, env_info):
    lines = [
        "# Reproduction of Table 1 (arXiv:2605.05755v2, Appendix K.2)",
        "",
        f"Author code pinned at `{COMMIT}`. Seeds: {SEEDS} (2 = paper default).",
        "Cosine = Frobenius cosine on effective sub-blocks (P12, V-bar21); scale c = <learned, analytical>_F / ||analytical||_F^2 (seed 2).",
        "",
        "## Effective-block cosine similarity (unrounded; Delta = ours seed 2 minus authors' saved run)",
        "",
        "| algo | block | K | Table 1 (printed) | authors' saved run | ours seed 2 | Delta vs saved | |cos| mean | |cos| min | |cos| max | sign of c per seed (2,0,1,3,4) | scale c (seed 2) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        "",
    ]
    for algo in ALGOS:
        for block, ckey, skey in BLOCK_KEYS:
            for K in BUDGETS:
                printed = PAPER_TABLE1[(algo, block)][K]
                sv = (saved.get(algo) or {}).get(str(K), {}).get("cosine", {}).get(block)
                saved_s = repr(sv) if sv is not None else "n/a"
                series, scales = [], []
                for s in SEEDS:
                    entry = ours.get(f"{algo}/seed{s}", {}).get(str(K))
                    if entry:
                        series.append(entry[ckey])
                        scales.append(entry[skey])
                if series:
                    delta = series[0] - sv if sv is not None else None
                    delta_s = repr(delta) if delta is not None else "n/a"
                    aseries = [abs(v) for v in series]
                    signs = " ".join("+" if v > 0 else ("-" if v < 0 else "0") for v in series)
                    lines.append(
                        f"| {algo} | {block} | {K} | {printed:.3f} | {saved_s} | {series[0]!r} "
                        f"| {delta_s} | {sum(aseries) / len(aseries)!r} | {min(aseries)!r} | {max(aseries)!r} "
                        f"| {signs} | {scales[0]:+.5f} |"
                    )
                else:
                    lines.append(f"| {algo} | {block} | {K} | {printed:.3f} | {saved_s} | — | — | — | — | — | — | — |")

    lines += [
        "",
        "## Closed-loop held-out returns at K=5000 (100 test MDPs, author evaluation defaults)",
        "",
        "| algo | seed | transformer | teacher | oracle | random |",
        "|---|---|---|---|---|---|",
    ]
    for algo in ALGOS:
        for s in SEEDS:
            h = ours.get(f"{algo}/seed{s}", {}).get("heldout")
            if h:
                lines.append(
                    f"| {algo} | {s} | {h['tf_returns']:.4f} | {h['teacher_returns']:.4f} "
                    f"| {h['oracle_returns']:.4f} | {h['random_returns']:.4f} |"
                )
            else:
                lines.append(f"| {algo} | {s} | — | — | — | — |")

    lines += ["", "## Verdict checks", ""]
    for name, check in verdict["checks"].items():
        label = CHECK_LABELS.get(name, name)
        if check["violations"]:
            lines.append(f"- **{label}: TRIGGERED**")
            lines += [f"  - {v}" for v in check["violations"]]
        else:
            lines.append(f"- **{label}: not triggered**")

    ss = verdict.get("sign_symmetry_check") or {}
    if ss:
        lines += ["", "## Sign-symmetry check (c = -1 member)", ""]
        for algo, r in ss.items():
            lines.append(
                f"- Checkpoint {r['checkpoint']} ({algo}): negating full P and V changes forward output by at most "
                f"{r['max_abs_forward_diff']:.3e}; symmetry confirmed: {r['symmetry_confirmed']}."
            )

    lines += ["", f"**Verdict: {verdict['status'].upper()}**", ""]
    if failures:
        lines += ["## Failures", ""] + [f"- {k}: {v}" for k, v in failures.items()] + [""]

    cpu_label = env_info.get("cpu_model") or env_info.get("processor") or "CPU"
    job_id = env_info.get("hf_job_id") or "local"
    flavor = env_info.get("hf_job_flavor") or "cpu"
    lines += [
        "## Deviations and execution provenance",
        "",
        f"- Hardware & execution: Hugging Face Jobs (`{flavor}`, Job `{job_id}`), {env_info.get('cpu_count')} vCPUs ({cpu_label}), Python {env_info.get('python')}, PyTorch {env_info.get('torch')}, NumPy {env_info.get('numpy')}, `{MAX_WORKERS}` parallel single-threaded workers (`--threads 1`, BLAS threads pinned to 1).",
        "- Paper reference hardware: Apple M5 laptop (single-threaded).",
        "- Author saved `runs/2026-11-06/*/metrics.json` were fetched from raw.githubusercontent at the pinned commit solely for the comparison column; all measured numbers and checkpoints were generated from fresh training into new output directories.",
        "- Multi-seed check: 5 seeds (`2, 0, 1, 3, 4`) vs. single seed (`2`) in the paper table, to test seed-dependence.",
        "- Held-out evaluation: author `evaluate.py` defaults (100 test MDPs, SARSA 100 in-context updates, actor-critic 3000; 32 episodes of horizon 50).",
        "",
    ]
    return "\n".join(lines) + "\n"


def main():
    t_start = time.time()
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    fetch_author_code()
    OUT.mkdir(parents=True, exist_ok=True)
    failures, timings = {}, {}
    env_info = record_environment()

    plan = [("sarsa", 2)] if SMOKE else [(algo, seed) for algo in ALGOS for seed in SEEDS]
    ours = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, algo, seed, timings, failures): (algo, seed) for algo, seed in plan}
        for future in as_completed(futures):
            algo, seed = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                import traceback
                failures[f"driver/{algo}/seed{seed}"] = traceback.format_exc()
                print(f"DRIVER ERROR {algo} seed={seed}: {exc!r}", flush=True)
                traceback.print_exc()
                continue
            if result is None:
                continue
            ours[f"{algo}/seed{seed}"] = result["analysis"]
            ours[f"{algo}/seed{seed}"]["heldout"] = result["heldout"]
            print(f"DONE {algo} seed={seed}", flush=True)
            if RESULTS_REPO and os.environ.get("HF_TOKEN") and not SMOKE:
                push_artifacts(failures)

    (OUT / "ours.json").write_text(json.dumps(ours, indent=2) + "\n")
    saved = authors_saved_metrics()
    (OUT / "authors_saved_metrics.json").write_text(json.dumps(saved, indent=2) + "\n")
    (OUT / "runtime.json").write_text(json.dumps(timings, indent=2) + "\n")
    (OUT / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")

    if not SMOKE:
        verdict = evaluate_verdict(ours)
        verdict["sign_symmetry_check"] = sign_symmetry_check()
        (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        report = build_report(saved, ours, failures, verdict, env_info)
        (OUT / "results.md").write_text(report)
        print(report, flush=True)
        print("VERDICT:", json.dumps(verdict), flush=True)

    if RESULTS_REPO and os.environ.get("HF_TOKEN"):
        push_artifacts(failures)
        (OUT / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")

    print(f"Done in {time.time() - t_start:.0f}s; {len(failures)} failure(s)", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
