"""Provenance-recording wrapper for the soft-brm-stability reproduction (arXiv 2508.18741v3).

Runs the AUTHORS' experiment code UNMODIFIED, pinned at commit
9694ceb6a0213187a74880d7ace3773975bb3f95 (fetched as a GitHub tarball, SHA-256 recorded).

Stages (edit STAGE below, one Job per stage):
  seed0          -- exact replay of the authors' saved seed-0 results (iid H=8/16/32 + trajectory H=16)
  seed1          -- independent repetition set, same protocol, seed 1
  t80k_followup  -- contingency: seed 1, H in {16,32}, n in {3200,6400}, T=80000 (outside main paper setting)

Records: commands, environment, dependency versions, start/end times, exit codes,
output SHA-256 hashes, and (seed0) a bitwise integrity diff vs the authors' in-repo
saved results. Pushes everything to the results dataset at the end.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

STAGE = "seed2"  # new independent repetition set; seeds 0 and 1 already published

COMMIT = "9694ceb6a0213187a74880d7ace3773975bb3f95"
TARBALL_URL = f"https://github.com/jajajang/soft-brm-stability/archive/{COMMIT}.tar.gz"
RESULTS_REPO = "bhanu13/2508.18741-soft-brm-results"
FLAVOR = "cpu-upgrade"  # 8 vCPU, 32 GB, CPU-only (no GPU), $0.03/h at submission time
WORK = "/work/run"
TOL = 1e-9  # integrity tolerance for the seed-0 bitwise replay check


def log(msg):
    print(f"[runner {datetime.now(timezone.utc).isoformat()}] {msg}", flush=True)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_commands(seed):
    """Author CLI invocations, author code unmodified. Returns list of (argv, out_path)."""
    py = sys.executable
    if STAGE in ("seed0", "seed1", "seed2"):
        return [
            ([py, "brm_stability.py", "--widths", "8", "16", "32", "--data", "iid",
              "--seed", str(seed), "--out", f"{WORK}/results_iid_{STAGE}.jsonl", "--procs", "8"],
             f"{WORK}/results_iid_{STAGE}.jsonl"),
            ([py, "brm_stability.py", "--widths", "16", "--data", "trajectory",
              "--seed", str(seed), "--out", f"{WORK}/results_traj_{STAGE}.jsonl", "--procs", "8"],
             f"{WORK}/results_traj_{STAGE}.jsonl"),
        ]
    if STAGE == "seed1_iid_only":
        # Independent seed, iid sweep only; pushes right after the sweep (timeout-safe).
        return [
            ([py, "brm_stability.py", "--widths", "8", "16", "32", "--data", "iid",
              "--seed", "1", "--out", f"{WORK}/results_iid_seed1.jsonl", "--procs", "8"],
             f"{WORK}/results_iid_seed1.jsonl"),
        ]
    if STAGE == "seed1_traj_only":
        return [
            ([py, "brm_stability.py", "--widths", "16", "--data", "trajectory",
              "--seed", "1", "--out", f"{WORK}/results_traj_seed1.jsonl", "--procs", "8"],
             f"{WORK}/results_traj_seed1.jsonl"),
        ]
    if STAGE == "seed0_iid_only":
        # Insurance job: iid sweep only (parallel full seed-0 job risks its 3h timeout
        # before the end-of-run push; this job pushes right after the iid sweep).
        return [
            ([py, "brm_stability.py", "--widths", "8", "16", "32", "--data", "iid",
              "--seed", "0", "--out", f"{WORK}/results_iid_seed0.jsonl", "--procs", "8"],
             f"{WORK}/results_iid_seed0.jsonl"),
        ]
    if STAGE == "seed0_traj_only":
        # Insurance job: trajectory sweep only (the parallel full seed-0 job was at
        # risk of timing out before reaching it on a contended host).
        return [
            ([py, "brm_stability.py", "--widths", "16", "--data", "trajectory",
              "--seed", "0", "--out", f"{WORK}/results_traj_seed0.jsonl", "--procs", "8"],
             f"{WORK}/results_traj_seed0.jsonl"),
        ]
    if STAGE == "t80k_followup":
        return [
            ([py, "brm_stability.py", "--widths", "16", "32", "--ns", "3200", "6400",
              "--data", "iid", "--seed", "1", "--T", "80000",
              "--out", f"{WORK}/results_iid_seed1_T80000.jsonl", "--procs", "8"],
             f"{WORK}/results_iid_seed1_T80000.jsonl"),
        ]
    raise ValueError(f"unknown STAGE {STAGE}")


def fetch_source(dest):
    """Download the pinned commit tarball, record its SHA-256, extract to dest."""
    t0 = time.time()
    tmp = tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False)
    log(f"downloading {TARBALL_URL}")
    with urllib.request.urlopen(TARBALL_URL, timeout=120) as resp, open(tmp.name, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    digest = sha256_of(tmp.name)
    with tarfile.open(tmp.name) as tf:
        tf.extractall(dest)
    src = os.path.join(dest, f"soft-brm-stability-{COMMIT}")
    assert os.path.isfile(os.path.join(src, "brm_stability.py")), "brm_stability.py missing after extract"
    assert os.path.isfile(os.path.join(src, "results_iid.jsonl")), "author results_iid.jsonl missing"
    log(f"extracted to {src} in {time.time() - t0:.1f}s, sha256={digest}")
    return src, digest


def run_cmd(argv, cwd, env_extra):
    """Run one command, streaming stdout live; return provenance record."""
    env = dict(os.environ)
    env.update(env_extra)
    rec = {"argv": argv, "cwd": cwd, "env_extra": env_extra,
           "start": datetime.now(timezone.utc).isoformat()}
    t0 = time.time()
    log("running: " + " ".join(argv))
    proc = subprocess.run(argv, cwd=cwd, env=env)
    rec["exit_code"] = proc.returncode
    rec["seconds"] = round(time.time() - t0, 2)
    rec["end"] = datetime.now(timezone.utc).isoformat()
    log(f"exit={proc.returncode} after {rec['seconds']:.0f}s: {os.path.basename(argv[1])}")
    return rec


def integrity_check(author_path, ours_path, label):
    """Bitwise replay check: max abs diff of every metric array, config by config."""
    def load(path):
        rows = {}
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                c = r["config"]
                rows[(c["width"], c["n"], c["data"])] = r
        return rows

    import numpy as np
    author, ours = load(author_path), load(ours_path)
    report = {"label": label, "configs": {}, "max_abs_diff": 0.0}
    missing = sorted(set(author) - set(ours))
    assert not missing, f"configs missing from our output: {missing}"
    for key in sorted(author):
        a, o = author[key], ours[key]
        diffs = {}
        for metric in ("eps_w", "eps_q", "eps_v", "msbe"):
            for ckpt in a[metric]:
                d = float(np.max(np.abs(np.asarray(a[metric][ckpt]) - np.asarray(o[metric][ckpt]))))
                diffs[f"{metric}@{ckpt}"] = d
        d = float(np.nanmax(np.abs(np.asarray(a["oracle_msbe"], dtype=float)
                                   - np.asarray(o["oracle_msbe"], dtype=float))))
        diffs["oracle_msbe"] = d
        cfg_max = max(diffs.values())
        report["configs"][str(key)] = cfg_max
        report["max_abs_diff"] = max(report["max_abs_diff"], cfg_max)
    report["pass"] = bool(report["max_abs_diff"] <= TOL)
    log(f"integrity[{label}]: max_abs_diff={report['max_abs_diff']:.3e} "
        f"over {len(report['configs'])} configs -> {'PASS' if report['pass'] else 'FAIL'}")
    return report


def main():
    t_start = datetime.now(timezone.utc).isoformat()
    os.makedirs(WORK, exist_ok=True)
    prov = {
        "stage": STAGE, "paper": "arXiv:2508.18741v3",
        "author_repo": "https://github.com/jajajang/soft-brm-stability",
        "pinned_commit": COMMIT, "tarball_url": TARBALL_URL,
        "flavor": FLAVOR, "gpu": False,
        "start_utc": t_start,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "commands": [], "integrity": [], "outputs": {},
    }
    try:
        import numpy, matplotlib, huggingface_hub
        prov["environment"]["numpy"] = numpy.__version__
        prov["environment"]["matplotlib"] = matplotlib.__version__
        prov["environment"]["huggingface_hub"] = huggingface_hub.__version__
    except Exception as e:  # noqa: BLE001
        prov["environment"]["version_error"] = repr(e)

    src, tarball_sha = fetch_source("/work/src")
    prov["tarball_sha256"] = tarball_sha

    env_extra = {"OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    seed = {"seed0": 0, "seed1": 1, "seed2": 2, "seed0_iid_only": 0, "seed0_traj_only": 0,
            "seed1_iid_only": 1, "seed1_traj_only": 1, "t80k_followup": 1}[STAGE]
    prov["seed"] = seed
    ok = True
    out_paths = []
    for argv, out_path in stage_commands(seed):
        rec = run_cmd(argv, cwd=src, env_extra=env_extra)
        prov["commands"].append(rec)
        ok = ok and rec["exit_code"] == 0 and os.path.isfile(out_path)
        out_paths.append(out_path)
    assert ok, "an author-code command failed or produced no output"

    # Analysis with the authors' analyze.py, run from OUR directory (it writes into CWD).
    # Skipped for seed0_traj_only: analyze.py needs the iid file too; analysis for the
    # insurance output is run later in the verification step.
    if STAGE not in ("seed0_traj_only", "seed0_iid_only", "seed1_iid_only", "seed1_traj_only"):
        ana_dir = os.path.join(WORK, f"analysis_{STAGE}")
        os.makedirs(ana_dir, exist_ok=True)
        if STAGE in ("seed0", "seed1", "seed2"):
            argv = [sys.executable, os.path.join(src, "analyze.py"), out_paths[0], out_paths[1]]
        else:
            argv = [sys.executable, os.path.join(src, "analyze.py"), out_paths[0]]
        prov["commands"].append(run_cmd(argv, cwd=ana_dir, env_extra=env_extra))

    # Seed-0 replay integrity check against the authors' saved in-repo results.
    if STAGE == "seed0":
        prov["integrity"].append(integrity_check(
            os.path.join(src, "results_iid.jsonl"), out_paths[0], "iid"))
        prov["integrity"].append(integrity_check(
            os.path.join(src, "results_traj.jsonl"), out_paths[1], "trajectory"))
        ok = ok and all(r["pass"] for r in prov["integrity"])
    if STAGE == "seed0_traj_only":
        prov["integrity"].append(integrity_check(
            os.path.join(src, "results_traj.jsonl"), out_paths[0], "trajectory"))
        ok = ok and all(r["pass"] for r in prov["integrity"])
    if STAGE == "seed0_iid_only":
        prov["integrity"].append(integrity_check(
            os.path.join(src, "results_iid.jsonl"), out_paths[0], "iid"))
        ok = ok and all(r["pass"] for r in prov["integrity"])

    prov["end_utc"] = datetime.now(timezone.utc).isoformat()
    prov["overall_ok"] = bool(ok)
    prov_path = os.path.join(WORK, f"provenance_{STAGE}.json")
    with open(prov_path, "w") as fh:
        json.dump(prov, fh, indent=1)

    for root, _, files in os.walk(WORK):
        for f in sorted(files):
            p = os.path.join(root, f)
            prov["outputs"][os.path.relpath(p, WORK)] = {
                "sha256": sha256_of(p), "bytes": os.path.getsize(p)}
    with open(prov_path, "w") as fh:  # rewrite with output hashes included
        json.dump(prov, fh, indent=1)

    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_folder(
            folder_path=WORK, path_in_repo=f"runs/{STAGE}",
            repo_id=RESULTS_REPO, repo_type="dataset",
            commit_message=f"add {STAGE} run (arXiv 2508.18741 reproduction)")
        log(f"pushed {WORK} -> hf://datasets/{RESULTS_REPO}/runs/{STAGE}")
    else:
        log("HF_TOKEN not set; skipping push (outputs would be lost)")

    log(f"WRAPPER DONE stage={STAGE} overall_ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
