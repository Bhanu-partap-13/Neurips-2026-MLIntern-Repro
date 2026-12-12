"""Independent metric recomputation for the 2508.18741 reproduction.

Recomputes, from OUR raw JSONL outputs only (never from author summary files):
  - per-config n x excess MSBE (mean +/- SE over 50 repetitions)
  - fitted log-log slopes (OLS of log(mean) on log n, n >= 200)
  - 95% bootstrap CIs (4000 resamples, percentile method, seed 0 -- same protocol
    as the authors' analyze.py, but implemented independently here)
  - the same for the exact empirical minimizer (oracle)
Then checks the event claim card's criteria and prints a verification table.

Usage:
  python verify.py --iid runs/seed0/results_iid_seed0.jsonl --traj runs/seed0/results_traj_seed0.jsonl \
      --label seed0 --out verification_seed0.json
Extra (optional) follow-up file merges T=80000 results for slope reporting:
  python verify.py --iid runs/seed1/results_iid_seed1.jsonl --traj runs/seed1/results_traj_seed1.jsonl \
      --followup runs/t80k_followup/results_iid_seed1_T80000.jsonl --label seed1 --out verification_seed1.json
"""

import argparse
import json

import numpy as np

NS_FIT_MIN = 200
N_BOOT = 4000
BOOT_SEED = 0

# Paper Table 6 / Appendix E reference values (from arXiv 2508.18741v3, p.28)
PAPER = {
    ("iid", 8): {"slope": -0.97, "ci": [-1.01, -0.92]},
    ("iid", 16): {"slope": -1.00, "ci": [-1.05, -0.95],
                  "n_msbe": {100: 0.834, 200: 0.440, 400: 0.393, 800: 0.412,
                             1600: 0.385, 3200: 0.396, 6400: 0.443}},
    ("iid", 32): {"slope": -1.01, "ci": [-1.04, -0.97]},
    ("trajectory", 16): {"slope": -0.99, "ci": [-1.03, -0.94]},
    ("oracle", "iid"): {"slope": -1.06, "ci": [-1.11, -1.02]},
}


def load_rows(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def final_msbe(row):
    T = str(row["config"]["checkpoints"][-1])
    return np.asarray(row["msbe"][T], dtype=float)


def slope_ci(ns, samples, n_boot=N_BOOT, seed=BOOT_SEED):
    """OLS slope of log(mean) on log(n); percentile bootstrap over repetitions within each n."""
    rng = np.random.default_rng(seed)
    x = np.log(np.asarray(ns, dtype=float))
    y = np.log([np.nanmean(s) for s in samples])
    slope = float(np.polyfit(x, y, 1)[0])
    boots = []
    for _ in range(n_boot):
        yb = []
        for s in samples:
            s = np.asarray(s, dtype=float)
            s = s[~np.isnan(s)]
            yb.append(np.log(np.mean(rng.choice(s, size=len(s)))))
        boots.append(np.polyfit(x, yb, 1)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return slope, float(lo), float(hi)


def summarize(rows, data):
    table = {}
    for r in rows:
        c = r["config"]
        if c["data"] == data:
            table[(c["width"], c["n"])] = r
    out = {}
    for H in sorted({k[0] for k in table}):
        ns = sorted(n for (h, n) in table if h == H)
        msbe = [final_msbe(table[(H, n)]) for n in ns]
        oracle = [np.asarray(table[(H, n)]["oracle_msbe"], dtype=float) for n in ns]
        sel = [i for i, n in enumerate(ns) if n >= NS_FIT_MIN]
        s_msbe = slope_ci([ns[i] for i in sel], [msbe[i] for i in sel])
        s_orc = slope_ci([ns[i] for i in sel], [oracle[i] for i in sel])
        out[H] = {
            "n": ns,
            "msbe_mean": [float(np.mean(v)) for v in msbe],
            "msbe_se": [float(np.std(v, ddof=1) / np.sqrt(len(v))) for v in msbe],
            "n_x_msbe": [float(n * np.mean(v)) for n, v in zip(ns, msbe)],
            "n_x_msbe_se": [float(n * np.std(v, ddof=1) / np.sqrt(len(v))) for n, v in zip(ns, msbe)],
            "msbe_slope": list(s_msbe),
            "oracle_n_x_msbe": [float(n * np.nanmean(v)) for n, v in zip(ns, oracle)],
            "oracle_nan": [int(np.isnan(v).sum()) for v in oracle],
            "oracle_slope": list(s_orc),
        }
    return out


def check_claim(summ_iid, summ_traj, label):
    """Event claim-card checks. Returns (checks, all_pass)."""
    checks = []

    def interval_props(slope, lo, hi):
        contains_m1 = lo <= -1.0 <= hi
        excludes_half = hi < -0.5
        return contains_m1, excludes_half

    h16 = summ_iid.get(16)
    if h16:
        s, lo, hi = h16["msbe_slope"]
        c1, c2 = interval_props(s, lo, hi)
        checks.append({"check": f"[{label}] H=16 iid slope interval contains -1",
                       "value": [round(s, 3), round(lo, 3), round(hi, 3)], "pass": c1})
        checks.append({"check": f"[{label}] H=16 iid slope interval excludes -1/2",
                       "value": [round(s, 3), round(lo, 3), round(hi, 3)], "pass": c2})
        nx = {n: v for n, v in zip(h16["n"], h16["n_x_msbe"]) if n >= 200}
        rng_ok = all(0.30 <= v <= 0.60 for v in nx.values())
        no_trend = max(nx.values()) < 1.0
        checks.append({"check": f"[{label}] n x excess MSBE stable for n>=200 (paper range 0.385-0.443)",
                       "value": {str(k): round(v, 3) for k, v in sorted(nx.items())},
                       "pass": rng_ok and no_trend})
    for data, summ in (("iid", summ_iid), ("trajectory", summ_traj)):
        for H, e in sorted(summ.items()):
            s, lo, hi = e["msbe_slope"]
            _, excl = interval_props(s, lo, hi)
            checks.append({"check": f"[{label}] {data} H={H} slope interval excludes -1/2",
                           "value": [round(s, 3), round(lo, 3), round(hi, 3)], "pass": excl})
    return checks, all(c["pass"] for c in checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", required=True)
    ap.add_argument("--traj", default=None)
    ap.add_argument("--followup", default=None,
                    help="optional T=80000 jsonl; merged over the iid rows for reporting only")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    iid_rows = load_rows(args.iid)
    traj_rows = load_rows(args.traj) if args.traj else []
    summ_iid = summarize(iid_rows, "iid")
    summ_traj = summarize(traj_rows, "trajectory") if traj_rows else {}

    result = {"label": args.label, "iid": summ_iid, "trajectory": summ_traj}

    if args.followup:
        fu_rows = load_rows(args.followup)
        # Replace the T=40000 (n in {3200,6400}, H in {16,32}) rows with the T=80000 ones
        # ONLY for the clearly-labeled follow-up slope, never for the main results.
        merged = [r for r in iid_rows
                  if not (r["config"]["data"] == "iid" and r["config"]["width"] in (16, 32)
                          and r["config"]["n"] in (3200, 6400))]
        merged += [r for r in fu_rows if r["config"]["data"] == "iid"]
        result["iid_T80000_followup"] = summarize(merged, "iid")

    checks, all_pass = check_claim(summ_iid, summ_traj, args.label)
    result["claim_checks"] = checks
    result["all_pass"] = bool(all_pass)

    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)

    print(f"=== verification [{args.label}] ===")
    for data, summ in (("iid", summ_iid), ("trajectory", summ_traj)):
        for H, e in sorted(summ.items()):
            s, lo, hi = e["msbe_slope"]
            print(f"{data:10s} H={H:2d} slope {s:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"(paper {PAPER.get((data, H), {}).get('slope', 'n/a')})")
            print("  n x msbe:", {n: round(v, 3) for n, v in zip(e["n"], e["n_x_msbe"])})
        if summ:
            H0 = sorted(summ)[0]
            s, lo, hi = summ[H0]["oracle_slope"]
            print(f"{data:10s} oracle slope {s:+.3f} [{lo:+.3f}, {hi:+.3f}]  (paper -1.06 [-1.11, -1.02])")
    for c in checks:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"] + f"  {c['value']}")
    print(f"ALL CLAIM CHECKS {'PASS' if all_pass else 'DO NOT ALL PASS'}")


if __name__ == "__main__":
    main()
