# Protocol — Reproduction of arXiv 2508.18741v3
**"Statistical Complexity of Soft Bellman Residual Minimization"** (Kang & Jang)
Event: NeurIPS 2026 ML Intern Repro · CPU-only · replaces our discontinued MemSkill (2602.02474) submission.

This document separates (A) paper settings, (B) author-code defaults at the pinned commit, and (C) our intended settings. Every deviation is listed in §C.5.

## A. Paper settings (primary source: arXiv 2508.18741v3, §4 + Appendix E, Tables 5–6, p. 27–28)

### A.1 MDP construction
- |S| = 5 states, |A| = 3 actions; discount β = 0.9; softmax temperature η = 1.
- Rewards ~ Unif[0, 1]; transitions P(·|s,a) = ½δ_s + ½ p_{s,a} with p_{s,a} ~ Dirichlet(1), fixed seed.
- Uniform behavior policy; μ = stationary state–action distribution (min mass 0.046; trajectory state-chain second eigenvalue modulus 0.59).
- One-hot features (no learned feature map): Q_w maps one-hot state → A outputs; ζ_v maps one-hot state–action → scalar. Width-H softplus units, NTK parameterization (output layer scaled H^−1/2), standard Gaussian init, output biases at the constant value scale. One-hot nets are realizable and the auxiliary class contains the conditional means, so R(w*) = 0 and population MSBE of the SGDA output **is** the excess MSBE.

### A.2 Experimental design
- n ∈ {100, 200, 400, 800, 1600, 3200, 6400}; fits use n ≥ 200 (n = 100 excluded: some datasets miss a state–action pair).
- 50 repetitions per (n, H); H ∈ {8, 16, 32}.
- Two data regimes: (i) n i.i.d. transitions from μ⊗P; (ii) one stationary trajectory of length n.
- Neighbor dataset D^(i) replaces a uniformly chosen z_i by an independent copy z̃_i ~ μ⊗P; coupled runs share initialization and minibatch index sequence.

### A.3 SGDA hyperparameters
- Minibatch B = 32 (with-replacement uniform indices).
- Stepsize η_t = 400/(2000 + t); dual stepsize = κ_v·η_t with κ_v = 2.
- T = 40,000 steps; checkpoints {5000, 10000, 20000, 40000}.

### A.4 Metrics
- Excess population MSBE computed **exactly in closed form** over the 15 state–action pairs: E_μ[(TQ − Q)²], TQ = r + β·E_P[V_Q(s')], V_Q = η·logsumexp(Q/η).
- Reference baseline: population MSBE of the exact empirical minimizer (tabular fixed point of the empirical soft Bellman operator, 3000 fixed-point iterations; NaN if an (s,a) pair is unseen).
- Slope: least-squares fit of log(mean excess MSBE) on log n over n ≥ 200; 95% bootstrap CI over repetitions.

### A.5 Reported numbers (Table 6, p. 28; verified byte-identical to author `appendix_E.tex` at pinned commit)
- n × excess MSBE, H = 16 iid: 0.834 ± 0.127 (n = 100), then **0.440, 0.393, 0.412, 0.385, 0.396, 0.443** for n = 200…6400 → range **[0.385, 0.443]**.
- Slopes (n ≥ 200), 95% bootstrap CI:
  - H = 8 iid: **−0.97 [−1.01, −0.92]**
  - **H = 16 iid: −1.00 [−1.05, −0.95]** ← headline
  - H = 32 iid: −1.01 [−1.04, −0.97]
  - H = 16 trajectory: −0.99 [−1.03, −0.94]
  - exact empirical minimizer: −1.06 [−1.11, −1.02]
- Table 5 (n × ε_T^w stability): slopes −1.08, −1.05, −1.07, −1.01 for H = 8/16/32/traj.
- Paper caveats: ε_T^w changes ≤ 15% between T = 20k and T = 40k; SGDA output within 10% of exact empirical minimizer for 200 ≤ n ≤ 3200, within 33% at n = 6400 ("residual optimization error becomes visible"); n × gen gap ∈ [0.34, 0.45] for n ≥ 200.
- Theory: Theorem 5 gives E[R(ŵ^(T)) − R(w*)] ≤ C_opt·d₁/(d₂ + T) + C_stat/n → n^−1; the n^−1/2 comparison is the rate of prior convex–concave SGDA bounds (Wang et al. 2022, paper Table 4).

### A.6 Event claim card (hf.co/spaces/Neurips-2026-MLIntern-Repro/papers#2508.18741, read 2026-12-11)
- Claim: slope −1.00 [−1.05, −0.95] for H = 16 iid, n×MSBE ∈ [0.385, 0.443], and every width/regime slope interval excludes −1/2.
- Falsified if: 95% interval excludes −1 or includes −1/2 for H = 16 iid, or n×MSBE grows steadily with n.
- Authors report ~1 hour on 2 CPU cores for the full numerical study.

## B. Author-code defaults (jajajang/soft-brm-stability @ 9694ceb6a0213187a74880d7ace3773975bb3f95)

- 14 files; experiment in `brm_stability.py` (426 lines), analysis in `analyze.py` (192 lines). **No requirements.txt**; pure numpy + matplotlib; Python ≥ 3.10 syntax.
- CLI (verified by reading `main()` at the pinned commit):
  `--widths` (default [8,16,32]) · `--ns` (default [100,…,6400]) · `--reps` (50) · `--T` (40000) · `--act` (softplus) · `--data` (iid|trajectory) · `--out` · `--seed` (0) · `--procs` (2).
- **RNG details (critical)**:
  - MDP is always built with `make_mdp(seed=0)` regardless of `--seed`; `--seed` only shifts per-config seeds to `seed + 1000·H + n`. So seed-0 replay reproduces saved results; seed 1 = independent repetitions **on the same MDP**.
  - One RNG stream (`np.random.default_rng(cfg.seed)`) drives, in order: dataset draws, neighbor index/copy, network init, minibatch indices. Runs vectorized over R = 2·reps with D and D^(i) interleaved.
- Checkpoints: main() keeps {5000, 10000, 20000, 40000, 80000} ∩ {c ≤ T}.
- Saved author raw results (seed 0) are in-repo: `results_iid.jsonl` (21 configs), `results_traj.jsonl`, `constants_H16_n800.json`, author `summary.json` (H=16 iid slope −1.001 [−1.048, −0.954]).
- `analyze.py`: `slope_ci` uses n_boot = 4000, seed 0, **percentile method** (2.5/97.5), resampling repetitions within each n; slope is least-squares of log(mean) on log n. **Writes `summary.json`, `tables.tex`, plots into CWD** — must be run from our own output directories.
- Known cosmetic bug: dead line in main() (`T = res["config"]["T"]` immediately overwritten). Not touched.

## C. Our intended settings

### C.1 Runs
| Stage | Command (author code unmodified) | Purpose |
|---|---|---|
| Seed-0 replay | `python3 brm_stability.py --widths 8 16 32 --data iid --seed 0 --out results_iid_seed0.jsonl --procs 8` then `--widths 16 --data trajectory --seed 0 --out results_traj_seed0.jsonl --procs 8` | Bit-replay of author saved results; integrity check vs in-repo `results_iid.jsonl`/`results_traj.jsonl` |
| Seed-1 independent | same commands with `--seed 1` | Independent evidence (authors' saved results use seed 0, so seed-0 alone is not independent) |
| Analysis | `python3 analyze.py` run from our own per-run output dirs | Recompute slopes, CIs, tables from our raw output |
| T=80k follow-up (**contingency only**) | `--seed 1 --widths 16 32 --ns 3200 6400 --T 80000 --data iid` | Only if a seed-1 interval narrowly excludes −1; labeled as follow-up outside the main paper setting (paper itself documents 33% residual optimization error at n = 6400) |

### C.2 Environment
- HF CPU Job, `cpu-upgrade` flavor (8 vCPU, 32 GB), **no GPU**. Image `python:3.12`.
- Dependencies pinned: numpy == 2.5.5, matplotlib == 3.11.2 (upstream has no requirements.txt; these are the versions the reference participant validated end-to-end at this commit — pinned for reproducibility, documented here as an intentional older pin).
- Source fetched as the GitHub tarball of commit 9694ceb6a0213187a74880d7ace3773975bb3f95 (no git needed); SHA-256 of the tarball recorded.
- `OMP_NUM_THREADS=1` for bitwise-stable numpy across runs (reference found seed-0 rerun matches saved author results to ~1e-12 on x86 with this).

### C.3 Provenance (our wrapper records, per run)
Command lines, pinned commit, dependency versions (pip freeze), Python/OS versions, start/end wall-clock times, exit codes, per-config seconds, output file locations and SHA-256 hashes, job IDs, and hardware flavor.

### C.4 Integrity checks
1. Seed-0: per-repetition diff of our output vs author `results_iid.jsonl`/`results_traj.jsonl` — expect max abs diff ≤ 1e-12.
2. Recompute every reported number (n × excess MSBE mean ± SE, slopes, bootstrap CIs) from our own raw JSONL with an independent analysis script, and cross-check against author `analyze.py` output.
3. Claim checks: (a) H=16 iid slope interval contains −1 and excludes −1/2; (b) n × excess MSBE ∈ ~[0.385, 0.443] for n ≥ 200; (c) every width/regime interval excludes −1/2.

### C.5 Deviations from author defaults
1. `--procs 8` instead of default 2 (parallelism only; per-config RNG is independent of worker count). Same deviation the reference participant made and validated.
2. We add seed 1 (independent repetition set on the same MDP). Seed-0 replay alone is not independent evidence.
3. T = 80,000 follow-up run **only if** a seed-1 interval narrowly misses −1; labeled as outside the main paper setting.
4. Pinned numpy/matplotlib (authors ship none). Author experiment code itself is run **unmodified** at the pinned commit.
5. Analysis is run from our own directories so author in-repo `summary.json` is never overwritten.

### C.6 Cost ceiling
- cpu-upgrade = $0.03/h. Reference planning estimate (not our measurement): ~16 min per seed set, ~35 min for the full per-seed sweep on 8 vCPU; T=80k check ~15 min.
- Plan: seed-0 job (timeout 3h → worst-case hold $0.09, expected ≈ $0.02), seed-1 job (same), contingency T=80k job (timeout 2h → hold $0.06). Total worst-case ≈ $0.24; expected actual ≈ $0.05.
