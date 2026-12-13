# Soft Bellman Residual Minimization · arXiv 2508.18741v3

**Verdict: verified for the selected statistical scaling claim.** The research agent for this paper was **ML Intern**. The experiments ran on Hugging Face CPU Jobs; no GPU was needed.

The paper studies how a learning method's error changes as the number of examples grows. For its 5-state, 3-action soft MDP, the paper reports that excess population MSBE falls approximately as `1/n`. In the headline H=16 i.i.d. setting, its fitted slope is −1.00 with a 95% interval of [−1.05, −0.95]. Our seed-0 replay matched the authors' saved raw results to numerical precision. An independent seed-1 run rejected the slower `1/√n` alternative across every tested width and data regime. At the largest sample size, optimization error made some seed-1 intervals narrowly miss −1; a separately labeled 80,000-step follow-up brought the H=16 and H=32 intervals back across −1.

| Check | Paper | Our result |
| --- | --- | --- |
| H=16 i.i.d. fitted slope, 95% interval | −1.00 [−1.05, −0.95] | Seed-0 replay: −1.001 [−1.048, −0.954] |
| Independent H=16 i.i.d. run | — | Seed 1: −0.959 [−0.998, −0.920] |
| Follow-up at larger optimization budget | — | Seed 1, merged H=16 fit: −0.9945 [−1.0319, −0.9574] |

The follow-up uses `T=80,000` at `n ∈ {3200, 6400}` and is **outside the main paper setting**. Its merged fit replaces only those two high-`n` seed-1 points. These checks support the selected scaling claim; they do not verify every theorem or experiment in the paper.

## Run and inspect

- [`protocol.md`](protocol.md) records the paper settings, pinned author revision, data regimes, metric, deviations, and integrity checks.
- [`runner_seed2.py`](runner_seed2.py) is the provenance-recording runner for an additional independent seed; [`verify.py`](verify.py) independently recomputes the claim checks from downloaded raw artifacts. [`requirements.txt`](requirements.txt) pins the software used by the wrapper.
- [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) resolve dependencies for future reruns. The lock was generated after the reported Jobs and does not claim to record their complete environments.
- The [results dataset](https://huggingface.co/datasets/bhanu13/2508.18741-soft-brm-results) hosts the raw per-repetition outputs, analysis, logs, and run evidence. Those files are intentionally not copied into GitHub.
- [Paper](https://arxiv.org/abs/2508.18741v3) · [authors' code at the pinned revision](https://github.com/jajajang/soft-brm-stability/tree/9694ceb6a0213187a74880d7ace3773975bb3f95).

The seed-0 replay checks reproducibility of the released result; seed 1 is the independent test on the same fixed MDP. The main-paper runs used 40,000 optimization steps. The 80,000-step follow-up is reported separately.

## Live Hugging Face Space

https://huggingface.co/spaces/bhanu13/2508.18741-soft-brm-repro

The [Space page source](space/index.html) presents the interactive slope chart, result tables, and caveats on one page.
