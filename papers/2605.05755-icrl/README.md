# Transformer In-Context RL · arXiv 2605.05755

**Verdict: verified for the selected Table 1 / Appendix K.2 claim.**

We retrained from scratch on Hugging Face Jobs. At K=5,000, all four effective blocks for SARSA and Actor-Critic reached absolute cosine similarity at least 0.9999924 across five seeds. The selected metric increased with K. This verifies the stated claim and is not a claim that all results in the paper were reproduced.

## Reproduce and inspect

- `run_repro.py` is the end-to-end training and evaluation script; `check_rerun.py` checks saved artifacts after downloading them from Hugging Face (set `REPRO_ARTIFACTS_DIR` to the folder containing `results/`). `requirements.txt` pins the Job environment.
- `pyproject.toml` and `uv.lock` resolve dependencies for future reruns, including the PyTorch CPU index. The lock was generated after the reported Job and is not a record of that Job's complete environment.
- The [results dataset](https://huggingface.co/datasets/bhanu13/2605.05755-icrl-results) holds the results, full logs, checkpoints, and the [sanitized agent trace](https://huggingface.co/datasets/bhanu13/2605.05755-icrl-results/blob/main/agent_trace/lor_session_2605_05755.jsonl). These run artifacts are not mirrored here.
- The [reproduction and explainer Space](https://huggingface.co/spaces/bhanu13/2605.05755-icrl-repro) explains the finding with an interactive page.
- [Paper](https://arxiv.org/abs/2605.05755) · [training Job](https://huggingface.co/jobs/bhanu13/6b18e81f126924c4c85243c8).

The experiment targets the selected Table 1 claim. Its absolute cosine metric permits a sign-symmetric parameter solution, so sign flips alone are not a failure.

## Live Hugging Face Space

https://huggingface.co/spaces/bhanu13/2605.05755-icrl-repro

The [Space page source](space/index.html) includes the four-view Table 1 chart and its figure data. The live Space remains the published version.
