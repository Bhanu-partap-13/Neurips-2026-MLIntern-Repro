# RecursiveMAS · arXiv 2604.25917

**Verdict: valid small pilot; paper's Table 2 claim remains inconclusive.**

RecursiveMAS lets a Planner, Critic, and Solver pass compact internal signals. The paper's trained Light system reports 77.8% versus 69.1% on MATH500 and 37.4% versus 29.3% on MBPP+ for latent versus text communication. Our released-checkpoint pilot tested only five examples from each dataset at seed 0: MATH500 5/5 versus 4/5, MBPP+ 2/5 versus 2/5. Token savings were not measured. The pilot checkpoints are not the task-specific trained systems used for Table 2.

## Reproduce and inspect

- `scripts/run_pilot.py` is the end-to-end pilot runner. `scripts/evaluate_*.py` and `aggregate_results.py` score and summarize predictions; `configs/` holds the recorded settings.
- [`results.json`](results.json) separates the paper's Table 2 numbers from the smaller validated pilot and records the inconclusive verdict.
- `pyproject.toml` and `uv.lock` resolve dependencies for future reruns. The lock was generated after the reported Job; the exact executed Torch and Transformers versions remain unknown.
- The [Hugging Face Space](https://huggingface.co/spaces/bhanu13/2604.25917-recursivemas-repro) explains the method and separates paper and pilot results.
- The [results dataset](https://huggingface.co/datasets/bhanu13/2604.25917-recursivemas-results/tree/main/runs/pilot10-s0-v2) holds 20 task-arm predictions, traces, aggregate, integrity report, and logs. The [validated Job](https://huggingface.co/jobs/bhanu13/6b1559b95f905d9800607345) is the run record.
- [Paper](https://arxiv.org/abs/2604.25917) · [authors' code](https://github.com/RecursiveMAS/RecursiveMAS).

The environment record does not capture the exact executed Torch and Transformers versions, and the available research-agent note is partial. We do not claim a full trained reproduction.

## Live Hugging Face Space

https://huggingface.co/spaces/bhanu13/2604.25917-recursivemas-repro

The [Space page source](space/index.html) includes the switchable communication diagram and inline pilot evidence.
