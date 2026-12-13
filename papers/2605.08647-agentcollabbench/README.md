# AgentCollabBench · arXiv 2605.08647

**Verdict: inconclusive pilot.**

This paper asks whether an instruction survives as agents pass messages through different team layouts. The RTD metric measures how far a recognizable tracer travels. The paper's Llama 3.1 8B row places converging DAG lowest (0.207). Our 25-task Hugging Face pilot, five tasks per layout, places fully connected lowest (0.200). That ordering change is worth investigating, but this sample cannot establish that the paper is wrong.

## Reproduce and inspect

- `pilot25_hf.py` runs the selected tasks; `sample_manifest.json` fixes the selection. The runner's PEP 723 header is the authoritative environment specification; `requirements.txt` is a local convenience copy.
- `pyproject.toml` and `uv.lock` resolve dependencies for future reruns. The lock was generated after the reported Job and is not a record of that Job's complete environment.
- The [Hugging Face Space](https://huggingface.co/spaces/bhanu13/2605.08647-agentcollab-repro) hosts the interactive layout comparison, report, and figures.
- The [results dataset](https://huggingface.co/datasets/bhanu13/2605.08647-agentcollab-results) contains the pilot outputs and logs. The [research-agent trace dataset](https://huggingface.co/datasets/bhanu13/2605.08647-agentcollab-agent-trace) contains a sanitized Codex session; the separate [model-conversation trace dataset](https://huggingface.co/datasets/bhanu13/2605.08647-agentcollab-trace) records the pilot's model calls.
- [Paper](https://arxiv.org/abs/2605.08647) · [pilot Job](https://huggingface.co/jobs/bhanu13/6b13a0995f905d980058f34e).

The paper's tables also use a structural multi-hop aggregation, so values from different tables must not be treated as interchangeable. The pilot tests only one model and a small task subset.

## Live Hugging Face Space

https://huggingface.co/spaces/bhanu13/2605.08647-agentcollab-repro

The [Space page source](space/index.html) includes the one-diagram layout explorer and inline pilot evidence.
