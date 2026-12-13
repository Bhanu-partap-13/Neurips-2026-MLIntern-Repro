# Chess LLM Generalization · arXiv 2601.16823

**Verdict: verified for the main familiar versus unusual position gap, with a provider-label caveat.**

The paper tests whether language models can make legal moves in familiar chess positions and in unusual but legal positions. Our Hugging Face Job recomputed Figure 4's rates from the authors' released, scored predictions: 500 moves for each model and position condition. The rules of chess were the same in every condition. This is an **artifact replay**, not a new query to the commercial models.

## Reproduce and inspect

- `reproduce.py` is the end-to-end evaluation script. Its PEP 723 header and `environment.json` document the software environment.
- `pyproject.toml` and `uv.lock` resolve the dependencies for future reruns. The lock was generated after the reported Job and is not a record of that Job's complete environment.
- The [paper-versus-replay comparison](https://huggingface.co/spaces/bhanu13/2601.16823-chess-repro/blob/main/comparison.csv) and [machine-readable verdict](https://huggingface.co/spaces/bhanu13/2601.16823-chess-repro/blob/main/results.json) are hosted on Hugging Face.
- The [Hugging Face Space](https://huggingface.co/spaces/bhanu13/2601.16823-chess-repro) hosts the interactive explainer, research report, and figures.
- The [Hugging Face results dataset](https://huggingface.co/datasets/bhanu13/2601.16823-chess-results) holds complete outputs and logs, including failed attempts. The [agent trace dataset](https://huggingface.co/datasets/bhanu13/2601.16823-chess-agent-trace) documents the research session.
- [Paper](https://arxiv.org/abs/2601.16823v3) · [authors' code at the evaluated revision](https://github.com/leonardpleiss/chess_llm_generalization/tree/d3691b0d03b140a23edb880951d708014227fa87) · [final Job](https://huggingface.co/jobs/bhanu13/6b118c1beac0109646ac4d73).

The released Claude and Gemini series match the paper's two series as a set, but their labels disagree with the paper prose. We kept the released metadata labels and disclose this discrepancy. These results refer to paper v3.

## Live Hugging Face Space

https://huggingface.co/spaces/bhanu13/2601.16823-chess-repro

The [Space page source](space/index.html) includes the one-model-at-a-time chart and its figure assets.
