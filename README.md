# NeurIPS 2026 ML Intern · Paper Reproductions

| Paper | Live Hugging Face Space | Research agent | Verdict |
| --- | --- | --- | --- |
| [Chess LLM Generalization](papers/2601.16823-chess/README.md) · [arXiv:2601.16823](https://arxiv.org/abs/2601.16823) | [Explore Chess](https://huggingface.co/spaces/bhanu13/2601.16823-chess-repro) | Lor | **Verified** · released-prediction replay |
| [AgentCollabBench](papers/2605.08647-agentcollabbench/README.md) · [arXiv:2605.08647](https://arxiv.org/abs/2605.08647) | [Explore message propagation](https://huggingface.co/spaces/bhanu13/2605.08647-agentcollab-repro) | Lor | **Inconclusive** · 25-task pilot |
| [RecursiveMAS](papers/2604.25917-recursivemas/README.md) · [arXiv:2604.25917](https://arxiv.org/abs/2604.25917) | [Explore agent communication](https://huggingface.co/spaces/bhanu13/2604.25917-recursivemas-repro) | Lor | **Inconclusive** · valid 10-example pilot |
| [Transformer In-Context RL](papers/2605.05755-icrl/README.md) · [arXiv:2605.05755](https://arxiv.org/abs/2605.05755) | [Explore in-context RL](https://huggingface.co/spaces/bhanu13/2605.05755-icrl-repro) | Lor | **Verified** · selected claim |
| [Soft Bellman Residual Minimization](papers/2508.18741-soft-brm/README.md) · [arXiv:2508.18741](https://arxiv.org/abs/2508.18741) | [Explore the statistical result](https://huggingface.co/spaces/bhanu13/2508.18741-soft-brm-repro) | ML Intern | **Verified** · selected statistical claim |

We tested selected claims from five papers using Hugging Face infrastructure. Each Space explains the result for readers; each paper folder contains the public code and environment instructions. A **verified** verdict applies only to the claim and setup described in that paper's README. It does not mean that every experiment in the paper was reproduced.

## How to explore a reproduction

1. Open a **Space** above for the question, method, figures, and plain-language verdict.
2. Open its **paper folder** for the runner, pinned settings, and limitations.
3. Follow the paper README's links to the Hugging Face Job and results dataset to inspect outputs, logs, and research-agent trace where available.

## Repository layout

```text
papers/
  2601.16823-chess/           Released-prediction evaluation
  2605.08647-agentcollabbench/ Message-propagation pilot
  2604.25917-recursivemas/    Latent-versus-text pilot
  2605.05755-icrl/            Training and claim verification
  2508.18741-soft-brm/        Statistical reproduction and checks
```

This repository keeps source code, small fixed manifests, configuration, documentation, and each Space's page source in its paper folder under `space/`. The live Spaces, large results, full logs, checkpoints, and agent traces are hosted on Hugging Face and linked from the paper READMEs. The archived MemSkill project is outside this five-paper submission.

## Reproducibility and interpretation

The experiments use different levels of evidence. Chess replays the authors' released predictions; AgentCollabBench and RecursiveMAS are small pilots; In-Context RL retrains the selected setup; Soft BRM checks the reported statistical scaling with independent runs. Read each paper's limitations before comparing its numbers with the original paper.

No access token is needed to read the public code or results. Running a new Hugging Face Job may require your own credentials and compute budget. Never commit credentials, private configuration, or unsanitized logs.

[NeurIPS 2026 ML Intern reproduction organization](https://huggingface.co/Neurips-2026-MLIntern-Repro)
