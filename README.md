# Two-Stage Hybrid IDS

**English** · [한국어](README.ko.md)

A LightGBM classifier defers selected network flows to Qwen3-4B. We compare the same flows with and without retrieved cyber threat intelligence (CTI), then measure how the second decision affects detection across the full test set.

![Fast Gate, selective deferral and Deep Guard](figures/fig01_framework.svg)

## Verify the report

From the repository root, use Python 3.11 or newer. These commands need no GPU, network access or third-party packages.

```bash
python scripts/verify_results.py
python scripts/generate_figures.py
```

The first command checks the 30 validation runs, recalculates test metrics for 15 conditions and verifies six paired comparisons. The second writes Fig. 4 and Fig. 5 to `runs/figures/`. See the [reproduction guide](docs/reproduction.md) for data preparation, model training and inference.

## Attack F1 on the full test set

| Split | Deferral | Deferred / total | Fast Gate | All benign | All attack | LLM only | CTI + LLM |
|:--|:--|--:|--:|--:|--:|--:|--:|
| S1 · stratified | Confidence | 1,640 / 343,040 | 99.87% | 99.09% | 99.23% | 99.45% | 99.68% |
| S2 · chronological | Random | 2,737 / 547,557 | 0.00% | 0.00% | 0.99% | 0.16% | 0.92% |
| S2 · chronological | Confidence | 176,954 / 547,557 | 0.00% | 0.00% | 81.07% | 24.89% | 76.50% |

Only deferred decisions change. On S1, adding CTI prevented 262 errors relative to the LLM alone, yet the pipeline made 210 more errors than Fast Gate. On S2, 175,071 of the 176,954 confidence-deferred flows were attacks. Assigning every deferred flow to attack yielded the highest F1. The two S2 policies also had very different workloads.

## Report materials

| Report | Files |
|:--|:--|
| Tables 3–4 and Figs. 1–3 | [CTI retrieval and prompts](src/hybrid_ids/deep_guard/), [figures](figures/) |
| Tables 5–6 | [Data preparation](src/hybrid_ids/data/), [settings](configs/), [environment](docs/reproduction.md) |
| Tables 7–9 | [Candidate assessment and ML runs](results/model_selection/), [decision methods](src/hybrid_ids/evaluation/metrics.py) |
| Tables 10–13 and Figs. 4–5 | [Stratified](results/stratified/), [chronological](results/chronological/) |

Table 7 summarizes reported candidate screening. The integrated runner uses Qwen3-4B only. Raw flows, per-flow responses and weights are external. The published aggregates can be checked independently of the training and inference environment.
