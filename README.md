# Two-Stage Hybrid IDS

**English** · [한국어](README.ko.md)

A network intrusion detection framework that sends selected flows from a LightGBM classifier to a language model. We evaluate whether retrieving cyber threat intelligence (CTI) improves the second decision and whether that decision improves the full pipeline.

## Verify the reported results

Run `python verify.py` from the repository root with Python 3.11 or later. No downloads, GPU, or additional packages are required. The script recalculates full-test metrics from confusion counts and checks paired net corrections for 15 conditions. A blank precision value indicates no predicted positives.

| Test set | Routing | Deferred / total | LightGBM F1 | All deferred as attack F1 | LLM F1 | CTI + LLM F1 |
|:--|:--|--:|--:|--:|--:|--:|
| S1 · stratified random | U1 | 1,640 / 343,040 | 99.87% | 99.23% | 99.45% | 99.68% |
| S2 · chronological | U0 | 2,737 / 547,557 | 0.00% | 0.99% | 0.16% | 0.92% |
| S2 · chronological | U1 | 176,954 / 547,557 | 0.00% | 81.07% | 24.89% | 76.50% |

On S1, CTI reduced errors by 262 relative to the LLM alone, but the combined pipeline made 210 more errors than LightGBM. On S2 with U1, CTI reduced errors by 121,443 relative to the LLM alone. Labeling every deferred flow as an attack achieved the highest F1 on that split. The composition of the deferred subset matters when interpreting the gains.

## Method

- **B0** uses LightGBM with 82 features, seed 42 and a decision threshold of 0.5. **B1** assigns attack to every deferred flow. **B2** assigns benign.
- **C0** uses Qwen3-4B (Q4_K_M). **C1** adds the top BM25 CTI match. Unknown or invalid decisions fall back to B0. Non-deferred flows retain B0 predictions.
- **U1** selects flows with |p(attack) − 0.5| at or below a margin calibrated for 0.5% deferral on validation data. The fixed margin deferred 0.48% on S1 and 32.32% on S2. **U0** samples randomly at approximately 0.5% on S2. These policies have different realized workloads.
- **S1** uses a stratified random split. **S2** trains on Monday through Wednesday, validates on Thursday and tests on Friday. The results describe these offline splits only.

## Research materials

| Path | Contents |
|:--|:--|
| [results](results/) | Aggregate metrics, paired comparisons and latency. Use scope `all` and population `full` for S1, and `full_*` columns for S2. |
| [figures](figures/) | Framework, analysis flow and report figures with Korean labels |
| [experiments](experiments/) | Data checks, splits, model training, routing, prompts and evaluation functions |
| [src/stage2/rag](src/stage2/rag/) | CTI corpus and retrieval implementations |
| [configs](configs/) and [knowledge/p1](knowledge/p1/) | Experiment settings, run plan and split metadata |
| [data/cti](data/cti/) | CTI identifiers, manifest and third-party notices |

The source snapshot was selected from revision `07181e05da55`. Original experiment labels S1-A and S2-A correspond to S1 and S2. The [dataset manifest](configs/p0/release.json) records the DistriNet improved CICIDS2017 download and checksums. The [retrieval configuration](configs/stage2/rag.yaml) records ATT&CK and CAPEC versions.

The dependency files document the original environments. The code is provided for inspection and reuse of individual components. Full retraining and inference require external data, model weights and intermediate artifacts. Raw flows, per-flow predictions, local caches and server-specific launchers are excluded. Aggregate verification does not rerun inference.
