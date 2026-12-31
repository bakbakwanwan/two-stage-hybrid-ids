# Reproduction guide · 실험 재현 가이드

Run all commands from the repository root. Keep the archived CSV files under `results/` unchanged. Fresh outputs are written to `runs/`. 한국어 설명은 각 단계에 함께 표기했다.

## 1. Verify aggregates · 집계 결과 검증

```bash
python scripts/verify_results.py
python scripts/generate_figures.py
```

Python 3.11+ suffices. Table 9 uses mean Recall and FPR and the median of the five seed-level p95 values. Full-set metrics come from TN, FP, FN and TP. An empty Precision means no predicted attacks. Net correction equals improved minus worsened. Fig. 5 uses UNKNOWN divided by requests for each input condition. Timing columns are archived measurements.

Table 9는 5개 seed의 Recall과 FPR은 평균으로, p95 Latency는 중앙값으로 집계한다. 유보군에서 1차 판정 오류를 포착한 비율은 전체 FP와 FN의 합을 분모로 한다. S2 신뢰도 기반 유보군의 공격은 175,071건이며, 기존 FP 1건까지 포함한 포착 오류는 175,072건이다. 추가 시간은 검색 및 요청 시간의 합을 전체 평가 표본 수로 나눈 값이다.

## 2. Environment and data · 환경과 데이터

The integrated evaluations used one GPU per instance. S1 used an RTX 4090 (24 GB, peak 4,748 MiB), S2 an RTX 6000 Ada (48 GB, peak 4,728 MiB). The S1 and S2 workloads were 3,280 and 357,584 requests respectively. Use a clean Python 3.12 environment for the experiment dependencies. The optional six-model comparison also needs CUDA-enabled PyTorch for FT-Transformer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py --download
python scripts/prepare_data.py --cti-only
python -m unittest discover -s tests
```

On Windows activate with `.venv\Scripts\Activate.ps1`. The first preparation command downloads the [DistriNet archive](../configs/dataset.json) and checks its SHA-256 and the five CSV hashes. For manual preparation put monday.csv through friday.csv under `data/raw/` and omit `--download`. The second command retrieves ATT&CK 20.1, CAPEC 3.9 and four pinned tokenizer files. These tokenizers determine passage boundaries. Retrieval uses BM25 over 466 passages with maximum score per parent document. Verify the hashes in [retrieval.yaml](../configs/retrieval.yaml). See [CTI notices](../data/cti/).

첫 명령은 82개 특성이 유한한 2,099,971건을 남기고 Attempted 표본을 정상으로 처리한다. S1은 같은 특성의 레이블이 충돌하는 그룹을 제외한 뒤 그룹별 대표 1건을 선택한다. S2는 월~수요일 학습, 목요일 검증, 금요일 평가로 분할하며 중복 플로우를 유지한다. 두 번째 명령은 문서 232건을 검색 구간으로 나누고 체크섬을 검사한다. 데이터 변경 시 기존 캐시와 실행 결과를 별도로 보관하고 새 작업 폴더에서 실행한다.

## 3. ML comparison · 기계학습 모델 비교

```bash
python -m pip install -r requirements-comparison.txt
python scripts/evaluate_ml.py
```

Use `--model LightGBM` for one model. Each model trains on seeds 42–46. CPU latency uses one thread, 100 warm-up samples and 10,000 measurements per session across five sessions. Runtime depends on hardware. Table 7 records the seven LLM candidates and their eligibility for follow-up. It does not provide a runner for their exploratory screening.

모델별 결과는 `runs/validation_all.csv`에 기록된다. Table 7의 후보별 평가 여부는 [llm.csv](../results/model_selection/llm.csv)에서 확인할 수 있다. 통합 실험에서는 모든 계층을 GPU에 적재할 수 있고 기본 입력에서 JSON 형식이 안정적인 Qwen3-4B를 고정했다.

## 4. Integrated evaluation · 통합 평가

Obtain [Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) and build [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) with CUDA. Match the file SHA-256 against [inference.json](../configs/inference.json). Start a dedicated server in a separate terminal.

```bash
llama-server -m Qwen3-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --alias Qwen3-4B -ngl 99 -c 12288 -np 1 --seed 42 --jinja --reasoning off --no-context-shift
```

```bash
python scripts/run_experiment.py --split stratified
python scripts/run_experiment.py --split chronological
```

The confidence margin is calibrated on validation scores at a target deferral rate of 0.5%. The test set is never used to tune the margin. The runner checks baseline counts before inference. S2 reuses the same responses for flows shared by the two policies. The two prompt conditions are logged separately even if retrieval returns no document. UNKNOWN and invalid labels preserve the gate decision.

실행 중단 후 같은 환경에서 동일 명령을 실행하면 저장된 응답을 재사용한다. 모델, 입력, 프롬프트를 변경할 때는 기존 실행 폴더를 옮겨 두어야 한다. `runs/<split>/<policy>/`의 metrics, routing, paired, inference CSV를 같은 경로의 `results/` 자료와 대조한다. 하드웨어와 추론 엔진에 따라 지연 시간 및 응답이 달라질 수 있다. 원본 모델과 데이터가 필요한 전체 실행은 집계 검증과 별도다.
