# QWER

추론 LLM 가중치 양자화 실험 코드와 논문 원고. 저장소 이름은 처음 설계("Quantizing Weights for Efficient Reasoning")에서 왔고,
현재 논문 제목은 **"QWER: Quantized Weights and Errors in Reasoning at Three Bits"** 이다.

## ACL 2027 진단 연구 (브랜치 `acl2027`)

"3비트 양자화의 토큰 증가는 모델·calibration·디코딩 중 무엇에 달렸는가"를 RunPod 에서 판정한다. v1 경로(아래)는 그대로 둔다.
사전 등록 [`docs/preregistration_acl.md`](docs/preregistration_acl.md), 가정 [`docs/acl_assumptions.md`](docs/acl_assumptions.md),
셀 [`configs/acl/plan.yaml`](configs/acl/plan.yaml), 실행 절차 [`runpod/README_runpod.md`](runpod/README_runpod.md),
코드 `qwer/acl/`, `scripts/run_acl.py`, `analysis/acl_*.py`, CPU 시험 `python -m pytest -q tests/acl`.
구조(파이프라인, 코드 지도, 저장 위치): [`docs/architecture.md`](docs/architecture.md).

## 현재 상태 (2026-11-15)

- **논문**: 공개 preprint 는 v1.2(태그 `preprint-v1.2`). `paper/main.tex` 는 v2 원고로, v2 실험(QWER-CL·QWER-BT 의 AIME 2025 평가)을 반영했고 아직 태그 전이다.
- **확장 연구(study)**: `study-4b` 핵심 4셀 + 로짓 패널티 셀 완료. GPTQ W3 는 hard set 에서 −14.7pt (길이가 아니라 판단 오류),
  QWER-CL 은 GPTQ 대비 유의하지 않음(+1.7pt). 설계서: [`docs/study_plan.md`](docs/study_plan.md).
- **새 방법론 파일럿(fork-4b, 완료)**: LoRA 복원은 실패(AIME25 −2.5pt, 잘림 9%→34%). 같은 메모리의 3비트 KV 에서
  분기 민감도로 지킬 층을 고르면 경계층 규칙보다 +16.7pt [+7.5, +26.7] (AIME25, 탐색). 사전 등록: [`docs/fork_plan.md`](docs/fork_plan.md).
- **논문 본 실험(kvq)**: QWER-KV — 분기 기준 KV 층 배분을 4개 모델 × 5개 시험 벤치마크, 비교 규칙 6종, Pareto, 절제, 실측 용량으로 평가.
  사전 등록: [`docs/kvq_plan.md`](docs/kvq_plan.md). 노트북 기본 `RUN` 은 `kvq-4b`. Colab 보안 비밀에 `HF_TOKEN`(GPQA 접근 승인) 필요.

### 실행 이력

| 실행 (`RUN`) | 설정 파일 | 내용 | GPU | 결과 |
|---|---|---|---|---|
| `cl` | `configs/qwen3_4b_cl.json` | QWER-CL 1차 설계와 holdout 관문 | A100 40GB | 관문 미통과 (preprint v1) |
| `diag` | `configs/qwen3_4b_diag.json` | BF16 vs GPTQ W3, AIME 2025 | A100 40GB (첫 세션만 L4) | 정확도 −22.5pt [−35.0, −10.8], 길이 +3.1% (구간이 0 포함) |
| `retry` | `configs/qwen3_4b_retry.json` | QWER-CL 재시도 1회(변형 3개, KL 기준) | A100 40GB | KL 가중 변형이 관문 통과 (holdout KL −6.7%/−7.3%) |
| `v2` | `configs/qwen3_4b_v2.json` | QWER-CL(KL)·QWER-BT(KL) AIME 2025 | A100 40GB (BT Block-AP 만 L4) | CL +6.7pt [−2.5, 16.7] (유의하지 않음), BT −16.7pt (절단 51.7%). 균일 대조군은 사전 규칙으로 생략 |
| `study-*` | `configs/study_*.json` | 확장 연구 (모델 5개 × 양자화 격자) | A100 40GB | `study-4b`: BF16·GPTQ W3·CL(KL)·CL(uniform)·패널티 완료, GPTQ W4 진행 중(26시간 상한에서 정지 예정) |
| `fork-4b` | `configs/fork_qwen3_4b.json` | QWER-Fork (분기 토큰 복원 + KV 비트 배분) | A100 40GB | 판정 미통과(복원 −2.5pt), KV 배분 +16.7pt (AIME25) |
| `kvq-*` | `configs/kvq_*.json` | QWER-KV 본 실험 (모델 4개) | A100 | 준비됨 (미실행) |

결과 원본은 `results/<run_name>/` (문제별 jsonl, 단계별 `metrics.json`, `status.json`).

### 논문 버전

| 버전 | 위치 | 내용 |
|---|---|---|
| v1 | `paper/versions/v1`, 태그 `preprint-v1` | 진단 논문 첫 판 |
| v1.1 | `paper/versions/v1.1`, 태그 `preprint-v1.1` | 제목 변경, LAQuant 비교 수정 |
| v1.2 | `paper/versions/v1.2`, 태그 `preprint-v1.2` | 표 넘침 수정 (Table 3 이 Conclusion 과 겹치던 문제) |
| v2 (원고) | `paper/main.tex` | v2 실험 반영, 하드웨어 기재 정정 (AIME 평가는 모두 A100; `env` 표는 첫 세션 GPU 만 기록) |

## 실행: 노트북 하나로

1. Colab 에서 `QWER.ipynb` 를 열고 GPU 런타임 선택(확장 연구는 A100), 보안 비밀에 `GH_TOKEN`(repo 권한 GitHub 토큰) 추가
2. ① 설정 셀에서 `RUN` 선택:
   `"kvq-4b"`, `"kvq-8b"`, `"kvq-r1-llama-8b"`, `"kvq-phi4-mini"` (논문 본 실험), `"fork-4b"` (파일럿, 완료), `"study-4b"`, `"study-1.7b"`, `"study-phi4-mini"`, `"study-r1-llama-8b"`, `"study-8b"` (확장 연구),
   `"v2"`, `"retry"`, `"diag"`, `"cl"` (4B 실행, 모두 완료), `"main"` (초기 설계), `"smoke"` (R1-Distill-Qwen-1.5B 로 10~20분 시험)
3. **런타임 → 모두 실행**. 세션이 끊기면 다시 **모두 실행**하면 끝난 단위(문제 하나, 층 하나) 다음부터 이어서 진행
4. 설정의 `max_gpu_hours` 에 닿으면 저장 후 멈춘다. 상한을 올리고 다시 실행하면 이어 간다

노트북에는 코드 전체가 들어 있다(실행 시 아래 파일들을 다시 만든다). 코드를 고친 뒤 `python tools/build_notebook.py` 로 노트북을 갱신.

## 구성

| 경로 | 내용 |
|---|---|
| `QWER.ipynb` | 실행 노트북 (설정 + 코드 전체 + 시작·재개, 모니터링). `tools/build_notebook.py` 로 생성 |
| `check_env.py` | GPU·RAM·디스크로 어떤 모델·실험이 가능한지 판단 (`--preset a100-80 --ram 512` 로 다른 장비 가정) |
| `qwer/pipeline.py` | 단계 실행기 (재개, 자동 재시작, GPU 시간 상한, 단계 완료 시 git push) |
| `qwer/monitor.py` | 진행 상황 (현재 단계, 진행률, 시작·종료 예정 시각) |
| `qwer/stages/` | 실행별 단계: `experiments.py`(main·smoke), `cl.py`, `diag.py`, `retry.py`, `v2.py`, `study.py`(확장 연구) |
| `qwer/quant.py` | RTN, GPTQ, AWQ(스케일 탐색 재구현), 토큰 가중 Hessian GPTQ(QWER-CL·QWER-PTQ). 모두 fake-quant |
| `qwer/bt.py` | QWER-BT 학습 (Block-AP → E2E-QP, EfficientQAT 형) |
| `qwer/grading.py`, `qwer/eval_worker.py` | 벤치마크(MATH-500, AIME 2024/2025, HMMT Feb 2025, OpenR1-Math)와 채점, vLLM 생성 작업자 |
| `qwer/analysis.py` | 분석: 문제 단위 짝 부트스트랩, 해결 문제당 토큰의 길이·정확도 분해, Holm 보정 |
| `configs/` | 실행별 설정 (위 실행 이력 표), `demo.json`(GPU 없이 흐름만 시험) |
| `tools/` | `build_notebook.py`, `make_preprint_figures.py`(논문 그림), `estimate_study.py`(확장 연구 GPU 시간·단위 추정) |
| `paper/` | 논문 원고(`main.tex`, `qwer.sty`, `references.bib`), 버전 보관(`versions/`). `paper/` 를 push 하면 Actions 가 `paper/QWER.pdf` 를 다시 만든다 |
| `docs/` | `study_plan.md`(확장 연구 설계서), `literature_survey.md`(초기 문헌 조사), `verified_refs.bib` |
| `results/<run>/` | 실행별 결과 (git 에 올라감). `"paper": false` 인 실행의 자동 생성 표·그림은 `results/<run>/paper_preview/` |
| `tests/` | CPU 시험 |

논문 원고는 현재 손으로 쓴다. 숫자는 `results/` 의 jsonl 에서만 가져온다.

## 실행별 단계

| 파이프라인 | 단계 |
|---|---|
| `study` | `env` → `calib`(추론 궤적·WikiText calibration 창) → `c_<셀>`(셀마다 양자화 → MATH-500 선별 → AIME·HMMT) → `report`(짝 비교·비용 분해·사전 대비) |
| `v2` | `env` → `bt_kl` → `bt_uniform`(BT(KL)이 GPTQ 보다 5pt 이상 좋을 때만) → `cl_kl` → `report` |
| `retry` | `env` → `ptq`(변형 3개) → `gate`(개발 집합으로 선택, 시험 집합으로 판정) |
| `diag` | `env` → `ptq`(GPTQ W3) → `evaluate`(BF16 vs GPTQ, AIME 2025) |
| `cl` | `env` → `fp_traces` → `ptq_gptq` → `q_traces` → `divergence` → `ptq_cl` → `gate` → `evaluate` |
| `experiments` (main·smoke, 초기 설계) | `env` → `bf16_eval` → `calib_traces` → `ptq` → `quant_eval` → `qwer_bt` → `qwer_e2e`(구현 안 함) → `efficiency` |

## 터미널에서

설정 파일의 `work_dir`·`models_dir` 은 Colab 경로다. 다른 환경에서는 두 값을 바꾼 사본을 쓴다.

```bash
python -m qwer.pipeline --config configs/study_qwen3_4b.json --supervise 3   # 실행/재개
python -m qwer.monitor  --config configs/study_qwen3_4b.json --watch 10      # 진행 상황
python -m qwer.pipeline --config configs/study_qwen3_4b.json --redo report   # 특정 단계 다시
python tools/estimate_study.py [--measured results/study-qwen3-4b]          # 확장 연구 비용 추정
```

GPU 없이 흐름만 시험: `python -m qwer.pipeline --config configs/demo.json`
(`QWER_DEMO_CRASH=ptq:4` 를 주면 PTQ 4번째 단위에서 강제 종료해 재개를 시험).

CPU 시험(torch, transformers, pytest 필요): `PYTHONPATH=. python -m pytest -q tests`
