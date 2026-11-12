# QWER: Quantizing Weights for Efficient Reasoning

추론 LLM 가중치 양자화 실험 코드와 논문 원고.

## 실행: 노트북 하나로

1. Colab 에서 `QWER.ipynb` 를 열고 A100 런타임 선택, 보안 비밀에 `GH_TOKEN`(repo 권한 GitHub 토큰) 추가
2. ① 설정 셀에서 `RUN = "smoke"`(10~20분 시험) 또는 `"main"`(본 실험) 선택
3. **런타임 → 모두 실행**. 세션이 끊기면 다시 **모두 실행**하면 이어서 진행

노트북에는 코드 전체가 들어 있다(실행 시 아래 파일들을 다시 만든다). 코드를 고친 뒤 `python tools/build_notebook.py` 로 노트북을 갱신.

## 진행 현황

| 실행 (`RUN`) | 내용 | 결과 | 상태 |
|---|---|---|---|
| `cl` | QWER-CL 1차 설계, holdout 관문 | `results/qwen3-4b_cl` | 관문 미통과 (preprint v1) |
| `diag` | BF16 vs GPTQ W3, AIME25 진단 | `results/qwen3-4b_diag` | 완료: 정확도 −22.5pt, 길이 +3.1% |
| `retry` | QWER-CL 재시도(KL 가중) | `results/qwen3-4b_retry` | 관문 통과 |
| `v2` | QWER-CL(KL)·QWER-BT(KL) AIME25 | `results/qwen3-4b_v2` | 완료: CL +6.7pt(유의하지 않음), BT −16.7pt (preprint v2) |
| `study-*` | 모델·양자화·비트·벤치마크 확장 연구 | `results/study-*` | 설계 완료, 실행 전 (`docs/study_plan.md`) |

논문 버전: `paper/versions/` 와 태그 `preprint-v1`, `preprint-v1.1`, `preprint-v1.2`.

## 구성

| 경로 | 내용 |
|---|---|
| `check_env.py` | GPU·RAM·디스크로 어떤 모델·실험이 가능한지 판단 (`--preset a100-80 --ram 512` 로 다른 장비 가정) |
| `QWER.ipynb` | 실행 노트북 (설정 + 코드 전체 + 시작·재개, 모니터링, 논문 현황). `tools/build_notebook.py` 로 생성 |
| `qwer/pipeline.py` | 단계 실행기 (재개, 자동 재시작, 단계 완료 시 논문 조각 생성 + git push) |
| `qwer/monitor.py` | 진행 상황 (현재 단계, 진행률, 시작·종료 예정 시각) |
| `qwer/stages/experiments.py` | 실제 실험 단계 |
| `qwer/quant.py` | RTN, GPTQ, QWER-PTQ(엔트로피 가중 Hessian) |
| `configs/` | `smoke.json`(짧은 시험), `qwen3_4b*.json`(4B 실행들), `study_*.json`(확장 연구, 모델별), `demo.json`(GPU 없이 흐름만 시험) |
| `qwer/stages/study.py`, `qwer/analysis.py` | 확장 연구 파이프라인과 분석(짝 부트스트랩, 비용 분해, Holm) |
| `tools/estimate_study.py` | 확장 연구 GPU 시간·Colab 단위 추정 (`--measured` 로 실측 반영) |
| `tests/` | CPU 시험: `PYTHONPATH=. python -m pytest -q tests` |
| `paper/main.tex`, `paper/qwer.sty` | 논문 원고와 양식 (NIPS 2017 / Attention Is All You Need 풍, 2단 본문). 결과 자리는 단계가 끝나면 자동으로 채워지고, push 하면 Actions 가 PDF 를 만든다 |
| `results/<run>/` | 단계별 요약 결과 (git 에 올라감) |

## 단계

1. `env` 환경 점검 → 2. `bf16_eval` BF16 기준 평가 → 3. `calib_traces` 자기생성 calibration 트레이스
→ 4. `ptq` RTN·GPTQ·QWER-PTQ × W4/W3/W2 → 5. `quant_eval` 양자화 모델 평가 (정확도, 길이, CTIR)
→ 6. `qwer_bt` QWER-BT 학습(Block-AP → 종료/망설임 정합 E2E-QP, `qwer/bt.py`)과 평가 → 7. `qwer_e2e` (구현 대기)
→ 8. `efficiency` 속도·해결한 문제당 비용

## 터미널에서

```bash
python -m qwer.pipeline --config configs/qwen3_4b.json --supervise 3   # 실행/재개
python -m qwer.monitor  --config configs/qwen3_4b.json --watch 10      # 진행 상황
python -m qwer.pipeline --config configs/qwen3_4b.json --redo ptq      # 특정 단계 다시
```

GPU 없이 흐름만 시험: `python -m qwer.pipeline --config configs/demo.json`
(`QWER_DEMO_CRASH=ptq:4` 를 주면 PTQ 4번째 단위에서 강제 종료해 재개를 시험).
