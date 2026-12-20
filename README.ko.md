# 3비트 양자화는 추론 모델을 더 길게 생각하게 만드는가? 보정 데이터에 달려 있다

[English](README.md) · **한국어**

추론 LLM을 GPTQ로 3비트 양자화하면 사고 과정(chain of thought)이 길어지는지, 즉 *토큰 팽창*이 일어나는지 판정한 진단 연구다. 이 저장소에는 그 코드, 사전 등록, 결정 기록, 샘플별 출력, 논문 원고가 들어 있다. 논문은 ACL Rolling Review 2027년 1월 사이클에 제출한다.

- 논문(실명 preprint판): [`paper/arXiv.pdf`](paper/arXiv.pdf)
- 이 연구의 출발점이 된 이전 보고서: [arXiv:2612.01177v1](https://arxiv.org/abs/2612.01177v1)

## 결과 요약

Qwen3-4B-Thinking-2507과 MATH-500에서 2×2 설계로 두 요인을 교차했다.
- 디코딩: 권장 샘플링 대 greedy
- 보정(calibration) 데이터: 모델 자신의 추론 궤적 대 WikiText-2

확증 검정 3개는 출력을 만들기 전에 고정했다. 길이는 BF16 모델과 양자화 모델이 **모두 푼 문제**에서만 비교한다. 정확도 하락이 팽창처럼 보이는 것을 막기 위해서다.

| | 결과 |
|---|---|
| 보정 (C) | 자기 궤적 대신 WikiText로 보정하면 푼 문제의 길이가 약 두 배가 된다. 로그 척도 +0.69, Holm p = 0.0002, **강한** 주장. 보정 표본 5회에서 W3-wiki는 +56.4%~+86.5%, W3-self는 −8.2%~+12.5%였다. |
| 디코딩 (D) | 효과가 검출되지 않았다. 95% 구간이 −8%/+3% 밖의 변화를 배제한다. |
| 상호작용 (I) | greedy는 전체 샘플 척도에서만, 반복 루프와 잘림을 통해 WikiText 페널티를 키운다. **약한** 주장. |
| 2차 확증 연구 | DeepSeek-R1-Distill-Qwen-7B에서도 보정 효과가 재현됐다(+0.22). 보정 세트의 4분의 1만 자기 궤적이어도 길이가 BF16 대비 8% 안에 머문다. |
| 사후 분석 | 팽창한 모델은 성찰 구간을 더 길게 쓰는 게 아니라 더 많이 쓴다. 정확도 손실이 거의 없는 쉬운 난이도에서도 팽창한다. 자기 궤적에서 측정한 BF16과의 발산은 두 보정 출처를 가르지만, WikiText perplexity는 순서를 거꾸로 매긴다. |

**실무 권고**
- GPTQ는 모델 자신의 추론 궤적으로, 보정 표본을 여러 번 뽑아 확인하며 보정한다.
- 길이는 푼 문제 기준과 전체 샘플 기준을 나눠 보고하고, 잘림·루프도 함께 적는다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `paper/acl/` | 논문 원고. `main.tex` 하나에서 익명 심사판(`acl_review.tex` → `paper/ACL.pdf`)과 실명판(`arxiv.tex` → `paper/arXiv.pdf`)을 만든다. |
| `docs/preregistration_acl.md` | 사전 등록. 원래 계획(1–5절)과 Deviation 1–3(6–8절). |
| `docs/decision_log.md` | 모든 결정과 그 시점(맹검 해제 전/후/사후). |
| `docs/architecture.md` | 셀 하나가 논문 표의 숫자가 되기까지의 파이프라인과 코드 지도. |
| `docs/arr_checklist.md` | ARR Responsible NLP 체크리스트 답안. |
| `docs/reviews/` | 내부 검토 기록(1차, 2차 10인 리뷰, 반영 분석). |
| `configs/acl/`, `configs/subsets/` | 셀 축과 계획, MATH-500 난이도, 보정 문제 부분집합. |
| `qwer/acl/` | 연구 코드: 보정, 양자화, 생성, 채점, 루프, 통계, 저장. |
| `qwer/quant.py`, `qwer/grading.py`, `qwer/stages/study.py` | GPTQ 구현, 정답 채점, 창 추출. 이전 보고서와 공유하는 코드다. |
| `scripts/run_acl.py` | 셀 하나 또는 tier 단위 실행. |
| `analysis/acl_*.py` | 확증 검정, 보고서, 위험 분석, 그림, 사후 분석, 2차 연구. |
| `runpod/` | RunPod(A100 80GB) 실행 스크립트와 절차. |
| `results/acl/<model>/<cell>.jsonl` | 샘플별 출력. 모델 5개, 셀 60개. |
| `results/tables`, `results/figures`, `results/reports` | jsonl에서 생성한 표·그림·보고서. 논문이 그대로 `\input` 한다. |
| `tests/acl/` | CPU 테스트. |
| `tools/` | `make_arxiv_bundle.sh`(arXiv 소스 묶음), `make_anon_snapshot.sh`(익명 심사 스냅샷). |

셀 ID는 `<모델>__<정밀도>__<보정>__<디코딩>__<벤치마크>` 형식이다. 예: `q4b__w3__wiki__samp__math500`.

모델 약칭:
- `q4b`: Qwen3-4B-Thinking-2507
- `q4h`: Qwen3-4B 하이브리드
- `r1q7`: R1-Distill-Qwen-7B
- `r1q1`: R1-Distill-Qwen-1.5B
- `q3r1`: R1-0528-Qwen3-8B

## 재현

논문 결과의 모든 수치는 `results/acl/**.jsonl`에서 계산한다. 분석은 CPU만으로 다시 돌릴 수 있다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib pyyaml math-verify pytest
python -m pytest -q tests
python analysis/acl_dev1.py                    # 확증 검정, 지표·잡음 표
python analysis/acl_report.py --stage all
python analysis/acl_risk.py
python analysis/acl_figures.py --stage all
python -m analysis.acl_study2                  # 2차 확증 연구
python -m analysis.acl_mech                    # 사후 분석 (난이도별, 구간, 발산)
```

출력을 다시 생성하려면 GPU가 필요하다(vLLM 0.33.0, Transformers 5.20.2; `requirements-acl.txt`). 전체 연구에 약 92 A100 GPU-시간이 들었다. 절차는 [`runpod/README_runpod.md`](runpod/README_runpod.md)를 따른다. 비밀값(`HF_TOKEN`, `GH_TOKEN`)은 환경변수로만 받는다.

논문 빌드:

```bash
cd paper/acl
for j in acl_review arxiv; do pdflatex $j && bibtex $j && pdflatex $j && pdflatex $j; done
bash ../../tools/make_arxiv_bundle.sh          # arXiv 업로드용 소스 → dist/arxiv/
```

## 이력

이 저장소는 **QWER**로 시작했다. QWER-CL은 토큰 단위 발산으로 GPTQ Hessian에 가중을 주는 보정 방법이다.
- 이전 preprint: arXiv:2612.01177v1
- 태그: `preprint-v1`, `preprint-v1.1`, `preprint-v1.2`
- 고정된 원고: `paper/versions/`
- 실행 결과: `results/qwen3-4b_cl`, `_diag`, `_retry`. 이 연구가 그 보정 창과 토큰 가중치를 재사용하므로 남겨 두었다.

그 시기의 Colab 파이프라인(`QWER.ipynb`, `qwer/pipeline.py`, `qwer/stages/`, `configs/*.json`)도 그대로 있다. 새 연구가 일부를 재사용하기 때문이다.

그 뒤 시도한 방법들은 사전 등록한 검정을 통과하지 못했다.
- QWER-BT
- 분기 토큰 복원(QWER-Fork)
- 발산 기준 KV 층 배분(QWER-KV)
- 확장 모델 격자

2026-12-20에 이 시도들의 결과, 계획서, 미공개 2차 원고를 본 트리에서 정리했다. 태그 `archive/pre-cleanup-2026-12-20`에서 그대로 볼 수 있다.
