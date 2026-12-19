# ACL 2027 실험 구조 (architecture)

브랜치 `acl2027`의 진단 연구 코드가 어떻게 이어지는지 정리한 문서다. 처음 보는 사람이 "셀 하나가 어떻게 만들어져서
논문 표의 숫자가 되는가"를 따라갈 수 있게 쓴다. 설계와 판정 기준은
[`preregistration_acl.md`](preregistration_acl.md), 실행 절차는 [`../runpod/README_runpod.md`](../runpod/README_runpod.md),
결정 이력은 [`decision_log.md`](decision_log.md)가 원본이다. 이 문서와 그 문서들이 다르면 그 문서들이 맞다.

논문 부록 A의 그림(Study overview)은 이 문서의 1절을 줄인 것이다.

## 1. 한눈에

```mermaid
flowchart LR
  subgraph CAL["calibration (calib.py)"]
    A1["self 궤적<br/>BF16 모델이 OpenR1-Math 256문제 생성<br/>T=0.6, 최대 16,384 토큰"]
    A2["WikiText-2 / NuminaMath"]
    A3["창 128 × 2,048 토큰<br/>windows.pt"]
    A1 --> A3
    A2 --> A3
  end
  subgraph Q["양자화 (quantize.py → qwer/quant.py)"]
    B1["GPTQ W3/W4, group 128, damp 0.01<br/>fake-quant(BF16 저장), QUANT_DONE"]
  end
  subgraph E["평가 (evaluate.py, generate.py)"]
    C1["vLLM 0.33.0<br/>greedy / sampling T=0.6<br/>한도 32,768 토큰"]
    C2["채점 scoring.py<br/>루프 판정 loops.py"]
  end
  subgraph R["기록 (store.py)"]
    D1["results/acl/&lt;model&gt;/&lt;cell&gt;.jsonl<br/>샘플당 한 줄 (git)"]
    D2["texts/&lt;model&gt;/&lt;cell&gt;.jsonl<br/>생성 텍스트 (볼륨, git 밖)"]
  end
  subgraph S["분석 (stats.py, analysis/)"]
    F1["L (P*) · CTIR<br/>부트스트랩 10,000, Holm"]
    F2["판정 규칙 B2·B6<br/>강함 / 약함 / 불일치"]
    F3["results/reports · tables · figures"]
  end
  A3 --> B1 --> C1 --> C2 --> D1
  C1 --> D2
  D1 --> F1 --> F2 --> F3 --> P["paper/acl/main.tex<br/>→ paper/ACL.pdf, paper/arXiv.pdf"]
```

수치 원칙: 논문과 보고서의 모든 지표는 `results/acl/**/*.jsonl`에서만 계산한다. 손으로 옮겨 적는 숫자는 없다.

## 2. 셀

셀 하나 = 모델 × 정밀도 × calibration × 디코딩 × 벤치마크. ID는 `<model>__<prec>__<calib>__<decoding>__<bench>`
(예: `q4b__w3__self__greedy__math500`). 파싱과 축 검사는 `qwer/acl/cells.py`, 축 정의는
[`configs/acl/axes.yaml`](../configs/acl/axes.yaml), 실행할 셀과 순서는 [`configs/acl/plan.yaml`](../configs/acl/plan.yaml).

| 축 | 값 |
|---|---|
| model | `q4b` Qwen3-4B-Thinking-2507 (확증), `r1q7` R1-Distill-Qwen-7B, `q4h` Qwen3-4B(hybrid), `r1q1` R1-Distill-Qwen-1.5B, `q3r1` R1-0528-Qwen3-8B |
| prec | `bf16`, `w3`, `w4` |
| calib | `none`(bf16), `self`(openr1 self 궤적), `wiki`, `numina`, `cl`, 시드 반복 `self_s1`·`wiki_s1` |
| decoding | `greedy`, `samp`(T=0.6), 잡음 기준 `greedy2`(max_num_seqs 16)·`samp2`(새 시드), 온도 `t03`·`t10` |
| bench | `math500`(주, 문제당 1샘플), `aime`(60문제, sampling 4샘플) |

`plan.yaml`의 등급(P0–P3)과 `cut_order`(환경변수 `ACL_CUT_LEVEL`)가 시간이 모자랄 때 뺄 셀의 순서를 정한다.

## 3. 코드 지도

| 파일 | 하는 일 |
|---|---|
| `scripts/run_acl.py` | 진입점. `calib`, `quant`, `eval`, `smoke`, `steps`, `monitor`, `check` |
| `qwer/acl/cells.py` | 셀 ID, 축, 등급별 셀 목록, 샘플 시드 |
| `qwer/acl/data.py` | MATH-500·AIME·calibration 부분집합 불러오기 |
| `qwer/acl/prompts.py` | 모델별 프롬프트 템플릿(유일한 정의) |
| `qwer/acl/calib.py` | self 궤적 생성과 창 추출 |
| `qwer/acl/quantize.py` | 셀 접두어 → 양자화 모델. 실제 GPTQ는 v1 공용 `qwer/quant.py` (Cholesky 실패 층만 float64 대체) |
| `qwer/acl/evaluate.py`, `generate.py` | vLLM 엔진 열기, 요청을 넣고 끝나는 샘플부터 바로 기록, 스모크 |
| `qwer/acl/scoring.py`, `loops.py` | 채점(v1 `qwer/grading.py`), 루프 판정 |
| `qwer/acl/store.py` | jsonl 기록·재개, 텍스트 보관, 공유 lock |
| `qwer/acl/stats.py` | L, CTIR, 부트스트랩, TOST, 대비 D/C/I, Holm, 잡음 바닥, 판정 규칙, KM |
| `qwer/acl/monitor.py` | 진행 상황과 예상 종료(보기 전용) |
| `analysis/acl_dev1.py` | 확증 분석 보고서, 표, 그림(2×2, KM, 잘림·루프) |
| `analysis/acl_report.py`, `acl_risk.py`, `acl_figures.py` | 등급 보고서, 답 단위 위험, 탐색 그림 |
| `runpod/*.sh` | Pod 준비, 실행, 동기화, 자동 정지 |
| `tests/acl/` | CPU 시험 (`python -m pytest -q tests/acl`) |

v1 경로(`qwer/pipeline.py`, `qwer/stages/` 등)는 그대로 둔다. ACL 코드는 v1의 GPTQ·채점·창 추출을 import 해서 쓰고 고치지 않는다.

## 4. 실행 구조 (RunPod)

```mermaid
flowchart TB
  subgraph VOL["네트워크 볼륨 /workspace/qwer (= ACL_WORK)"]
    V1["QWER-q4b/ , QWER-r1q7/<br/>Pod마다 레포 클론"]
    V2["calib/ models/ texts/ problems/"]
    V3["logs/ locks/ hf_cache/"]
  end
  PA["Pod A (A100 80GB)<br/>launch.sh … q4h,q4b"] --> VOL
  PB["Pod B (A100 80GB)<br/>launch.sh … r1q7,r1q1,q3r1"] --> VOL
  PA -- "sync.sh: results/acl, docs 커밋 후 push" --> GH["GitHub acl2027"]
  PB -- "sync.sh" --> GH
  GH -- "pull --rebase" --> PA
  GH -- "pull --rebase" --> PB
  GH --> MAC["로컬: 분석·논문 빌드"]
```

- `runpod/setup.sh`: 의존성 설치(vLLM 0.33.0, torch 2.14.0+cu130), CPU 시험.
- `runpod/launch.sh <등급> <모델들>`: tmux 세션 안에서 스모크(새 모델) → 셀마다 calibration·양자화·평가를 차례로.
  각 단계는 별도 프로세스다. 끊겨도 같은 명령을 다시 실행하면 끝난 샘플·창·모델은 건너뛴다.
- `runpod/sync.sh`: `results/acl/`과 `docs/`만 커밋해 `acl2027`에 push. 실패해도 실험은 멈추지 않는다.
- `runpod/autostop.sh`: launch가 끝나거나 중단되면 유예 후 Pod를 멈춘다.
- 두 Pod는 모델을 나눠 맡고, 같은 셀을 동시에 돌리지 않도록 `locks/`에 lock을 둔다.
- 비밀값(`HF_TOKEN`, GitHub 토큰)은 환경변수로만 받는다. 레포에 쓰지 않는다.

## 5. 무엇이 어디에 저장되나

| 산출물 | 위치 | git |
|---|---|---|
| 샘플 기록(토큰 수, 정답, 잘림, 루프, 설정) | `results/acl/<model>/<cell>.jsonl` | 예 (Pod가 push) |
| calibration 창 사본 | `results/acl/calib/<model>_<source>.pt` | 예 |
| 스모크 결과 | `results/acl/_smoke/<model>.json` | 예 |
| 확증 보고서·표·그림 | `results/reports/`, `results/tables/`, `results/figures/` | 예 (로컬에서 만들어 커밋. Pod는 다른 폴더에 써서 충돌하지 않음) |
| 생성 텍스트 | `$ACL_WORK/texts/<model>/<cell>.jsonl` | 아니오 (실행 후 `scripts/upload_texts.py`로 HF 비공개 dataset) |
| self 궤적, 창 | `$ACL_WORK/calib/<model>/<source>[_s<seed>]/` | 아니오 |
| 양자화 모델 | `$ACL_WORK/models/<model>__<prec>__<calib>/` (+ `QUANT_DONE`) | 아니오 |
| 실행 로그 | `$ACL_WORK/logs/` | 아니오 |
| 논문 PDF | `paper/ACL.pdf`(익명), `paper/arXiv.pdf` | 예 |

## 6. 분석에서 논문까지

```text
python analysis/acl_dev1.py            # 확증 셀이 모두 끝났을 때 (미완료 셀 포함 시험은 --allow-incomplete)
  → results/reports/acl_dev1.md        # D/C/I (L, CTIR), 판정, 탐색 지표
  → results/tables/dev1_*.tex          # 논문이 \restable 로 읽음
  → results/figures/acl_fig*.pdf       # 논문이 \resfig 로 읽음
cd paper/acl && pdflatex/bibtex        # acl_review.tex(익명), arxiv.tex(실명) 둘 다 main.tex 를 include
```

확증 판정의 흐름은 `stats.confirmatory`(L) / `stats.confirmatory_ctir`(CTIR) → 공통 6셀 집합과 대비별 집합에서 각각 Holm →
`stats.judgement`(잡음 바닥, 집합 일치, 척도 결합) → `stats.interpret`. 규칙은 결과를 보기 전에 정했다(사전 등록 §6–7).
결과를 본 뒤 바꾼 것은 decision log에 "후 (사후)"로 표시한다.
