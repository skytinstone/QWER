# ACL 2027 진단 연구: 현황 조사와 가정

작성 2026-12-18, 브랜치 `acl2027` (main `<commit withheld>` 에서 분기). 코드를 고치기 전에 레포를 직접 읽고 확인한 내용이다.
"확인"은 코드·결과 파일·HF 허브에서 직접 본 것, "가정"은 확인하지 못해 정한 것이다.

## 1. 양자화 코드 (확인)

| 항목 | 위치 | 인터페이스 |
|---|---|---|
| GPTQ | `calibinfl/quant.py:gptq(W, H, bits, group, damp=0.01, block=128)` | 비대칭, 그룹별 scale/zero(`find_params`), fake-quant(역양자화 값을 BF16 으로 저장) |
| RTN | `calibinfl/quant.py:rtn(W, bits, group)` | 같은 그룹 양자화기, Hessian 없음 |
| 모델 전체 | `calibinfl/quant.py:quantize_model(model, method, bits, group, windows, weights=None, ckpt_dir, damp, mb)` | 디코더 층을 앞에서부터 순차 양자화(앞 층은 이미 양자화된 상태로 다음 층 입력 생성). 층마다 `ckpt_dir/layer_XXX.pt` 로 재개 |
| Hessian 가중치(KL-weighted GPTQ (W3-cl)) | 같은 함수의 `weights` 인자 `[N, T]` | `H_w = Σ_t w_t x_t x_tᵀ`. 가중치 계산은 `calibinfl/stages/cl.py:_weights` (`1 + α·KL/mean(KL) + β·BKL/mean(BKL)`) |
| calibration 창 | `calibinfl/stages/cl.py:_windows`, `calibinfl/stages/study.py:_sample_windows(stream, n, length, seed, what)` | 문제 순서대로 `tok(prompt + response, add_special_tokens=False) + [eos]` 를 이어 붙인 스트림에서 `random.Random(seed)` 로 시작점 n 개를 뽑아 정렬, 길이 2,048 창 |
| WikiText 창 | `calibinfl/stages/study.py:calib` (generic 분기) | `Salesforce/wikitext`, `wikitext-2-raw-v1`, train, 빈 줄 제거 후 `"\n\n"` 로 이어 토큰화, 같은 `_sample_windows`(seed 0) |
| 양자화 저장 | `study.child` / `cl.child` | `save_pretrained(safe_serialization)` + 토크나이저 + `QUANT_DONE` 표시, 임시 폴더 → rename |

설정: group 128 (W3·W4), damp 0.01, mb 4 (`configs/qwen3_4b_cl.json`).

## 2. v1 평가 경로 (확인)

- **AIME 2025 출처**: `calibinfl/grading.py:BENCHMARKS["aime25"] = ("yentinglin/aime_2025", None, "train")` → default config(`data/` parquet), 30문제.
  HF 허브에서 직접 확인: 30문제, 답이 모두 정수, `id` 0–29. 문제 ID 는 `aime25-<i>` (`id` 0 이 falsy 라 위치 i 를 씀; 결과적으로 id 와 같다).
- **AIME 2024 출처**: `HuggingFaceH4/aime_2024` train, 30문제, 답 모두 정수(확인), `id` 60–89 → 문제 ID `aime24-60` … `aime24-89`.
- **MATH-500**: `HuggingFaceH4/MATH-500` test, 500문제, `unique_id` 사용.
- **프롬프트**: `tokenizer.apply_chat_template([{"role": "user", "content": problem + PROMPT_SUFFIX}], add_generation_prompt=True)`,
  `PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."` (`calibinfl/grading.py`, `calibinfl/eval_worker.py`).
  Qwen3-4B-Thinking-2507 공식 템플릿 렌더링(허브의 `tokenizer_config.json` 으로 확인): `<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n`.
- **답 추출**: `grading.final_answer(text, truncated)` — 잘린 출력은 `None`(오답), 아니면 `text.rsplit("</think>", 1)[-1]` 의 마지막 `\boxed{}`/`\fbox{}` (중첩 괄호 처리, `extract_boxed`).
  `</think>` 가 없으면 `rsplit` 이 전체 텍스트를 돌려주므로 **전체에서 마지막 `\boxed{}`** 를 읽는다(r1q7 규칙과 이미 같다).
- **채점**: `grading.is_correct(pred, gold)` — math-verify(`parse("$gold$")`, `parse("$pred$")`, `verify`), 실패 시 정규화 문자열·수치 비교.
- **잘림**: vLLM `finish_reason == "length"` → `trunc=True`, 오답.
- **샘플링(v1 평가)**: temperature 0.6, top-p 0.95, top-k 20, 최대 32,768 토큰, `max_model_len = 32768 + 2048`, 문제당 요청 1개(`n=4`), seed = `crc32(문제 ID)`.

## 3. v1 calibration 궤적 (확인)

- `calibinfl/stages/cl.py:_gen` → `eval_worker gen`: OpenR1-Math-220k(`open-r1/OpenR1-Math-220k`, default, train) 에서
  `load_problems("openr1_math", 320)` = `ds.shuffle(seed=0).select(range(320))`, 앞 256 문제가 학습(창), 뒤 64 문제가 holdout.
- 생성: n=1, 최대 16,384 토큰, temperature 0.6, top-p 0.95, **top-k 없음**(작업자 기본값 −1), seed = `crc32(문제 ID)`, 프롬프트는 2절과 같다.
- 창: 학습 256 문제 → 128창 × 2,048 토큰, `random.Random(0)`. 결과 `results/qwen3-4b_cl/fp_traces/fp_train.pt` (git 에 있음).
- 문제 ID 재현: HF 허브의 parquet 로 `numpy.random.default_rng(0).permutation(93,733)` 을 계산해 v1 결과의 정답 320개와 **320/320 일치**를 확인했다
  (`datasets.Dataset.shuffle(seed=0)` 와 같은 알고리즘). 이 행 번호를 `configs/subsets/openr1_math_256.json` 에 고정했다(데이터셋 revision 포함).

## 4. 재사용할 것과 새로 만들 것

### 재사용 (수정 없이 import)
| 함수 | 용도 |
|---|---|
| `calibinfl.quant.quantize_model`, `gptq`, `rtn` | W3/W4 GPTQ, RTN, KL-weighted GPTQ (W3-cl) 가중 Hessian |
| `calibinfl.stages.study._sample_windows` | 자기 궤적·WikiText·NuminaMath 창 추출 (v1 `cl._windows` 학습 창과 같은 절차) |
| `calibinfl.grading.load_problems`, `BENCHMARKS` | AIME 2024/2025, MATH-500 불러오기 (문제 ID 규칙 v1 과 같음) |
| `calibinfl.grading.final_answer`, `extract_boxed`, `is_correct`, `PROMPT_SUFFIX` | 최종 답 추출, math-verify 채점, q4b 사용자 메시지 문구 |
| `calibinfl.stages.experiments._load_fp` 와 같은 로딩 방식 | BF16 모델 로드 (ACL 쪽은 cfg 없이 쓰므로 같은 두 줄을 `calibinfl/acl/quantize.py` 에 둠) |
| 기존 결과 파일 | q4b 자기 궤적 창 `results/qwen3-4b_cl/fp_traces/fp_train.pt`(v1 그대로), q4b WikiText 창 `results/study-qwen3-4b/calib/generic_s0.pt`(같은 절차로 이미 생성), KL-weighted GPTQ (W3-cl) 창 `results/qwen3-4b_cl/divergence/windows_mixed.pt`, KL 가중치 `results/qwen3-4b_retry/ptq/weights_kl.pt` |

### 새로 만듦
| 파일 | 내용 |
|---|---|
| `calibinfl/acl/cells.py` | 셀 ID 파싱·검증, 축 정의(`configs/acl/axes.yaml`), `plan.yaml` 읽기, 샘플 시드 |
| `calibinfl/acl/prompts.py` | 두 모델 프롬프트 템플릿(한 곳), 렌더링, 공식 템플릿과의 일치 검사, r1q7 `<think>\n` 강제 |
| `calibinfl/acl/scoring.py` | 샘플 채점 레코드, 추론 구간 후보(`\boxed` 전부, "answer is X") 추출과 H4 판정 |
| `calibinfl/acl/stats.py` | 길이 지표 L, 문제 단위 부트스트랩(10,000회, seed 0), 판정 함수, 정확도 짝 비교 |
| `calibinfl/acl/store.py` | 결과 jsonl(샘플당 한 줄), resume 목록, 공유 볼륨 lock |
| `calibinfl/acl/data.py` | 벤치마크(`aime` = AIME24+25), calibration 부분집합(`configs/subsets/`) 불러오기와 해시 검사 |
| `calibinfl/acl/calib.py` | calibration 궤적 생성(vLLM) → 128창 × 2,048 |
| `calibinfl/acl/quantize.py` | 셀 접두어 → 양자화 모델(`/workspace/models/<prefix>/`), 있으면 건너뜀 |
| `calibinfl/acl/generate.py` | vLLM 생성 루프(샘플 단위 요청, 끝나는 즉시 기록) |
| `calibinfl/acl/evaluate.py` | 셀 평가(resume, 기록 필드, 셀 종료 시 sync), launch 순서, 처리량 파일럿 |
| `scripts/run_acl.py` | CLI: `eval <cell>`, `calib`, `quant`, `steps`, `pilot`, `check` |
| `analysis/acl_report.py`, `analysis/acl_figures.py` | 보고서·LaTeX 표, 그림 A/B |
| `runpod/*` | setup, timing_pilot, launch, sync, README_runpod |

## 5. 이 문서와 작업 지시가 다른 점 (기존 구조를 따름)

1. **`src/` 대신 `calibinfl/acl/`**: 레포의 파이썬 패키지는 `calibinfl/` 하나다. 지시의 `src/` 는 `calibinfl/acl/` 로 둔다. 프롬프트 템플릿의 유일한 정의 위치는 `calibinfl/acl/prompts.py`.
2. **q4b 자기 궤적 창은 새로 만들지 않고 v1 파일을 쓴다**: 생성은 GPU 비결정성 때문에 다시 돌리면 다른 창이 나온다. "v1 과 같은 절차"를 가장 정확히 지키는 것은 v1 의 창 텐서 자체를 쓰는 것이다(확장 연구 `study-4b` 도 같은 선택). 궤적 생성기는 r1q7(OpenR1, NuminaMath)용으로 쓰고, q4b 도 `--regenerate` 로 새로 만들 수 있다.
3. **q4b WikiText 창도 기존 파일**(`study-qwen3-4b/calib/generic_s0.pt`)을 쓴다. 같은 함수·데이터·시드로 만든 것이다. r1q7 은 새로 만든다(토크나이저가 다름).
4. **w3_cl = KL 가중(α=1, β=0) 변형**: 지시는 "KL-weighted GPTQ (W3-cl) KL-only(β=0), v1 설정 그대로"다. 공개 preprint v1 의 KL-weighted GPTQ (W3-cl) 은 α=1, β=1(KL+BKL)이었고, KL-only 는 `retry`(관문 통과)와 `v2`·`study-4b` 의 `cl_kl_w3` 에서 쓴 변형이다.
   여기서는 KL-only 를 따르고 창·가중치는 그 실행의 파일(`windows_mixed.pt`, `weights_kl.pt`)을 그대로 쓴다. **2026-12-18 사용자 확인: KL-only 로 진행** (decision_log).
5. **시드**: v1 은 문제당 요청 1개(`n` 샘플)에 seed `crc32(문제 ID)`. ACL 은 지시대로 샘플마다 요청 1개, seed = `sha256("cell|problem_id|sample_idx")` 앞 4바이트(31비트). 같은 문제라도 셀마다 seed 가 다르다.
6. **프롬프트 전달**: v1 은 템플릿 문자열을 vLLM 에 넘겼다(Qwen 은 BOS 가 없어 문제없음). R1-Distill 토크나이저는 `add_bos_token=True` 이고 템플릿에 BOS 문자열이 이미 있어 문자열로 넘기면 BOS 가 두 번 붙는다.
   ACL 은 두 모델 모두 `tok(prompt, add_special_tokens=False)` 토큰 ID 를 넘긴다(q4b 는 v1 과 같은 토큰열).
7. **r1q7 `<think>\n` 강제**: 현재 허브 템플릿은 생성 프롬프트 끝에 이미 `<think>\n` 를 붙인다(확인). 렌더링 결과가 `<think>\n` 로 끝나지 않을 때만 붙인다. 템플릿이 바뀌면 시작 시 검사에서 멈춘다.
8. **NuminaMath-1.5 부분집합**: `AI-MO/NuminaMath-1.5`(896,215행)에 같은 shuffle(seed 0)을 적용하고, 답이 빈 1행을 건너뛰어 앞 256행을 썼다(v1 `load_problems` 는 빈 답을 빼되 개수를 채우지 않아 255개가 된다). 증명·객관식 문제(각 37, 46개)도 포함한다(calibration 텍스트로만 쓰고 정답 여부는 쓰지 않음). Lotfi et al. 의 문제 선택 규칙은 확인하지 못했다. **2026-12-18 사용자 확인: 현재 방식으로 진행** (decision_log).
   이후 중복 검사(15번)로 `numina15-175` 를 빼고 `numina15-257` 로 채웠다.
9. **calibration 궤적 저장 위치**: 텍스트·창은 `/workspace/calib/<model>/<source>/`(git 제외). 재현용으로 창 텐서(약 1MB)만 `results/acl/calib/<model>_<source>.pt` 로 커밋한다(v1 관례).
10. **부트스트랩 반복**: 기존 `calibinfl/analysis.py` 는 2,000회. ACL 은 사전 등록대로 10,000회(`calibinfl/acl/stats.py`). 기존 함수는 건드리지 않는다.
11. **두 Pod 와 git**: 한 체크아웃을 두 Pod 가 같이 쓰면 git index lock 이 충돌한다. Pod 마다 자기 클론(`/workspace/REPO-<model>`)을 쓰고, 공유하는 것은 `/workspace/{hf_cache,calib,models,locks}` 다. 결과 파일 lock 은 공유 경로 `/workspace/locks/` 에 둬서 클론이 달라도 같은 셀을 두 번 돌리지 않는다.
12. **R1-7B 붕괴 규칙의 대체 셀**: 규칙이 발동하면 r1q7 W4-self 셀이 필요하지만 4절 등급표에는 없다. `plan.yaml` 에 조건부 등급 `P1_fallback`(r1q7 W4-self × samp × aime)으로 따로 두고 등급별 셀 수에는 넣지 않는다.

13. **추가 MATH-500 셀의 ID 표기**: 추가 지시의 `q4b__w3_cl__self__samp__math500`, `q4b__w4_self__self__samp__math500`, `r1q7__w4_self__self__samp__math500` 는
    precision 칸에 조건 이름(`w3_cl`)을 넣은 표기다. 이 레포의 셀 ID 규칙(`<precision>__<calib>`)으로 옮겨 `q4b__w3__cl__samp__math500`, `q4b__w4__self__samp__math500`, `r1q7__w4__self__samp__math500` 로 넣었다.
    r1q7 W4-self 양자화 모델은 접두어(`r1q7__w4__self`)가 같아 붕괴 규칙 대체 셀과 자동으로 공유된다.
14. **Redline 교차 검증**: 공개 코드 github.com/js-lee-AI/Redline (MIT, 확인 commit `ea35849`, CITATION 의 arXiv:2609.33887 과 일치)를 읽었다.
    `redline.core.pvalues`(= `binom.cdf(k, n, α)`)와 `holm`(오름차순 stable, `p > δ/(m−rank)` 에서 멈춤)이 사전 등록 5절과 같은 정의다.
    코드는 복사하지 않았고, `tests/acl/test_risk.py::test_cross_check_redline` 이 설치된 패키지를 불러 p 값·Holm·손실 수를 비교한다(패키지가 없으면 건너뜀).
    차이: Redline `select()` 는 기준 구성도 후보 목록에 넣고 "가장 빠른" 구성을 고르지만, 여기서는 지시대로 양자화 구성만 후보로 두고 비트 수가 가장 작은 구성을 고른다(같으면 선택 절반의 손실 수, 그다음 plan 순서).
    Clopper-Pearson 은 위험 상한이므로 단측 95% 로 정했다.
15. **데이터 중복 검사**: `scripts/check_overlap.py` → `docs/overlap_report.md`. OpenR1 256: 중복 0 (v1 창 그대로 유효). NuminaMath 256: 1건
    (`numina15-175` ↔ MATH-500 `test/algebra/1265.json`, 13-gram 0.52). 실제로는 다른 문제이고 "Express your answer as a common fraction." 상투 문구가
    짧은 MATH-500 문제의 절반을 넘겨 걸린 것이지만, 규칙대로 빼고 seed-0 순열의 다음 문제(`numina15-257`)로 채웠다.

## 6. 버전

`requirements-acl.txt`: vllm 0.33.0, transformers 5.20.2 (v1 과 같음), 기존 고정 버전(accelerate 1.15.0, datasets 4.8.5) 유지, `pyyaml`, `scipy` 추가.
맥(CPU 시험)에는 transformers 4.57 이 깔려 있지만 CPU 시험은 transformers 를 쓰지 않는다.

## Deviation 1 (2026-12-18) 구현 가정

16. **출력 보존**: `make_record(..., token_ids=out.token_ids)` 가 루프 특징(`loop`, `loop_start`, `tail_unique_ratio`)과 `text_saved=True` 를 넣는다.
    텍스트는 `store.append_text` 로 `$ACL_TEXTS`(기본 `$ACL_WORK/texts`)`/<model>/<cell>.jsonl` 에 한 줄씩(일반 jsonl, 2026-12-18 검토 후 gzip 에서 변경: 중단 시 깨진 gzip 꼬리가 파일 전체를 못 읽게 만듦).
    모든 jsonl 추가는 `store._append_line`(끝에 줄바꿈이 없으면 먼저 붙이고, flush+fsync)을 쓰고, 읽을 때 깨진 줄은 건너뛴다. git 에는 올리지 않는다.
17. **greedy 결정성**: `evaluate.batch_invariant_available()` 은 `vllm.envs.environment_variables` 에 `VLLM_BATCH_INVARIANT` 가 있는지 본다.
    **기본은 끔**(2026-12-18 검토 후 변경, decision_log 참조). `ACL_BATCH_INVARIANT=1` 일 때만 temperature 0 셀에서 켜고, 요청했는데 없으면 오류로 멈춘다(조용히 끄지 않음).
    결정성은 대신 `max_num_seqs` 고정(axes.yaml `engine`)과 GPU 종류 고정(A100 80GB)으로 맞춘다. 레코드에 `batch_invariant`, `max_num_seqs` 기록.
    Pod 의 `vllm-info` 출력은 이 항목에 적는다(미기록).
18. **max_num_seqs**: axes.yaml 에 고정. samp·greedy·samp8·samp2·t03·t10 = 256, greedy2 = 16 (담당자 결정 B3; 배치 구성을 바꿔 같은 설정의 반복 차이를 보는 잡음 바닥).
    GPU 에 따라 vLLM 기본값이 달라지는 것(A100 256 / H100 1024)을 피하려고 값을 적어 둔다.
19. **새 모델 프롬프트** (`calibinfl/acl/prompts.py`, 허브 공식 템플릿을 2026-12-18 내려받아 `tests/acl/fixtures/chat_templates.json` 에 고정):
    q4h(Qwen/Qwen3-4B) = 공식 템플릿의 thinking 기본값(enable_thinking 미지정 = 켬), 생성 프롬프트는 `<|im_start|>assistant\n` 으로 끝나고 `<think>` 는 모델이 쓴다
    (enable_thinking=False 면 빈 `<think>\n\n</think>` 가 붙는데, 우리 렌더링에는 없다). 사용자 메시지는 q4b 와 같다.
    generation_config 의 권장값 T 0.6 / top-p 0.95 / top-k 20 을 확인했다.
    r1q1 = r1q7 과 같은 템플릿(문자열 일치 확인)·지시문·`<think>\n` 강제. q3r1 = R1 지시문, 공식 템플릿이 `<think>` 를 붙이지 않으며 강제하지 않는다
    (q3r1 은 허브에 generation_config 가 없어 카드의 T 0.6 / top-p 0.95 를 쓴다).
20. **여러 모델 launch**: `launch.sh P0,P1,P2 q4h,q4b` 는 등급마다 모델 순서대로 돈다(세션·로그 이름 `acl_q4h-q4b`). 모니터는 `run_acl.py monitor q4h,q4b`.
    시작할 때 q4h·r1q1·q3r1 스모크(B9)를 먼저 돌리고, 실패한 모델은 이번 실행에서 뺀다(로그 `[launch] 실행 모델: ...`).
21. **확증 검정 계산**: `stats.contrast` 는 대비에 든 모든 셀에서 정답 샘플이 있는 문제 집합에서 L 들을 같은 부트스트랩 인덱스로 계산한다(대비마다 시드 0 으로 새 생성기).
22. **Deviation 2 판정 구현** (`stats.judgement`): 대비별로 L·CTIR 각각 `effect_status`(인정/비유의/잡음 이하/불일치(집합)/잡음 바닥 미확인/계산 불가),
    `combine_metrics`(강함/약함/불일치(지표)/없음), `interpret`(decoding/calibration/both/none_detected/no_inflation_recommended).
    잡음 바닥 셀이 아직 없으면 '잡음 바닥 미확인'으로 두고 인정하지 않는다.
23. **greedy 텍스트 일치** (`stats.text_agreement`): 문자 단위 첫 분기 위치, 토큰 위치는 공통 접두어를 다시 토큰화한 근사(생성 토큰 ID 는 저장하지 않음).
24. **절단**: `ACL_CUT_LEVEL=n` 이면 `plan.yaml cut_order` 앞 n 묶음을 모든 등급 목록에서 뺀다. 이미 시작한 launch 에는 적용되지 않으므로 tmux 세션을 끝내고 같은 명령으로 다시 시작한다(끝난 샘플은 건너뜀).
