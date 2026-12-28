# RunPod 실행 절차 (ACL 2027 진단 연구)

사전 등록: [`docs/preregistration_acl.md`](../docs/preregistration_acl.md) · 셀 목록: [`configs/acl/plan.yaml`](../configs/acl/plan.yaml) · 가정: [`docs/acl_assumptions.md`](../docs/acl_assumptions.md)

Pod 2개를 병렬로 쓴다. **Pod A = q4b (Qwen3-4B-Thinking-2507)**, **Pod B = r1q7 (DeepSeek-R1-Distill-Qwen-7B)**.
둘은 Network Volume(`/workspace`)의 HF 캐시·calibration 창·양자화 모델·lock 을 공유하고, git 클론은 각자 따로 쓴다(git index 충돌 방지).

```
/workspace/
  hf_cache/                 HF_HOME (모델·데이터셋, 공유)
  calib/<model>/<source>/   calibration 궤적·창 (git 제외)
  models/<model>__<prec>__<calib>/   양자화 모델 (git 제외, 셀 간 공유)
  problems/                 벤치마크 문제 목록 캐시
  locks/                    셀·양자화·calibration lock (두 Pod 가 같은 셀을 동시에 돌리지 않게)
  logs/acl_<model>.log      launch 로그
  QWER-q4b/  QWER-r1q7/     Pod 별 git 클론 (브랜치 acl2027)
```

## 1. Network Volume 만들기 (한 번)

1. RunPod → Storage → **New Network Volume**: 크기 **300 GB**, 데이터센터는 A100 80GB 재고가 있는 곳.
   (이미 만든 볼륨은 Storage → 볼륨 → Edit 에서 늘린다. 줄일 수는 없다.)
   두 Pod 를 **같은 데이터센터**에 띄워야 볼륨을 붙일 수 있다.
2. 예상 사용량(2026-12-18 계획, 모델 5개): 내려받기 ≈ 51 GB + 양자화 모델(BF16 저장) ≈ 129 GB + 같은 볼륨의 LASQ 파일 ≈ 40 GB + 텍스트·로그 ≈ 230 GB 이상.
   양자화 전에 `ACL_MIN_FREE_GB`(기본 40) 만큼 남았는지 확인하고 모자라면 멈춘다.

## 2. Pod 만들기 (Pod 마다)

1. Pods → Deploy → **Secure Cloud**, GPU **A100 80GB** 1장(두 Pod 모두 A100; GPU 종류를 섞지 않는다), 같은 데이터센터.
2. 템플릿: RunPod PyTorch (CUDA 12.x). Container disk 30 GB 이상. Volume 은 1번 볼륨을 `/workspace` 에 연결.
3. **Environment Variables** (Pod 설정 화면에서 입력, 레포에는 절대 쓰지 않는다):
   - `HF_TOKEN` = Hugging Face 읽기 토큰
   - `GH_TOKEN` = GitHub 토큰 (skytinstone/QWER 에 contents 쓰기 권한)
   - (선택) `GIT_USER_NAME`, `GIT_USER_EMAIL` = 결과 커밋 작성자
4. Deploy 후 Web Terminal 또는 SSH 로 접속.

## 3. 클론과 설치 (Pod 를 새로 띄울 때마다)

```bash
# Pod A 는 MODEL=q4b, Pod B 는 MODEL=r1q7
MODEL=q4b
cd /workspace
[ -d QWER-$MODEL ] || git clone -b acl2027 https://github.com/skytinstone/QWER.git QWER-$MODEL
cd QWER-$MODEL && git pull --rebase
bash runpod/setup.sh          # apt(git, tmux), pip(requirements-acl.txt), git 인증 설정, GPU·CUDA·버전 출력, CPU 시험
```

`setup.sh` 마지막 줄에 `tests/acl` 통과가 보여야 한다. 컨테이너 디스크는 Pod 를 끄면 사라지므로 설치는 매번 다시 한다(볼륨의 HF 캐시는 남는다).

## 4. 처리량 파일럿 (GPU 종류마다 한 번)

```bash
bash runpod/timing_pilot.sh   # q4b BF16, AIME 10문제 × 1샘플 → docs/runpod_timing.md 에 추가하고 push
```

A100 80GB 와 H100 에서 각각 한 번. 두 Pod 가 동시에 돌리면 `docs/runpod_timing.md` 가 충돌할 수 있으니 하나씩 돌린다.
추정치는 동시 요청 10개 기준이라 실제보다 느리게(보수적으로) 나온다.

## 5. 본 실행 (Deviation 1, 2026-12-18 이후)

```bash
# Pod A: q4b P0(MATH-500 2×2, 잡음 기준선, Redline 보조) → q4h → q4b 온도 스윕 → q4b AIME(P2)
bash runpod/launch.sh P0,P1,P2 q4h,q4b
# Pod B: r1q7 P0(MATH-500, 잡음 기준선) → r1q7 AIME → r1q1 → q3r1 (q3r1 은 예산이 남을 때만; 필요 없으면 r1q7,r1q1)
bash runpod/launch.sh P0,P1 r1q7,r1q1,q3r1

tmux attach -t acl_q4h-q4b    # 세션 이름 = acl_<모델 목록, 쉼표→하이픈>. 빠져나오기 Ctrl-b d
tail -f $ACL_WORK/logs/acl_q4h-q4b.log
python scripts/run_acl.py monitor q4h,q4b          # 단계·예상 종료·GPU (runpod/monitor.ipynb 의 MODEL 도 "q4h,q4b")
watch -n 60 python scripts/run_acl.py status q4b   # 셀별 진행률
```

- launch 는 시작할 때 `run_acl.py pretext <model>` 로 텍스트 없이 시작했다 끝나지 않은 셀을 `results/acl/_pre_text/` 로 옮기고,
  `run_acl.py vllm-info` 로 batch-invariant 옵션 여부를 로그에 남긴다. 이 줄을 확인해 `docs/acl_assumptions.md` 17번에 적는다.
- 생성 텍스트는 `$ACL_WORK/texts/` 에 쌓인다(git 밖). 끝나면 `HF_TOKEN=... python scripts/upload_texts.py <namespace>/<repo>` 로 비공개 dataset 에 올린다.
- 등급이 끝날 때마다 `analysis/acl_dev1.py` 가 확증 검정 보고서(`results/reports/acl_dev1.md`)를 갱신한다.
- 순서: 등급마다 calibration 궤적·창 → 양자화 → 셀 평가 (plan.yaml 순서).
- 셀이 끝날 때마다 `runpod/sync.sh` 가 `results/`, `docs/` 를 커밋하고 push 한다(`results: <cell> done`). push 가 3번 실패하면 경고만 남기고 계속한다.
- 끊기거나 Pod 가 재시작되면 **3번(설치) 후 같은 launch 명령**을 다시 실행한다. 샘플 단위로 이어서 돈다.
- 단계가 3번 연속 실패하면 launch 가 멈춘다. 로그 끝의 원인을 보고 고친 뒤 다시 실행.
- 다른 Pod 가 잡고 있는 lock 이 남아 있으면(그 Pod 가 죽은 경우) 내용 확인 후 `rm /workspace/locks/<이름>.lock`.

### R1-7B 붕괴 규칙 (사전 등록 3절)

Pod B 의 P1 AIME 셀이 끝나면 보고서(`results/reports/acl_P1.md`)의 "붕괴 규칙" 줄을 본다. **발동**이면:

1. `docs/decision_log.md` 에 날짜·정확도·"R1-7B 주 비교를 W4-self 로" 를 적는다.
2. `bash runpod/launch.sh P1_fallback r1q7` (r1q7 W4-self × samp × aime).

## 6. 보고서·그림 (어디서나, GPU 불필요)

```bash
python analysis/acl_report.py  --stage P0      # results/reports/acl_P0.md, results/tables/acl_P0_*.tex
python analysis/acl_figures.py --stage all     # results/figures/acl_figA_all.pdf, acl_figB_all.pdf
python analysis/acl_risk.py                    # 보조 분석(Redline 손실 위험) → results/reports/acl_risk.md, results/tables/risk_*.tex
```

데이터 중복 검사는 이미 돌려 `docs/overlap_report.md` 에 있다. 부분집합을 바꾸면 `python scripts/check_overlap.py [--apply]` 로 다시 확인한다.

미완료 셀은 판정하지 않는다. 중간 점검은 `--allow-incomplete` (보고서 머리에 경고가 붙는다).

## 7. 종료 절차

1. `tmux attach -t acl_<model>` 로 `[launch] 완료` 를 확인.
2. `bash runpod/sync.sh final-<model>` 로 남은 결과를 올리고 GitHub 에서 커밋을 확인.
3. `git status` 가 깨끗한지 확인(결과 파일이 남아 있으면 다시 sync).
4. RunPod 콘솔에서 Pod **Terminate** (Stop 은 디스크 요금이 계속 나간다). Network Volume 은 양자화 모델 재사용을 위해 남기되,
   연구가 끝나면 Storage 에서 삭제한다(삭제 전 필요한 것이 모두 git 에 있는지 확인: `results/acl/`, `results/acl/calib/*.pt`).

## 자동 정지 (선택, 2026-12-19)
launch 가 멈추거나(`[launch] 중단`) 모든 셀을 끝내면(`완료:`) 유예 시간(기본 10분) 뒤 결과를 push 하고 그 Pod 를 정지한다.
launch 를 시작한 뒤 같은 Pod 에서 한 번 실행한다. 볼륨의 결과·모델은 그대로이고, 다시 Start 하면 `setup.sh` → launch → autostop 순서로 다시 한다.
```bash
bash runpod/autostop.sh acl_q4h-q4b           # Pod A
bash runpod/autostop.sh acl_r1q7-r1q1-q3r1    # Pod B
tmux attach -t autostop_acl_q4h-q4b           # 감시 화면, 끄기: tmux kill-session -t autostop_acl_q4h-q4b
```
- 유예 시간 안에 launch 를 다시 시작하면 정지를 취소한다. `tmux kill-server` 는 감시도 끄므로 launch 를 다시 시작한 뒤 autostop 도 다시 켠다.
- 정지는 `runpodctl stop pod $RUNPOD_POD_ID`(RunPod Pod 기본 제공). 멈춘 채 응답이 없는(중단 줄을 남기지 않는) 경우는 잡지 못한다.

## Deviation 4 (2026-12-28): 보정 성질 분리 + GSM8K·GPQA

정의는 [`docs/preregistration_acl.md`](../docs/preregistration_acl.md) 9절. 두 Pod 모두 q4b, 같은 볼륨.

```bash
bash runpod/dev4.sh check            # 먼저 점검: HF_TOKEN·GPQA 접근, 볼륨 여유(새 양자화 모델 9개 ≈ 72 GB), 기존 양자화 모델
bash runpod/dev4.sh P6,P8 q4b        # Pod A: E1 네 arm + W4-wiki → E1 draw 1 → probe → 정지
bash runpod/dev4.sh P7,P8 q4b        # Pod B: GSM8K·GPQA 2×2 → E1 draw 1 → probe → 정지
tmux attach -t dev4                  # 진행 보기 (로그 /workspace/logs/acl_dev4.log)
python -m analysis.acl_dev4          # 분석 (Mac 에서도 됨) → results/reports/acl_dev4.md
```
GPQA 는 접근 승인 데이터셋이라 Pod 의 `HF_TOKEN` 계정이 승인돼 있어야 한다. 문제 원문·생성 텍스트는 `/workspace` 밖으로 내보내지 않는다.

## Deviation 5 (2026-12-28): AWQ · draw 1·2 greedy · R1-7B draw 1 · 메커니즘 (Deviation 4 와 한 번에)

정의는 [`docs/preregistration_acl.md`](../docs/preregistration_acl.md) 10절. 위 Deviation 4 명령 대신 아래로 한 번에 돈다.

```bash
bash runpod/dev4.sh check                       # 점검 (새 양자화 모델 최대 약 150 GB, P10 모델은 끝나면 지움 → 최대 약 120 GB)
bash runpod/dev4.sh P6,P9,P10,P8 q4b            # Pod A: E1 + W4-wiki → AWQ → draw 1·2 greedy → E1 draw 1 → probe·probe2 → 정지
bash runpod/dev4.sh P7,P11,P8 q4b,r1q7          # Pod B: GSM8K·GPQA → R1-7B draw 1 → E1 draw 1 → probe·probe2 → 정지
# Pod 세 대: A "P6,P9,P8 q4b", B "P7,P8 q4b", C "P10,P11,P8 q4b,r1q7"
# RunPod 2대 + GCP 1대 (2026-12-28 실제 분담, gcp/README_gcp.md): A "P6,P9 q4b", B "P7,P10 q4b", GCP "P8,P11 q4b,r1q7"
python -m analysis.acl_dev5                     # 분석 (Mac 에서도 됨) → results/reports/acl_dev5.md
```
probe.sh 는 끝에 textfeat2(첫 정답 후보 위치, CPU)와 probe2(메커니즘 측정 v2, `probe.MECH_PREFIXES` 순서, 지워진 모델은 다시 만들고
측정 뒤 지움)를 더 돈다. 두 Pod 가 함께 돌면 lock 으로 나눠 잰다.
