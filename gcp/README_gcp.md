# GCP 실행 (Deviation 4·5 의 P8·P11)

GCP 할당량이 전체 GPU 1개(Spot A100 80GB)라 GCP 는 **P8(E1 draw 1)·P11(R1-7B draw 1)** 만 맡는다.
두 등급은 보정 창·양자화 모델을 draw 마다 새로 만들어 RunPod 볼륨이 필요 없다. 나머지는 RunPod 2대:

| 장비 | 명령 |
|---|---|
| RunPod A | `bash runpod/dev4.sh P6,P9 q4b` (끝나면 probe·probe2) |
| RunPod B | `bash runpod/dev4.sh P7,P10 q4b` (끝나면 probe·probe2) |
| GCP Spot | `bash gcp/job.sh start P8,P11 q4b,r1q7` (사후 측정 없음, `ACL_NO_PROBE=1`) |

lock 은 장비를 넘어 공유되지 않으므로 같은 등급을 두 곳에 주지 않는다. 사후 측정은 기준 궤적이 있는 RunPod 볼륨에서만 한다
(P8·P11 설정은 push 된 창으로 RunPod 이 다시 양자화해 잰다).

## 순서
조종판: `gcp/control.ipynb` (VS Code 에서 칸을 위에서부터 실행). 같은 일을 터미널로 하면:

```bash
# Mac, 한 번
brew install --cask google-cloud-sdk && gcloud auth login && gcloud config set project <프로젝트 ID>
bash gcp/create_vm.sh qwer-a100                       # a2-ultragpu-1g Spot, us-central1-a → -c
bash gcp/save_secrets.sh                              # 토큰을 Mac 의 ~/.config/qwer/secrets.env (600) 에
# Mac: "될 때까지" 감시 — VM 켜기 → 첫 접속 때 토큰 전달·레포·작업 등록 → 회수될 때마다 다시 켜기 → 끝 표시가 push 되면 멈춤
nohup caffeinate -i bash gcp/watch.sh qwer-a100:us-central1-a,qwer-a100c:us-central1-c P8,P11 q4b,r1q7 >> ~/.cache/qwer/watch.log 2>&1 &
# 두 존의 VM 을 번갈아 쓴다(재고 있는 쪽). 전체 GPU 할당량 1 이라 한 번에 하나만 켜짐. 없는 VM 은 감시가 만든다
tail -f ~/.cache/qwer/watch.log
# VM 화면을 직접 볼 때
gcloud compute ssh qwer-a100 -- -t tmux attach -t dev4   # 빠져나오기 Ctrl-b d
```

## 동작
- 회수되면 VM 은 정지(STOP)되고 디스크는 남는다. 다시 켜지면 `gcp/startup.sh` → `job.sh resume` → (설정이 안 끝났으면 `setup_vm.sh` 부터, 표시 `~/.config/qwer/setup_done`) → 끝난 단계를 건너뛰고 이어서 돈다.
- 끝나면 `results/acl/gcp/<VM>__P8-P11.json`(done|failed) 을 push 하고 60초 뒤 VM 을 끈다(`QWER_KEEP_VM=1` 이면 그대로).
- 비밀값은 VM 의 `~/.config/qwer/secrets.env`(600)에만. 레포·노트북에 쓰지 않는다.
- 생성 텍스트는 VM 디스크 `/workspace/texts` 에 남는다(공개 레포·외부로 내보내지 않음). VM 을 지우면 함께 지워진다.
- 소프트웨어는 RunPod 과 같은 `requirements-acl.txt` 고정 버전(Python 3.11 venv, uv). 하드웨어는 사전 등록과 같은 A100 80GB.
