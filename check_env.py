#!/usr/bin/env python3
"""QWER 실험 환경 판단기.

GPU·RAM·디스크·소프트웨어를 확인하고, QWER 실험(추론·PTQ·블록 튜닝·E2E 증류·전체 KD)을
모델별로 돌릴 수 있는지 판단한다. 다른 머신은 --preset / --gpu-mem / --ram 으로 가정해 본다.

    python check_env.py                                   # 이 머신 자동 감지
    python check_env.py --preset a100-80 --ram 512 --disk 2000
    python check_env.py --preset a100-40 --num-gpus 2 --models qwen3-4b,r1-7b

메모리 수치는 계획용 추정치다(±20%). 큰 실험 전에 작은 모델로 실제 사용량을 한 번 재 볼 것.
"""
import argparse
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass

GiB = 2**30
OK, WARN, NO = "[가능]", "[주의]", "[불가]"


@dataclass
class Model:
    key: str
    name: str
    params_b: float
    layers: int
    hidden: int
    kv_heads: int
    inter: int
    vocab: int
    tied: bool = False
    head_dim: int = 128
    active_b: float | None = None  # MoE 활성 파라미터
    experts: int = 0
    top_k: int = 0

    @property
    def params(self):
        return self.params_b * 1e9

    @property
    def emb_params(self):
        return self.vocab * self.hidden * (1 if self.tied else 2)

    @property
    def block_params(self):
        return (self.params - self.emb_params) / self.layers

    @property
    def kv_per_token(self):
        return 2 * self.layers * self.kv_heads * self.head_dim * 2  # K,V × bf16

    @property
    def inter_act(self):
        # 토큰당 MLP 중간 활성 폭 (MoE 는 top-k 전문가 합)
        return self.top_k * self.inter if self.experts else self.inter

    @property
    def hessian_bytes(self):
        # GPTQ 블록 하나의 fp32 Hessian: qkv·o·gate/up 은 hidden², down 은 inter²
        h2, i2 = self.hidden**2, self.inter**2
        if self.experts:
            return ((2 + self.experts) * h2 + self.experts * i2) * 4
        return (3 * h2 + i2) * 4


MODELS = [
    Model("r1-1.5b", "DeepSeek-R1-Distill-Qwen-1.5B", 1.78, 28, 1536, 2, 8960, 151936),
    Model("qwen3-1.7b", "Qwen3-1.7B", 2.03, 28, 2048, 8, 6144, 151936, tied=True),
    Model("qwen3-4b", "Qwen3-4B(-Thinking-2507)", 4.02, 36, 2560, 8, 9728, 151936, tied=True),
    Model("r1-7b", "DeepSeek-R1-Distill-Qwen-7B", 7.62, 28, 3584, 4, 18944, 152064),
    Model("phi4-mini-r", "Phi-4-mini-reasoning", 3.84, 32, 3072, 8, 8192, 200064, tied=True),
    Model("qwen3-8b", "Qwen3-8B", 8.19, 36, 4096, 8, 12288, 151936),
    Model("r1-llama-8b", "DeepSeek-R1-Distill-Llama-8B", 8.03, 32, 4096, 8, 14336, 128256),
    Model("r1-14b", "DeepSeek-R1-Distill-Qwen-14B", 14.77, 48, 5120, 8, 13824, 152064),
    Model("qwen3-30b-a3b", "Qwen3-30B-A3B (MoE)", 30.5, 48, 2048, 4, 768, 151936,
          active_b=3.3, experts=128, top_k=8),
    Model("r1-32b", "DeepSeek-R1-Distill-Qwen-32B", 32.76, 64, 5120, 8, 27648, 152064),
    Model("qwq-32b", "QwQ-32B", 32.76, 64, 5120, 8, 27648, 152064),
    Model("r1-llama-70b", "DeepSeek-R1-Distill-Llama-70B", 70.55, 80, 8192, 8, 28672, 128256),
]

# name, 메모리 GiB, 대역폭 GB/s, compute capability
PRESETS = {
    "a100-40": ("NVIDIA A100 40GB", 40, 1555, 8.0),
    "a100-80": ("NVIDIA A100 80GB SXM", 80, 2039, 8.0),
    "h100-80": ("NVIDIA H100 80GB SXM", 80, 3350, 9.0),
    "a6000": ("NVIDIA RTX A6000", 48, 768, 8.6),
    "rtx4090": ("NVIDIA RTX 4090", 24, 1008, 8.9),
    "1080ti": ("NVIDIA GTX 1080 Ti", 11, 484, 6.1),
}

BANDWIDTH_BY_NAME = [  # (이름 조각, 최소 메모리 GiB, GB/s)
    ("A100", 60, 2039), ("A100", 0, 1555), ("H100", 0, 3350), ("H200", 0, 4800),
    ("L40S", 0, 864), ("A6000", 0, 768), ("4090", 0, 1008), ("3090", 0, 936),
    ("1080 Ti", 0, 484),
]


@dataclass
class Hardware:
    gpu_name: str | None
    gpu_mem: float  # GiB, 1장 기준
    n: int
    bw: float | None
    cc: float | None
    ram: float | None
    disk_free: float | None
    source: str

    @property
    def g1(self):
        """GPU 1장에서 실제로 쓸 수 있는 메모리 (CUDA 컨텍스트·단편화 제외)."""
        return max(self.gpu_mem * 0.92 - 1.0, 0) * GiB

    @property
    def ram_usable(self):
        return max((self.ram or 0) * 0.85 - 4, 0) * GiB


# ---------------------------------------------------------------- 감지

def detect_gpus():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        rows = [r.split(", ") for r in out.stdout.strip().splitlines() if r.strip()]
        if out.returncode == 0 and rows:
            return [(r[0], float(r[1]) / 1024, float(r[2])) for r in rows]
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        pass
    try:
        import torch
        if torch.cuda.is_available():
            gpus = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append((p.name, p.total_memory / GiB, float(f"{p.major}.{p.minor}")))
            return gpus
    except Exception:
        pass
    return []


def detect_unbound_nvidia():
    """드라이버가 안 잡혀도 장치 관리자에 NVIDIA 장치가 보이는지 (Windows 전용)."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-PnpDevice -Class Display | Where-Object FriendlyName -like '*NVIDIA*').FriendlyName"],
            capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def detect_ram_gib():
    try:
        import psutil
        return psutil.virtual_memory().total / GiB
    except ImportError:
        pass
    if sys.platform == "win32":
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = MemStatus()
        m.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / GiB
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GiB
    except (ValueError, OSError, AttributeError):
        return None


def guess_bandwidth(name, mem):
    for frag, min_mem, bw in BANDWIDTH_BY_NAME:
        if frag in name and mem >= min_mem:
            return bw
    return None


def build_hardware(a):
    if a.preset:
        name, mem, bw, cc = PRESETS[a.preset]
        ram = a.ram if a.ram is not None else 256
        hw = Hardware(name, a.gpu_mem or mem, a.num_gpus or 1, bw, cc, ram, a.disk,
                      f"가정 (--preset {a.preset}" + ("" if a.ram is not None else ", RAM 미지정→256GiB 가정") + ")")
        return hw, None
    gpus = detect_gpus()
    ram = a.ram if a.ram is not None else detect_ram_gib()
    disk = a.disk if a.disk is not None else shutil.disk_usage(a.disk_path).free / GiB
    if a.gpu_mem:
        return Hardware("사용자 지정 GPU", a.gpu_mem, a.num_gpus or 1, a.bandwidth, a.cc,
                        ram, disk, "사용자 지정"), None
    if not gpus:
        return Hardware(None, 0, 0, None, None, ram, disk, "감지"), detect_unbound_nvidia()
    name, mem, cc = gpus[0]
    return Hardware(name, mem, a.num_gpus or len(gpus), a.bandwidth or guess_bandwidth(name, mem),
                    cc, ram, disk, f"감지 (GPU {len(gpus)}장)"), None


# ---------------------------------------------------------------- 메모리 추정

def weight_bytes(m, bits):
    if bits >= 16:
        return m.params * 2
    group = 64 if bits <= 2 else 128
    body = m.params - m.emb_params
    return body * (bits + 32 / group) / 8 + m.emb_params * 2  # 그룹 scale/zero 포함, 임베딩은 bf16


def train_act_bytes(m, seq):
    """gradient checkpointing 기준 학습 활성: 층 경계 저장 + 한 층 재계산 + 청크 logit."""
    ckpt = seq * m.hidden * 2 * m.layers
    layer = seq * (m.hidden * 16 + m.inter_act * 4) * 2
    logits = min(seq, 2048) * m.vocab * 4 * 3
    return ckpt + layer + logits


def g(b):
    return f"{b / GiB:.1f}GiB"


def pad(text, width):
    """한글처럼 두 칸 차지하는 글자를 감안해 오른쪽을 공백으로 채운다."""
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(width - shown, 0)


def check_infer(m, bits, hw, a):
    w = weight_bytes(m, bits)
    free = hw.n * hw.g1 - w - hw.n * 1.5 * GiB
    kv_seq = m.kv_per_token * a.ctx
    conc = int(free // kv_seq) if free > 0 else 0
    status = OK if conc >= 8 else WARN if conc >= 1 else NO
    detail = f"가중치 {g(w)}, {a.ctx // 1024}K 시퀀스 동시 {conc}개 (KV {g(kv_seq)}/개)"
    if hw.bw:
        read = w * (m.active_b / m.params_b if m.active_b else 1)
        detail += f", batch-1 대역폭 상한 ~{hw.bw * hw.n * 1e9 / read:.0f} tok/s"
    return status, detail


def place_buffer(gpu_base, buf, ram_base, hw):
    """활성 버퍼를 GPU 에 둘 수 있으면 GPU, 아니면 CPU RAM 으로."""
    if gpu_base > hw.g1:
        return NO, f"블록 하나도 GPU 에 안 들어감 (필요 {g(gpu_base)})"
    if gpu_base + buf <= hw.g1:
        if ram_base > hw.ram_usable:
            return WARN, f"GPU {g(gpu_base + buf)} / CPU RAM {g(ram_base)} 필요 → RAM 부족, 디스크 오프로드(느림)"
        return OK, f"GPU {g(gpu_base + buf)} (활성 버퍼 {g(buf)} 포함), CPU RAM {g(ram_base)}"
    ram_need = ram_base + buf
    if ram_need > hw.ram_usable:
        return NO, f"활성 버퍼 {g(buf)} 를 둘 곳 없음 (CPU RAM {g(ram_need)} 필요) → calib 줄이기"
    return WARN, f"GPU {g(gpu_base)}, 활성 버퍼 {g(buf)} 는 CPU RAM 으로 (RAM {g(ram_need)} 사용, 전송 때문에 느림)"


def check_ptq(m, hw, tokens):
    gpu_base = m.block_params * 2 * 2 + m.hessian_bytes + 2 * GiB
    buf = tokens * m.hidden * 2 * 2
    return place_buffer(gpu_base, buf, m.params * 2 * 1.1, hw)


def check_block_tune(m, hw, a):
    mb_act = a.mb_tokens * (m.hidden * 16 + m.inter_act * 4) * 2
    gpu_base = m.block_params * 16 + m.block_params * 2 + mb_act + 2 * GiB
    buf = a.bt_tokens * m.hidden * 2 * 2
    return place_buffer(gpu_base, buf, m.params * 2 * 1.1, hw)


def check_e2e(m, hw, a):
    groups = (m.params - m.emb_params) / 64
    base = weight_bytes(m, 2) + groups * 2 * 16 + train_act_bytes(m, a.e2e_seq) + 2 * GiB
    teacher = m.params * 2
    if base > hw.g1:
        return NO, f"학생 모델+활성 {g(base)} 가 GPU 1장에 안 들어감 → --e2e-seq 줄이기"
    if base + teacher <= hw.g1 or (hw.n > 1 and teacher <= hw.g1 * (hw.n - 1)):
        return OK, f"학생 {g(base)} + 온라인 교사 {g(teacher)}"
    logit_disk = a.e2e_train_tokens * 64 * 8
    return WARN, (f"학생 {g(base)} 는 OK, 교사 {g(teacher)} 는 안 들어감 → 교사 top-64 logit 사전 계산 "
                  f"(디스크 ~{logit_disk / 1e9:.0f}GB, {a.e2e_train_tokens / 1e6:.0f}M 토큰 기준)")


def check_full_kd(m, hw, a):
    act = train_act_bytes(m, a.e2e_seq)
    per_gpu = (m.params * 16 + m.params * 2) / hw.n + act + 2 * GiB
    if per_gpu <= hw.g1:
        how = "단일 GPU" if hw.n == 1 else f"ZeRO-3 {hw.n}장"
        return OK, f"{how}, GPU당 {g(per_gpu)}"
    gpu_off = act + m.block_params * 2 * 3 + 2 * GiB
    ram_need = m.params * 16
    if gpu_off <= hw.g1 and ram_need <= hw.ram_usable:
        return WARN, (f"GPU당 {g(per_gpu)} 필요 → ZeRO-Offload 로 옵티마이저를 CPU RAM {g(ram_need)} 에, "
                      f"교사 logit 은 오프라인 (매우 느림)")
    return NO, f"GPU당 {g(per_gpu)}, 오프로드해도 CPU RAM {g(ram_need)} 필요"


# ---------------------------------------------------------------- 출력

def capability_notes(hw):
    cc = hw.cc
    if cc is None:
        return ["GPU 정보 없음: 아래 표는 GPU 0GiB 기준이라 대부분 [불가]로 나옴"]
    notes = []

    def add(ok, yes, no):
        notes.append(("  O " + yes) if ok else ("  X " + no))

    add(cc >= 7.0, "vLLM 지원 GPU", "vLLM 미지원 (sm70 이상 필요) → HF transformers 로 느리게만 가능")
    add(cc >= 8.0, "BF16·FlashAttention-2·Marlin W4A16 커널 (GPTQ/AWQ 4bit 고속 추론)",
        "BF16·FlashAttention-2·Marlin 불가 (sm80 이상 필요) → FP16 로, 양자화 속도 측정은 의미 약함")
    add(cc >= 8.0, "BitBLAS INT2/INT3·FLUTE 3/4bit 커널 (W2·W3 속도 측정)", "BitBLAS/FLUTE 불가")
    add(cc >= 8.9, "FP8 연산", "FP8 W8A8 연산 불가 → W8A8 비교는 INT8 (SmoothQuant) 로")
    add(cc >= 9.0, "Machete·FlashAttention-3 (Hopper)", "Machete·FlashAttention-3 불가 (Hopper 전용) — Marlin 으로 충분")
    add(cc >= 10.0, "NVFP4/MXFP4 하드웨어 연산", "NVFP4/MXFP4 실측 불가 (Blackwell 필요) → 정확도만 에뮬레이션으로")
    return notes


def software_notes(a):
    notes = []
    if sys.platform == "win32":
        notes.append("  ! Windows: vLLM·DeepSpeed·flash-attn·BitBLAS 는 네이티브 미지원 → Linux 또는 WSL2/Docker 권장")
    notes.append(f"  · Python {platform.python_version()}")
    if a.skip_software:
        return notes
    try:
        import torch
        cuda = torch.version.cuda or "없음(CPU 빌드)"
        notes.append(f"  · torch {torch.__version__}, CUDA {cuda}, GPU 사용 가능={torch.cuda.is_available()}")
    except Exception:
        notes.append("  · torch 없음")
    for mod, dist in [("transformers", "transformers"), ("accelerate", "accelerate"), ("datasets", "datasets"),
                      ("vllm", "vllm"), ("gptqmodel", "gptqmodel"), ("awq", "autoawq"),
                      ("llmcompressor", "llmcompressor"), ("lighteval", "lighteval"),
                      ("deepspeed", "deepspeed"), ("flash_attn", "flash-attn"), ("bitblas", "bitblas")]:
        if importlib.util.find_spec(mod) is None:
            notes.append(f"  - {dist}: 미설치")
        else:
            try:
                notes.append(f"  · {dist} {importlib.metadata.version(dist)}")
            except importlib.metadata.PackageNotFoundError:
                notes.append(f"  · {dist}: 설치됨")
    return notes


def main():
    p = argparse.ArgumentParser(description="QWER 실험 환경 판단기")
    p.add_argument("--preset", choices=sorted(PRESETS), help="GPU 가정 (감지 대신)")
    p.add_argument("--num-gpus", type=int, help="GPU 장수 (기본: 감지값 또는 1)")
    p.add_argument("--gpu-mem", type=float, help="GPU 1장 메모리 GiB (직접 지정)")
    p.add_argument("--bandwidth", type=float, help="GPU 메모리 대역폭 GB/s (직접 지정 시)")
    p.add_argument("--cc", type=float, help="compute capability (직접 지정 시, 예: 8.0)")
    p.add_argument("--ram", type=float, help="CPU RAM GiB")
    p.add_argument("--disk", type=float, help="여유 디스크 GiB")
    p.add_argument("--disk-path", default=".", help="여유 공간을 잴 경로 (기본: 현재 폴더)")
    p.add_argument("--models", help="쉼표로 구분한 모델 키 (기본: 전체). 키: " + ",".join(m.key for m in MODELS))
    p.add_argument("--ctx", type=int, default=32768, help="추론 최대 길이 (기본 32768)")
    p.add_argument("--ptq-tokens", type=int, default=128 * 2048, help="표준 PTQ calib 토큰 (기본 128×2048)")
    p.add_argument("--heavy-tokens", type=int, default=4096 * 2048,
                   help="대량 추론 트레이스 calib 토큰 (기본 4096×2048, LAQuant 설정)")
    p.add_argument("--bt-tokens", type=int, default=4096 * 2048, help="블록 튜닝 학습 토큰 (기본 4096×2048)")
    p.add_argument("--mb-tokens", type=int, default=2 * 2048, help="블록 튜닝 미니배치 토큰")
    p.add_argument("--e2e-seq", type=int, default=8192, help="E2E 증류 창 길이 (기본 8192)")
    p.add_argument("--e2e-train-tokens", type=float, default=50e6, help="E2E 학습 총 토큰 (교사 logit 디스크 추정용)")
    p.add_argument("--skip-software", action="store_true", help="파이썬 패키지 확인 생략")
    a = p.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass

    hw, unbound = build_hardware(a)
    if a.cc is not None:
        hw.cc = a.cc
    models = MODELS
    if a.models:
        keys = [k.strip() for k in a.models.split(",")]
        unknown = [k for k in keys if k not in {m.key for m in MODELS}]
        if unknown:
            p.error(f"모르는 모델 키: {', '.join(unknown)}")
        models = [m for m in MODELS if m.key in keys]

    print("=" * 78)
    print(f"QWER 실험 환경 판단  —  {hw.source}")
    print("=" * 78)
    if hw.gpu_name:
        bw = f", 대역폭 {hw.bw:.0f}GB/s" if hw.bw else ""
        cc = f", sm{hw.cc:.1f}".replace(".", "") if hw.cc else ""
        print(f"GPU   : {hw.gpu_name} × {hw.n}장, 1장 {hw.gpu_mem:.0f}GiB (실사용 ~{hw.g1 / GiB:.0f}GiB){bw}{cc}")
    else:
        print("GPU   : 사용 가능한 CUDA GPU 없음")
        if unbound:
            print(f"        장치는 보임: {unbound} → 드라이버 설치/재설치 필요 (nvidia-smi 실패)")
    print(f"RAM   : {hw.ram:.0f}GiB (실사용 ~{hw.ram_usable / GiB:.0f}GiB)" if hw.ram else "RAM   : 알 수 없음")
    print(f"디스크: 여유 {hw.disk_free:.0f}GiB" if hw.disk_free is not None else "디스크: 미지정")

    print("\n[GPU 기능]")
    print("\n".join(capability_notes(hw)))
    if not a.preset:
        print("\n[소프트웨어]")
        print("\n".join(software_notes(a)))

    if hw.n == 0:
        print("\nGPU 가 없어 모델별 판단을 건너뜀. 다른 장비는 예: --preset a100-80 --ram 512 로 가정해 볼 것.")
        return

    print(f"\n[모델별 판단]  {OK} 바로 가능  {WARN} 우회하면 가능(느리거나 조건 있음)  {NO} 이 환경에선 불가")
    summary = {}
    for m in models:
        kv = m.kv_per_token * a.ctx
        print(f"\n■ {m.name}  ({m.params_b:g}B{f', 활성 {m.active_b:g}B' if m.active_b else ''}, "
              f"BF16 {g(m.params * 2)}, KV {a.ctx // 1024}K {g(kv)}/시퀀스)")
        rows = [
            ("BF16 추론 · 교사 트레이스 생성", check_infer(m, 16, hw, a)),
            ("W4G128 추론", check_infer(m, 4, hw, a)),
            ("W3G128 추론", check_infer(m, 3, hw, a)),
            ("W2G64 추론", check_infer(m, 2, hw, a)),
            ("PTQ (GPTQ/AWQ/QWER-PTQ) 표준 calib", check_ptq(m, hw, a.ptq_tokens)),
            (f"PTQ 대량 추론 calib ({a.heavy_tokens / 1e6:.1f}M tok)", check_ptq(m, hw, a.heavy_tokens)),
            ("QWER-BT 블록 튜닝 (EfficientQAT 형)", check_block_tune(m, hw, a)),
            (f"QWER-E2E W2 자기증류 ({a.e2e_seq // 1024}K 창)", check_e2e(m, hw, a)),
            ("전체 파라미터 QAT/KD (Reasoning-QAT 형)", check_full_kd(m, hw, a)),
        ]
        for label, (status, detail) in rows:
            print(f"  {status} {pad(label, 44)} {detail}")
        summary[m.key] = (m, {label: status for label, (status, _) in rows})

    print("\n[요약]")
    core = ["BF16 추론 · 교사 트레이스 생성", "W3G128 추론", "PTQ (GPTQ/AWQ/QWER-PTQ) 표준 calib",
            "QWER-BT 블록 튜닝 (EfficientQAT 형)"]
    e2e_label = f"QWER-E2E W2 자기증류 ({a.e2e_seq // 1024}K 창)"
    groups = {
        "주 실험(BF16 트레이스·W3 추론·PTQ·블록 튜닝) 전부 바로 가능":
            [m.name for m, st in summary.values() if all(st[c] == OK for c in core)],
        "주 실험 가능하나 일부 우회 필요":
            [m.name for m, st in summary.values()
             if all(st[c] != NO for c in core) and any(st[c] == WARN for c in core)],
        "주 실험 중 불가 항목 있음":
            [m.name for m, st in summary.values() if any(st[c] == NO for c in core)],
        "QWER-E2E 바로 가능": [m.name for m, st in summary.values() if st[e2e_label] == OK],
    }
    for title, names in groups.items():
        print(f"  · {title}: {', '.join(names) if names else '없음'}")
    if hw.disk_free is not None:
        need = sum(m.params * (2 + 1.2) for m in models) / GiB + 150
        verdict = OK if hw.disk_free >= need else WARN
        print(f"  {verdict} 디스크: 선택 모델 체크포인트+양자화본+데이터 ~{need:.0f}GiB 필요, 여유 {hw.disk_free:.0f}GiB")
    print("\n※ 추정치(±20%). KV 는 BF16 기준이며 FP8/INT8 KV 를 쓰면 동시 시퀀스가 약 2배.")


if __name__ == "__main__":
    main()
