"""실행 모니터: launch 로그·결과 파일·nvidia-smi 로 현재 단계, 시작·경과 시간, 예상 종료 시각, GPU 상태를 만든다.

보기 전용이다(아무것도 쓰거나 멈추지 않는다). runpod/monitor.ipynb 와 `python scripts/run_acl.py monitor <model>` 가 쓴다.
시각: 로그는 컨테이너 시계(RunPod 은 보통 UTC)로 찍힌다. 계산은 컨테이너 시계로 하고 표시할 때 KST 를 같이 보인다.
예상 시간은 추정치다: 진행 중인 셀은 지금 셀의 속도, 남은 셀은 끝난 셀의 실측 속도(같은 벤치마크), 그것도 없으면 파일럿 기준.
"""
import datetime as dt
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import calib, data, quantize, store
from .cells import ROOT, axes, parse

KST = dt.timezone(dt.timedelta(hours=9))
_TS = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
RE_START = re.compile(rf"^\[launch\] {_TS} tiers=(\S+) model=(\S+)(?: commit=(\S+))?(?: gpu=(.*))?$")
RE_STEP = re.compile(rf"^\[launch\] {_TS} ▶ (.+) \(시도 (\d+)\)$")
RE_DONE = re.compile(rf"^\[launch\] {_TS} 완료")
RE_STOP = re.compile(r"^\[launch\] 중단: (.*)$")
RE_QUANT = re.compile(r"^\[quant\] (\S+) 층 (\d+)/(\d+) \(([\d.]+)분\)")
RE_EVAL0 = re.compile(r"^\[eval\] (\S+): (\d+)/(\d+) 완료, (\d+) 남음")
RE_SYNC = re.compile(r"^\[sync\] (.*)$")
RE_RUNMODEL = re.compile(r"^\[launch\] 실행 모델: (\S+) ")   # 스모크 실패로 모델이 빠졌을 때

DEFAULT_QUANT_MIN = {"q4b": 25.0, "r1q7": 50.0, "q4h": 25.0, "r1q1": 12.0, "q3r1": 55.0, "r1l8": 55.0}   # 실측이 없을 때 양자화 1개 (분)
DEFAULT_CALIB_MIN = {"openr1": 90.0, "numina": 90.0, "wiki": 2.0}  # 궤적 생성(재사용이면 바로 끝남)
MATH500_FACTOR = 0.35  # 실측이 없을 때 MATH-500 샘플은 AIME 샘플보다 짧다고 본 비율 (대략)


def _ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def _now():
    return dt.datetime.now()  # 컨테이너 시계 (로그와 같은 시계)


def to_kst(t):
    """컨테이너 현지 시각(naive) → KST 문자열."""
    if t is None:
        return "-"
    local = t.replace(tzinfo=dt.datetime.now().astimezone().tzinfo)
    return local.astimezone(KST).strftime("%m-%d %H:%M KST")


def fmt_dur(sec):
    if sec is None:
        return "-"
    sec = int(max(sec, 0))
    h, m = divmod(sec // 60, 60)
    return f"{h}시간 {m:02d}분" if h else f"{m}분"


def log_path(model):
    return data.work_dir() / "logs" / f"acl_{session_name(model)}.log"


def session_name(model):
    """launch.sh 와 같은 규칙: 모델 목록 "q4h,q4b" → "q4h-q4b"."""
    return model.replace(",", "-")


def parse_log(text):
    """launch 로그 → 실행(run) 목록. 마지막 run 이 현재 실행이다."""
    runs = []
    cur = None
    for line in text.splitlines():
        line = line.rstrip()
        m = RE_START.match(line)
        if m:
            cur = {"start": _ts(m.group(1)), "tiers": m.group(2).split(","), "model": m.group(3), "commit": m.group(4),
                   "gpu": (m.group(5) or "").strip(), "steps": [], "quant": {}, "eval0": {}, "sync": [], "done": None,
                   "stopped": None}
            runs.append(cur)
            continue
        if cur is None:
            continue
        if m := RE_STEP.match(line):
            cur["steps"].append({"t": _ts(m.group(1)), "step": m.group(2), "attempt": int(m.group(3))})
        elif m := RE_QUANT.match(line):
            cur["quant"][m.group(1)] = {"j": int(m.group(2)), "n": int(m.group(3)), "min": float(m.group(4))}
        elif m := RE_EVAL0.match(line):
            cur["eval0"].setdefault(m.group(1), int(m.group(2)))  # 셀을 시작할 때 이미 있던 샘플 수(첫 줄)
        elif m := RE_SYNC.match(line):
            cur["sync"].append(m.group(1))
        elif m := RE_RUNMODEL.match(line):
            cur["model"] = m.group(1)
        elif m := RE_DONE.match(line):
            cur["done"] = _ts(m.group(1))
        elif m := RE_STOP.match(line):
            cur["stopped"] = m.group(1)
    return runs


def step_durations(run, now=None):
    """[(step, 시작, 끝 또는 None)] — 같은 단계의 재시도는 마지막 시도 기준."""
    out = []
    st = run["steps"]
    for i, s in enumerate(st):
        end = st[i + 1]["t"] if i + 1 < len(st) else run["done"]
        out.append((s["step"], s["t"], end))
    return out


def expected_samples(cell):
    _, k = cell.sampling()
    return sum(data.EXPECTED[b] for b in axes()["benchmarks"][cell.bench]) * k


def samples_done(cell):
    recs = [r for r in store.read(store.cell_path(cell)) if r.get("cell") == cell.id]
    return len({(r["problem_id"], r["sample_idx"]) for r in recs}), recs


def step_is_done(step):
    kind, *args = step.split()
    if kind == "calib":   # "calib <model> <source> [--seed S]"
        seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
        return calib.windows_path(args[0], args[1], seed).exists()
    if kind == "quant":
        try:
            return quantize.is_done(parse(args[0]))
        except RuntimeError:
            return False
    if kind == "eval":
        c = parse(args[0])
        return samples_done(c)[0] >= expected_samples(c)
    return False


def pilot_sec_per_sample():
    for p in sorted((ROOT / "results" / "acl" / "pilot").glob("pilot_*.json")):
        r = json.loads(p.read_text())
        return r["seconds"] / max(r["n"], 1)
    return None


def plan_steps(run):
    from .evaluate import steps

    return [" ".join(s) for t in run["tiers"] for s in steps(t, run["model"])]


def estimate(run, now=None):
    """단계별 상태와 남은 시간(초) 추정."""
    now = now or _now()
    plan = plan_steps(run)
    durs = step_durations(run, now)
    started = {s: (t0, t1) for s, t0, t1 in durs}
    # 끝난 eval 셀의 실측 속도 (벤치마크별 초/샘플), 끝난 quant 의 실측 시간
    rate = {}
    quant_secs = []
    for s, t0, t1 in durs:
        if t1 is None:
            continue
        kind, arg = s.split()[0], s.split()[-1]
        if kind == "quant" and step_is_done(s):
            quant_secs.append((t1 - t0).total_seconds())
        if kind == "eval":
            c = parse(arg)
            n0 = run["eval0"].get(c.id, 0)
            n1 = samples_done(c)[0]
            if n1 > n0:
                rate.setdefault(c.bench, []).append((t1 - t0).total_seconds() / (n1 - n0))
    rate = {b: sum(v) / len(v) for b, v in rate.items()}
    pilot = pilot_sec_per_sample()
    model = run["model"]
    rows, remaining = [], 0.0
    current = durs[-1][0] if durs and durs[-1][2] is None and not run["stopped"] else None
    for s in plan:
        kind, arg = s.split()[0], s.split()[-1]
        done = step_is_done(s)
        row = {"step": s, "state": "완료" if done else ("진행 중" if s == current else "대기"), "start": None,
               "elapsed": None, "eta": None, "progress": "", "basis": ""}
        if s in started:
            row["start"] = started[s][0]
            end = started[s][1] or now
            row["elapsed"] = (end - started[s][0]).total_seconds()
        if done:
            if kind == "eval":
                row["progress"] = f"{expected_samples(parse(arg))}/{expected_samples(parse(arg))}"
            rows.append(row)
            continue
        if kind == "calib":
            src = s.split()[2]
            est = DEFAULT_CALIB_MIN.get(src, 30.0) * 60
            row["basis"] = "기본값"
            row["eta"] = max(est - (row["elapsed"] or 0), 60) if s == current else est
        elif kind == "quant":
            prefix = parse(arg).prefix
            q = run["quant"].get(prefix)
            if s == current and q and q["j"]:
                row["progress"] = f"층 {q['j']}/{q['n']}"
                row["eta"] = q["min"] * 60 / q["j"] * (q["n"] - q["j"])
                row["basis"] = "현재 층 속도"
            else:
                row["eta"] = (sum(quant_secs) / len(quant_secs)) if quant_secs else DEFAULT_QUANT_MIN.get(model, 40) * 60
                row["basis"] = "끝난 양자화 평균" if quant_secs else "기본값"
        elif kind == "eval":
            c = parse(arg)
            n_exp = expected_samples(c)
            n_now = samples_done(c)[0]
            row["progress"] = f"{n_now}/{n_exp}"
            left = n_exp - n_now
            n0 = run["eval0"].get(c.id)
            if s == current and n0 is not None and n_now - n0 >= 5 and row["elapsed"]:
                spr = row["elapsed"] / (n_now - n0)
                row["basis"] = "현재 셀 속도"
            elif c.bench in rate:
                spr = rate[c.bench]
                row["basis"] = "끝난 셀 실측"
            elif pilot:
                spr = pilot * (MATH500_FACTOR if c.bench == "math500" else 1.0)
                row["basis"] = "파일럿(보수적)"
            else:
                spr, row["basis"] = 45.0, "기본값"
            row["eta"] = left * spr
        remaining += row["eta"] or 0
        rows.append(row)
    return {"rows": rows, "remaining": remaining, "current": current, "finish": now + dt.timedelta(seconds=remaining)}


def gpu_status():
    if not shutil.which("nvidia-smi"):
        return None
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()
    except (subprocess.SubprocessError, OSError):
        return None
    gpus = []
    for line in out:
        f = [x.strip() for x in line.split(",")]
        gpus.append({"name": f[0], "util": f[1], "mem_used": f[2], "mem_total": f[3], "temp": f[4], "power": f[5],
                     "power_limit": f[6]})
    return gpus


def tmux_alive(model):
    if not shutil.which("tmux"):
        return None
    return subprocess.run(["tmux", "has-session", "-t", f"acl_{session_name(model)}"], capture_output=True).returncode == 0


def disk_usage():
    out = {}
    for name in ("models", "hf_cache", "calib"):
        p = data.work_dir() / name
        if name == "hf_cache":
            p = Path(os.environ.get("HF_HOME", p))
        total = 0
        if p.exists():
            for root, _, files in os.walk(p):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
        out[name] = total / 1e9
    return out


def collect(model, now=None):
    now = now or _now()
    lp = log_path(model)
    runs = parse_log(lp.read_text(encoding="utf-8", errors="replace")) if lp.exists() else []
    run = runs[-1] if runs else None
    res = {"model": model, "now": now, "log": str(lp), "run": run, "first_start": runs[0]["start"] if runs else None,
           "tmux": tmux_alive(model), "gpu": gpu_status(), "disk": disk_usage(), "est": None}
    if run:
        res["est"] = estimate(run, now)
    return res


def report(model, now=None):
    """사람이 읽는 요약 텍스트."""
    r = collect(model, now)
    L = [f"=== QWER ACL 모니터 · {model} · {to_kst(r['now'])} (컨테이너 {r['now']:%m-%d %H:%M}) ==="]
    run = r["run"]
    if not run:
        L.append(f"launch 로그 없음: {r['log']} (아직 시작 전이거나 ACL_WORK 가 다름)")
    else:
        state = ("완료" if run["done"] else f"중단: {run['stopped']}" if run["stopped"]
                 else "실행 중" if r["tmux"] else "실행 중 아님(tmux 세션 없음)")
        est = r["est"]
        L += [f"상태        : {state}",
              f"등급        : {', '.join(run['tiers'])} · commit {run['commit']}",
              f"시작        : {to_kst(run['start'])}" + (f" (첫 시작 {to_kst(r['first_start'])})"
                                                        if r["first_start"] != run["start"] else ""),
              f"경과        : {fmt_dur(((run['done'] or r['now']) - run['start']).total_seconds())}",
              f"현재 단계   : {est['current'] or '-'}"]
        cur = next((x for x in est["rows"] if x["step"] == est["current"]), None)
        if cur:
            L.append(f"  진행 {cur['progress'] or '-'} · 이 단계 경과 {fmt_dur(cur['elapsed'])} · 남은 {fmt_dur(cur['eta'])} ({cur['basis']})")
        n_done = sum(x["state"] == "완료" for x in est["rows"])
        L += [f"단계        : {n_done}/{len(est['rows'])} 완료",
              f"남은 시간   : 약 {fmt_dur(est['remaining'])} (추정)",
              f"예상 종료   : {to_kst(est['finish'])}" if not run["done"] else f"종료        : {to_kst(run['done'])}"]
        if run["sync"]:
            L.append(f"마지막 push : {run['sync'][-1]}")
    for g in r["gpu"] or []:
        L.append(f"GPU         : {g['name']} · 사용률 {g['util']}% · 메모리 {g['mem_used']}/{g['mem_total']} MiB · "
                 f"{g['temp']}°C · {g['power']}/{g['power_limit']} W")
    if r["gpu"] is None:
        L.append("GPU         : nvidia-smi 없음")
    d = r["disk"]
    L.append(f"디스크(QWER): 양자화 모델 {d['models']:.1f} GB · HF 캐시 {d['hf_cache']:.1f} GB · calib {d['calib']:.1f} GB")
    return "\n".join(L)


def step_table(model, now=None):
    r = collect(model, now)
    if not r["est"]:
        return "실행 기록 없음"
    L = [f"{'단계':<44} {'상태':<6} {'진행':>9} {'시작':>16} {'경과':>10} {'남은(추정)':>10}  근거"]
    for x in r["est"]["rows"]:
        L.append(f"{x['step']:<44} {x['state']:<6} {x['progress']:>9} {to_kst(x['start']) if x['start'] else '-':>16} "
                 f"{fmt_dur(x['elapsed']):>10} {fmt_dur(x['eta']) if x['state'] != '완료' else '-':>10}  {x['basis']}")
    return "\n".join(L)


def tail(model, n=30):
    lp = log_path(model)
    if not lp.exists():
        return f"로그 없음: {lp}"
    return "\n".join(lp.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
