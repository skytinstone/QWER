"""실행 상태(status.json), 재개, 단계 산출물(그림·표·수치) 기록.

상태는 work_dir/<run>/status.json 에 원자적으로 쓴다. 세션이 끊기면 heartbeat 가 멈추고,
다음 실행이 그 상태를 읽어 끝난 단계는 건너뛰고 진행 중이던 단계는 저장된 단위부터 다시 한다.
"""
import json
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

KST = timezone(timedelta(hours=9))
HEARTBEAT_SEC = 15
STALE_SEC = 90  # heartbeat 가 이보다 오래 멈추면 죽은 실행으로 본다


def fmt_ts(ts, with_date=True):
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts, KST).strftime("%m-%d %H:%M" if with_date else "%H:%M:%S")


def fmt_dur(sec):
    if sec is None:
        return "-"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}시간 {m:02d}분" if h else f"{m}분 {s:02d}초"


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def run_alive(status):
    """status.json 의 실행이 아직 살아 있는가. 같은 머신이면 프로세스를 직접 확인하고, 아니면 heartbeat 로 판단."""
    hb = status.get("heartbeat")
    if status.get("state") != "running" or not hb or time.time() - hb >= STALE_SEC:
        return False
    if status.get("host") == socket.gethostname():
        return pid_alive(status.get("pid"))
    return True


class StageNotReady(Exception):
    """아직 구현되지 않았거나 필요한 도구가 없어 지금은 못 하는 단계. 파이프라인은 다음 단계로 넘어간다."""


class AlreadyRunning(Exception):
    pass


@dataclass
class StageSpec:
    name: str
    title: str
    fn: Callable
    est_minutes: float = 10
    requires: list = field(default_factory=list)


@dataclass
class Paths:
    run: str
    work: Path      # 큰 파일·진행 중 상태 (Colab 이면 Google Drive)
    repo: Path      # git 으로 올라가는 저장소
    models: Path    # 양자화 모델 (용량 큼, 다시 만들 수 있음)
    to_paper: bool = True  # False(시험 실행)면 그림·표를 논문이 아니라 results/<run>/paper_preview 에

    @property
    def status(self):
        return self.work / "status.json"

    @property
    def log(self):
        return self.work / "log.txt"

    @property
    def results(self):
        return self.repo / "results" / self.run

    @property
    def paper(self):
        return self.repo / "paper" if self.to_paper else self.results / "paper_preview"

    @classmethod
    def from_config(cls, cfg, config_path):
        base = Path(config_path).resolve().parent.parent  # configs/ 의 부모 = 저장소 루트

        def resolve(p, default):
            p = Path(os.path.expandvars(os.path.expanduser(p or default)))
            return p if p.is_absolute() else (base / p).resolve()

        run = cfg["run_name"]
        work = resolve(cfg.get("work_dir"), "work") / run
        return cls(run=run, work=work, repo=resolve(cfg.get("repo_dir"), "."),
                   models=resolve(cfg.get("models_dir"), str(work / "models")), to_paper=cfg.get("paper", True))


class RunState:
    def __init__(self, paths: Paths, specs):
        self.paths = paths
        self._lock = threading.RLock()
        self._last_save = 0
        data = read_json(paths.status) or {"run": paths.run, "created": time.time(), "sessions": [], "stages": {}}
        data["order"] = [s.name for s in specs]
        data["titles"] = {s.name: s.title for s in specs}
        data["est_minutes"] = {s.name: s.est_minutes for s in specs}
        for s in specs:
            data["stages"].setdefault(s.name, {"status": "pending", "attempts": 0, "active_seconds": 0})
        self.data = data

    def stage(self, name):
        return self.data["stages"][name]

    def save(self, force=True):
        with self._lock:
            now = time.time()
            if not force and now - self._last_save < 2:
                return
            self.data["heartbeat"] = now
            atomic_write_json(self.paths.status, self.data)
            self._last_save = now

    def check_not_running(self):
        hb = self.data.get("heartbeat")
        if run_alive(self.data):
            raise AlreadyRunning(
                f"다른 실행이 {int(time.time() - hb)}초 전까지 살아 있었음 "
                f"(host={self.data.get('host')}, pid={self.data.get('pid')}). 중복 실행 방지로 멈춤.")

    def start_heartbeat(self):
        stop = threading.Event()

        def beat():
            while not stop.wait(HEARTBEAT_SEC):
                self.save()

        threading.Thread(target=beat, daemon=True).start()
        return stop


class UnitStore:
    """단계 안의 작업 단위(문제 하나, 양자화 설정 하나 등)를 jsonl 로 한 줄씩 쌓는다. 재개 시 이미 한 단위는 건너뛴다."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def records(self):
        out = []
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # 쓰다가 끊긴 마지막 줄
        except FileNotFoundError:
            pass
        return out

    def done(self):
        return {r["key"] for r in self.records()}

    def add(self, key, **record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, **record}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


class StageContext:
    """단계 함수가 받는 도구 모음: 진행률, 로그, 재개용 저장소, 논문용 그림·표 저장."""

    def __init__(self, spec, cfg, paths: Paths, state: RunState):
        self.spec = spec
        self.name = spec.name
        self.cfg = cfg
        self.paths = paths
        self.state = state
        self.st = state.stage(spec.name)
        self.results = paths.results / spec.name
        self.results.mkdir(parents=True, exist_ok=True)
        self.work = paths.work / "stages" / spec.name
        self.work.mkdir(parents=True, exist_ok=True)
        self._artifacts_path = self.results / "artifacts.json"
        self.artifacts = read_json(self._artifacts_path, [])

    # ---- 진행 상황
    def progress(self, done, total, msg=None):
        now = time.time()
        p = self.st.get("progress") or {}
        if (self.st.get("rate_base") or {}).get("attempt") != self.st["attempts"] or done < p.get("done", 0):
            # 이번 시도에서 처음 보고된 지점부터 속도를 잰다 (재개 직후 이미 한 분량 때문에 ETA 가 틀어지지 않게)
            self.st["rate_base"] = {"attempt": self.st["attempts"], "done": done, "t": now}
        self.st["progress"] = {"done": done, "total": total, "msg": msg or p.get("msg"), "t": now}
        self.state.save(force=False)

    def step(self, msg):
        """진행률은 그대로 두고 지금 하는 일만 바꾼다."""
        p = self.st["progress"] = self.st.get("progress") or {"done": 0, "total": 0}  # --redo 는 None 으로 초기화함
        p["msg"] = msg
        self.log(msg)
        self.state.save(force=False)

    def log(self, msg):
        line = f"[{fmt_ts(time.time())}] [{self.name}] {msg}"
        print(line, flush=True)
        with open(self.paths.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ---- 재개
    def units(self, name="units"):
        return UnitStore(self.results / f"{name}.jsonl")

    def work_units(self, name):
        """git 에 올리기엔 큰 기록(생성 텍스트 등)은 work 쪽에."""
        return UnitStore(self.work / f"{name}.jsonl")

    # ---- 논문 산출물
    def figure(self, fig, name, caption, block="main", width=r"0.9\linewidth"):
        """그림을 paper/figures/ 에 PDF·PNG 로 저장하고 이 단계의 논문 블록에 등록한다."""
        figdir = self.paths.paper / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.name}_{name}"
        fig.savefig(figdir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(figdir / f"{stem}.png", bbox_inches="tight", dpi=200)
        self._register({"kind": "figure", "name": stem, "caption": caption, "block": block, "width": width})
        self.log(f"그림 저장: paper/figures/{stem}.pdf")

    def table(self, columns, rows, name, caption, block="main", fmt="{:.1f}"):
        """표를 LaTeX(booktabs)·Markdown·CSV 로 저장하고 논문 블록에 등록한다."""
        tabdir = self.paths.paper / "tables"
        tabdir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.name}_{name}"

        def cell(v):
            if v is None:
                return "--"
            return fmt.format(v) if isinstance(v, float) else str(v)

        cells = [[cell(v) for v in r] for r in rows]
        tex_esc = lambda s: s.replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")
        tex = [r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", r"\toprule",
               " & ".join(tex_esc(c) for c in columns) + r" \\", r"\midrule"]
        tex += [" & ".join(tex_esc(c) for c in r) + r" \\" for r in cells]
        tex += [r"\bottomrule", r"\end{tabular}"]
        (tabdir / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
        md = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        md += ["| " + " | ".join(r) + " |" for r in cells]
        (tabdir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        with open(self.results / f"{name}.csv", "w", encoding="utf-8") as f:
            f.write(",".join(columns) + "\n")
            f.writelines(",".join(r) + "\n" for r in cells)
        self._register({"kind": "table", "name": stem, "caption": caption, "block": block})
        self.log(f"표 저장: paper/tables/{stem}.tex")

    def note(self, text, block="main"):
        """논문 블록에 자동 생성 문장(수치 요약 등)을 넣는다."""
        self._register({"kind": "note", "name": f"note{len(self.artifacts)}", "text": text, "block": block})

    def metrics(self, **values):
        path = self.results / "metrics.json"
        data = read_json(path, {})
        data.update(values)
        atomic_write_json(path, data)

    def _register(self, art):
        self.artifacts = [a for a in self.artifacts if a["name"] != art["name"]] + [art]
        atomic_write_json(self._artifacts_path, self.artifacts)

    # ---- 다른 단계 결과 읽기
    def stage_results(self, name):
        return self.paths.results / name


def host_info():
    return {"host": socket.gethostname(), "pid": os.getpid()}
