"""파이프라인 실행기: 단계를 순서대로 돌리고, 끊기면 이어서, 끝난 단계는 논문 조각 생성 + git 업로드.

    python -m calibinfl.pipeline --config configs/qwen3_4b.json             # 실행 또는 재개
    python -m calibinfl.pipeline --config configs/qwen3_4b.json --supervise 3   # 비정상 종료 시 3번까지 자동 재시작
    python -m calibinfl.pipeline --config configs/qwen3_4b.json --redo ptq      # 특정 단계 다시

노트북에서는 launch() 로 백그라운드 실행하고 calibinfl.monitor.watch() 로 지켜본다.
"""
import _thread
import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import gitsync, paper
from .runtime import (AlreadyRunning, Paths, RunState, StageContext, StageNotReady,
                      atomic_write_json, fmt_ts, host_info, read_json, run_alive)

PKG_ROOT = Path(__file__).resolve().parent.parent
EXIT_FINISHED, EXIT_PARTIAL, EXIT_ALREADY, EXIT_INTERRUPTED = 0, 3, 4, 130


class Interrupted(BaseException):
    pass


def load(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    paths = Paths.from_config(cfg, config_path)
    module = importlib.import_module(f"calibinfl.stages.{cfg.get('pipeline', 'experiments')}")
    return cfg, paths, module.specs(cfg)


def _log(paths, msg):
    line = f"[{fmt_ts(time.time())}] {msg}"
    print(line, flush=True)
    paths.work.mkdir(parents=True, exist_ok=True)
    with open(paths.log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _restore_from_git(state, paths, specs):
    """work_dir 를 잃어도(새 런타임, Drive 미연결 등) git 에 올라간 DONE 표시로 끝난 단계를 복원한다."""
    for s in specs:
        marker = read_json(paths.results / s.name / "DONE.json")
        st = state.stage(s.name)
        if marker and st["status"] != "done":
            st.update(status="done", finished=marker.get("finished"),
                      active_seconds=marker.get("active_seconds", 0), restored_from_git=True)


def run(config_path, redo=()):
    cfg, paths, specs = load(config_path)
    paths.work.mkdir(parents=True, exist_ok=True)
    state = RunState(paths, specs)
    try:
        state.check_not_running()
    except AlreadyRunning as e:
        _log(paths, str(e))
        return EXIT_ALREADY
    _restore_from_git(state, paths, specs)
    for name in redo:
        state.stage(name).update(status="pending", progress=None, rate_base=None)
        (paths.results / name / "DONE.json").unlink(missing_ok=True)
    for st in state.data["stages"].values():
        if st["status"] == "running":  # 지난 세션이 갑자기 끊긴 흔적
            st["status"] = "interrupted"
    state.data.update(state="running", current=None, **host_info())
    state.data["sessions"].append({"start": time.time(), **host_info()})
    state.save()
    stop_beat = state.start_heartbeat()
    log = lambda m: _log(paths, m)

    def on_term(signum, frame):
        raise Interrupted(f"signal {signum}")

    signal.signal(signal.SIGTERM, on_term)
    log(f"=== {paths.run} 실행 (세션 {len(state.data['sessions'])}) ===")

    limit = cfg.get("max_gpu_hours")
    # 이번 세션(런타임)의 시간 상한: 남은 컴퓨팅 단위로 정한다. 끝까지 못 갈 단계는 시작하지 않고(낭비 없음),
    # 예상보다 길어져 상한에 닿으면 저장 후 멈춘다(문제 단위로 저장돼 다음에 이어서 가능).
    sess_limit, sess_start = cfg.get("session_gpu_hours"), time.time()

    def sess_left():
        return sess_limit - (time.time() - sess_start) / 3600

    if sess_limit:
        log(f"이번 세션 시간 상한: {sess_limit:.1f}시간 (남은 컴퓨팅 단위 기준)")

        def sess_guard():
            while not stop_beat.wait(30):
                if sess_left() <= 0:
                    state.data["budget_stop"] = True
                    log(f"세션 시간 상한 {sess_limit:.1f}시간 도달 → 저장 후 멈춤")
                    _thread.interrupt_main()
                    return

        threading.Thread(target=sess_guard, daemon=True).start()

    def used_hours():
        now = time.time()
        return sum(st.get("active_seconds", 0) + (now - st["attempt_started"] if st["status"] == "running" else 0)
                   for st in state.data["stages"].values()) / 3600

    if limit:
        log(f"GPU 예산: 지금까지 {used_hours():.1f}시간 사용 / 상한 {limit}시간")

        def budget_guard():
            # 상한을 넘으면 메인 스레드에 중단을 걸어 Ctrl+C 와 같은 경로로 상태를 저장하고 멈춘다
            while not stop_beat.wait(30):
                if used_hours() >= limit:
                    state.data["budget_stop"] = True
                    log(f"GPU 예산 상한 {limit}시간 도달 → 저장 후 멈춤 (configs 의 max_gpu_hours 를 올리면 이어서 진행)")
                    _thread.interrupt_main()
                    return

        threading.Thread(target=budget_guard, daemon=True).start()
        if used_hours() >= limit:
            state.data["budget_stop"] = True
            log(f"이미 GPU 예산 상한 {limit}시간을 썼음 → 시작하지 않음")
            stop_beat.set()
            state.data.update(state="interrupted")
            state.save()
            return EXIT_INTERRUPTED
    state.data["budget_stop"] = False
    final = "finished"
    try:
        for spec in specs:
            st = state.stage(spec.name)
            if st["status"] == "done":
                continue
            missing = [r for r in spec.requires if state.stage(r)["status"] != "done"]
            if missing:
                st.update(status="waiting", reason="선행 단계 미완료: " + ", ".join(missing))
                state.save()
                continue
            if sess_limit and spec.est_minutes / 60 > sess_left():
                st.update(status="pending", reason=f"세션 시간 부족: 남은 {sess_left():.1f}시간 < 예상 {spec.est_minutes / 60:.1f}시간")
                state.data["budget_stop"] = True
                log(f"⏭ {spec.title}: 남은 {sess_left():.1f}시간으로는 예상 {spec.est_minutes / 60:.1f}시간을 못 채움 → 시작 안 함")
                state.save()
                continue
            resumed = st["status"] == "interrupted" or bool((st.get("progress") or {}).get("done"))
            attempt_start = time.time()
            st.update(status="running", reason=None, error=None, attempt_started=attempt_start)
            st.setdefault("started", attempt_start)
            st["attempts"] += 1
            state.data["current"] = spec.name
            state.save()
            log(f"▶ {spec.title} {'재개' if resumed else '시작'} (시도 {st['attempts']})")
            ctx = StageContext(spec, cfg, paths, state)
            try:
                summary = spec.fn(ctx) or {}
            except StageNotReady as e:
                st.update(status="blocked", reason=str(e))
                log(f"⏸ {spec.title} 보류: {e}")
                continue
            except (Interrupted, KeyboardInterrupt):
                st["status"] = "interrupted"
                raise
            except Exception as e:
                st.update(status="failed", error=traceback.format_exc()[-4000:])
                log(f"✖ {spec.title} 실패: {e!r} (뒤 단계 중 이 단계가 필요 없는 것은 계속)")
                continue
            finally:
                st["active_seconds"] = st.get("active_seconds", 0) + time.time() - attempt_start
                state.save()
            st.update(status="done", finished=time.time(), summary=summary)
            atomic_write_json(paths.results / spec.name / "DONE.json",
                              {"finished": st["finished"], "active_seconds": st["active_seconds"],
                               "attempts": st["attempts"], "summary": summary})
            paper.write_stage(paths, spec, ctx.artifacts)
            paper.update_index(paths, state, specs)
            state.save()
            atomic_write_json(paths.results / "status.json", state.data)
            log(f"✔ {spec.title} 완료 ({int(st['active_seconds'] // 60)}분)")
            gitsync.sync(paths, cfg.get("git", {}), f"[REPO] {paths.run}: {spec.title} 완료", log)
    except (Interrupted, KeyboardInterrupt):
        final = "interrupted"
        log("중단 신호 받음 → 상태 저장 후 종료. 다시 실행하면 이어서 진행")
    finally:
        if final != "interrupted" and any(st["status"] != "done" for st in state.data["stages"].values()):
            final = "partial"
        state.data.update(state=final, current=None, ended=time.time())
        state.data["sessions"][-1]["end"] = time.time()
        stop_beat.set()
        state.save()
        paper.update_index(paths, state, specs)
        atomic_write_json(paths.results / "status.json", state.data)
        if final != "interrupted":
            gitsync.sync(paths, cfg.get("git", {}), f"[REPO] {paths.run}: 실행 종료 ({final})", log)
        elif state.data.get("budget_stop"):
            # 예산 상한 정지는 의도된 정지: 그때까지의 문제별 결과도 GitHub 에 올린다(재개는 Drive 백업으로 한다)
            gitsync.sync(paths, cfg.get("git", {}), f"[REPO] {paths.run}: 예산 상한 정지 (중간 결과)", log)
    return {"finished": EXIT_FINISHED, "partial": EXIT_PARTIAL}.get(final, EXIT_INTERRUPTED)


def supervise(config_path, retries, redo=()):
    """자식 프로세스로 run() 을 돌리고, OOM 등으로 비정상 종료하면 다시 띄운다."""
    _, paths, _ = load(config_path)
    child = None

    def on_term(signum, frame):
        if child and child.poll() is None:
            child.terminate()
        raise SystemExit(EXIT_INTERRUPTED)

    signal.signal(signal.SIGTERM, on_term)
    args = ["--redo", *redo] if redo else []
    for attempt in range(retries + 1):
        child = subprocess.Popen([sys.executable, "-m", "calibinfl.pipeline", "--config", str(config_path), *args],
                                 cwd=PKG_ROOT)
        rc = child.wait()
        args = []  # --redo 는 첫 실행에만
        if rc in (EXIT_FINISHED, EXIT_PARTIAL, EXIT_ALREADY, EXIT_INTERRUPTED):
            return rc
        status = read_json(paths.status, {})
        if status.get("state") == "running" and status.get("pid") == child.pid:
            status["state"] = "crashed"  # 강제 종료돼 heartbeat 가 남아 있어도 바로 재시작할 수 있게
            atomic_write_json(paths.status, status)
        if attempt == retries:
            _log(paths, f"비정상 종료 (code {rc}), 재시작 횟수 소진. 로그 확인 후 다시 실행할 것")
            return rc
        _log(paths, f"비정상 종료 (code {rc}) → 30초 후 자동 재시작 ({attempt + 1}/{retries})")
        time.sleep(30)


def launch(config_path, supervise_retries=3, redo=()):
    """노트북용: 백그라운드로 실행(이미 돌고 있으면 그대로 둠). 커널을 막지 않으므로 모니터링 셀을 바로 돌릴 수 있다."""
    config_path = Path(config_path).resolve()
    _, paths, _ = load(config_path)
    status = read_json(paths.status, {})
    if run_alive(status):
        print(f"이미 실행 중 (pid {status.get('pid')}). 모니터링 셀로 확인하세요.")
        return None
    paths.work.mkdir(parents=True, exist_ok=True)
    out = open(paths.work / "stdout.txt", "a", encoding="utf-8")
    cmd = [sys.executable, "-m", "calibinfl.pipeline", "--config", str(config_path), "--supervise", str(supervise_retries)]
    if redo:
        cmd += ["--redo", *redo]
    extra = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    proc = subprocess.Popen(cmd, cwd=PKG_ROOT, stdout=out, stderr=subprocess.STDOUT, **extra)
    done = [n for n, st in status.get("stages", {}).items() if st.get("status") == "done"]
    print(f"백그라운드 실행 시작 (pid {proc.pid}). " +
          (f"완료된 단계 {len(done)}개는 건너뛰고 이어서 진행." if done else "처음부터 진행."))
    return proc.pid


def stop(config_path):
    """실행 중인 파이프라인에 종료 신호를 보낸다. 진행 상태는 저장되고 다음 launch 때 이어진다."""
    _, paths, _ = load(Path(config_path).resolve())
    status = read_json(paths.status, {})
    pid = status.get("pid")
    if status.get("state") != "running" or not pid:
        print("실행 중이 아님")
        return
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"종료 신호 보냄 (pid {pid}). 저장 후 멈춥니다.")
    except (ProcessLookupError, PermissionError, OSError) as e:
        print(f"신호 실패: {e} (다른 런타임에서 실행 중일 수 있음)")


def main():
    p = argparse.ArgumentParser(description="REPO 실험 파이프라인")
    p.add_argument("--config", required=True)
    p.add_argument("--supervise", type=int, default=0, help="비정상 종료 시 자동 재시작 횟수")
    p.add_argument("--redo", nargs="*", default=[], help="다시 돌릴 단계 이름")
    a = p.parse_args()
    config = str(Path(a.config).resolve())
    if a.supervise:
        sys.exit(supervise(config, a.supervise, a.redo))
    sys.exit(run(config, a.redo))


if __name__ == "__main__":
    main()
