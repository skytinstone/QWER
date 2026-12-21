"""진행 상황 모니터: 지금 단계, 진행률, 시작·종료 예정 시각(KST), 단계 목록, 최근 로그, GPU.

노트북:  from calibinfl.monitor import watch; watch("configs/qwen3_4b.json")
터미널:  python -m calibinfl.monitor --config configs/qwen3_4b.json [--watch 10]
"""
import argparse
import html
import json
import subprocess
import time
from collections import deque
from pathlib import Path

from .runtime import Paths, fmt_dur, fmt_ts, read_json, run_alive

ICON = {"done": "✅", "running": "▶️", "pending": "⬜", "failed": "❌", "blocked": "⏸️",
        "waiting": "⏳", "interrupted": "⚠️"}
STATUS_KO = {"done": "완료", "running": "진행 중", "pending": "대기", "failed": "실패", "blocked": "보류(미구현/도구 없음)",
             "waiting": "선행 단계 대기", "interrupted": "중단됨 → 재개 시 이어서"}


def _stage_rate(st):
    p, rb = st.get("progress") or {}, st.get("rate_base") or {}
    if p.get("t") and rb.get("t") and p["t"] > rb["t"] and p.get("done", 0) > rb.get("done", 0):
        return (p["done"] - rb["done"]) / (p["t"] - rb["t"])
    return None


def summarize(status):
    now = time.time()
    order, stages, est = status["order"], status["stages"], status["est_minutes"]
    hb = status.get("heartbeat")
    alive = run_alive(status)

    # 끝난 단계의 실제/예상 시간 비율로 남은 단계 예상치를 보정
    est_done = sum(est[n] for n in order if stages[n]["status"] == "done" and not stages[n].get("restored_from_git"))
    act_done = sum(stages[n].get("active_seconds", 0) for n in order
                   if stages[n]["status"] == "done" and not stages[n].get("restored_from_git")) / 60
    factor = min(max(act_done / est_done, 0.2), 5) if est_done and act_done else 1.0

    rows, total_w, done_w, remaining = [], 0.0, 0.0, 0.0
    current = status.get("current")
    stage_eta = None
    for i, n in enumerate(order, 1):
        st = stages[n]
        p = st.get("progress") or {}
        frac = 1.0 if st["status"] == "done" else (p["done"] / p["total"] if p.get("total") else 0.0)
        if st["status"] != "blocked":
            total_w += est[n]
            done_w += est[n] * frac
        if st["status"] == "done":
            left = 0
        elif n == current and _stage_rate(st):
            left = max((p["total"] - p["done"]) / _stage_rate(st) - (now - p["t"]), 0)
        elif st["status"] == "blocked":
            left = 0
        else:
            left = est[n] * factor * (1 - frac) * 60
        if n == current:
            stage_eta = now + left
        remaining += left
        rows.append({"i": i, "name": n, "title": status["titles"][n], "status": st["status"], "frac": frac,
                     "done": p.get("done"), "total": p.get("total"), "secs": st.get("active_seconds", 0),
                     "finished": st.get("finished"), "reason": st.get("reason"),
                     "error": (st.get("error") or "").strip().splitlines()[-1:] or None})
    sessions = status.get("sessions", [])
    cur = stages.get(current) if current else None
    return {
        "run": status["run"], "state": status.get("state"), "alive": alive, "hb_age": now - hb if hb else None,
        "overall": done_w / total_w if total_w else 0, "run_start": sessions[0]["start"] if sessions else None,
        "run_eta": now + remaining if alive else None, "remaining": remaining, "factor": factor,
        "sessions": len(sessions), "current": current, "rows": rows, "budget_stop": status.get("budget_stop"),
        "cur_title": status["titles"].get(current) if current else None,
        "cur_index": order.index(current) + 1 if current else None, "n_stages": len(order),
        "cur_progress": (cur or {}).get("progress") or {},
        "cur_start": (cur or {}).get("attempt_started"), "cur_first_start": (cur or {}).get("started"),
        "cur_eta": stage_eta if alive else None, "cur_attempts": (cur or {}).get("attempts"),
    }


def gpu_line():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        lines = []
        for r in out.stdout.strip().splitlines():
            name, util, used, total = [x.strip() for x in r.split(",")]
            lines.append(f"{name}  사용률 {util}%  메모리 {float(used) / 1024:.1f}/{float(total) / 1024:.0f}GiB")
        return " | ".join(lines) or None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def tail(path, n=8):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return list(deque(f, maxlen=n))
    except FileNotFoundError:
        return []


def _state_text(s):
    if s["alive"]:
        return "🟢 실행 중"
    if s.get("budget_stop"):
        return "⏹ GPU 예산 상한(max_gpu_hours) 도달로 멈춤 → 상한을 올리고 ⑤ 셀로 이어서"
    return {"finished": "🏁 전체 완료", "partial": "🟡 종료 (보류·실패 단계 있음)",
            "interrupted": "⏹ 중단됨 → launch 셀로 재개", "crashed": "🔴 비정상 종료 → 자동 재시작 대기/재개 필요"}.get(
        s["state"], f"🔴 응답 없음 (마지막 신호 {fmt_dur(s['hb_age'])} 전) → launch 셀로 재개")


def render_text(s, log_lines=(), gpu=None):
    bar = lambda f, w=30: "█" * int(f * w) + "░" * (w - int(f * w))
    p = s["cur_progress"]
    out = [f"■ REPO 실행: {s['run']}   {_state_text(s)}   (세션 {s['sessions']}회)",
           f"  전체 진행  [{bar(s['overall'])}] {s['overall'] * 100:5.1f}%   시작 {fmt_ts(s['run_start'])}"
           f"   종료 예정 {fmt_ts(s['run_eta'])}   남은 시간 ~{fmt_dur(s['remaining'])}"]
    if s["current"]:
        frac = p["done"] / p["total"] if p.get("total") else 0
        out += [f"  현재 단계  {s['cur_index']}/{s['n_stages']} {s['cur_title']}  (시도 {s['cur_attempts']})",
                f"  단계 진행  [{bar(frac)}] {frac * 100:5.1f}%  ({p.get('done', 0)}/{p.get('total', '?')})"
                f"   시작 {fmt_ts(s['cur_start'])}   종료 예정 {fmt_ts(s['cur_eta'])}",
                f"  지금 하는 일  {p.get('msg') or '-'}"]
    if gpu:
        out.append(f"  GPU  {gpu}")
    out.append("  ─ 단계 ─")
    for r in s["rows"]:
        extra = f" — {r['reason']}" if r["reason"] else (f" — {r['error'][0]}" if r["error"] else "")
        out.append(f"  {ICON.get(r['status'], '?')} {r['i']:>2}. {r['title']:<28} {STATUS_KO.get(r['status'], r['status'])}"
                   f"  {r['frac'] * 100:5.1f}%  {fmt_dur(r['secs'])}{extra}")
    if log_lines:
        out.append("  ─ 최근 로그 ─")
        out += ["  " + l.rstrip() for l in log_lines]
    return "\n".join(out)


def render_html(s, log_lines=(), gpu=None):
    esc = html.escape

    def bar(f, color="#3b82f6"):
        return (f'<div style="background:#e5e7eb;border-radius:4px;height:14px;width:100%">'
                f'<div style="background:{color};width:{f * 100:.1f}%;height:14px;border-radius:4px"></div></div>')

    p = s["cur_progress"]
    frac = p["done"] / p["total"] if p.get("total") else 0
    td = 'style="padding:3px 10px;border-bottom:1px solid #e5e7eb"'
    head = [f'<div style="font-family:system-ui,sans-serif;font-size:13px;line-height:1.5;max-width:980px">',
            f'<div style="font-size:16px;font-weight:600">REPO 실행: {esc(s["run"])} &nbsp; {_state_text(s)}'
            f' <span style="font-weight:400;color:#6b7280">(세션 {s["sessions"]}회, {fmt_ts(time.time())} 기준)</span></div>',
            '<table style="border-collapse:collapse;margin:8px 0;width:100%">',
            f'<tr><td {td}><b>전체 진행</b></td><td {td} style="width:45%">{bar(s["overall"], "#10b981")}</td>'
            f'<td {td}>{s["overall"] * 100:.1f}%</td><td {td}>시작 {fmt_ts(s["run_start"])}</td>'
            f'<td {td}>종료 예정 <b>{fmt_ts(s["run_eta"])}</b> (남은 ~{fmt_dur(s["remaining"])})</td></tr>']
    if s["current"]:
        head += [f'<tr><td {td}><b>현재 단계</b></td><td {td} colspan="4">{s["cur_index"]}/{s["n_stages"]} '
                 f'<b>{esc(s["cur_title"])}</b> (시도 {s["cur_attempts"]})</td></tr>',
                 f'<tr><td {td}><b>단계 진행</b></td><td {td}>{bar(frac)}</td>'
                 f'<td {td}>{frac * 100:.1f}% ({p.get("done", 0)}/{p.get("total", "?")})</td>'
                 f'<td {td}>시작 {fmt_ts(s["cur_start"])}</td><td {td}>종료 예정 <b>{fmt_ts(s["cur_eta"])}</b></td></tr>',
                 f'<tr><td {td}><b>지금 하는 일</b></td><td {td} colspan="4">{esc(p.get("msg") or "-")}</td></tr>']
    if gpu:
        head.append(f'<tr><td {td}><b>GPU</b></td><td {td} colspan="4">{esc(gpu)}</td></tr>')
    head.append("</table>")
    rows = ['<table style="border-collapse:collapse;width:100%"><tr style="text-align:left;color:#6b7280">'
            f'<th {td}>#</th><th {td}>단계</th><th {td}>상태</th><th {td}>진행</th><th {td}>소요</th><th {td}>완료 시각</th></tr>']
    for r in s["rows"]:
        note = r["reason"] or (r["error"][0] if r["error"] else "")
        note = f'<div style="color:#b45309;font-size:12px">{esc(note)}</div>' if note else ""
        # 반투명 강조: 밝은·어두운 테마 모두에서 글자색을 그대로 두고 읽히게
        weight = "font-weight:600;background:rgba(59,130,246,0.18)" if r["name"] == s["current"] else ""
        rows.append(f'<tr style="{weight}"><td {td}>{r["i"]}</td><td {td}>{esc(r["title"])}{note}</td>'
                    f'<td {td}>{ICON.get(r["status"], "?")} {STATUS_KO.get(r["status"], r["status"])}</td>'
                    f'<td {td} style="width:20%">{bar(r["frac"], "#10b981" if r["status"] == "done" else "#3b82f6")}</td>'
                    f'<td {td}>{fmt_dur(r["secs"])}</td><td {td}>{fmt_ts(r["finished"])}</td></tr>')
    rows.append("</table>")
    logs = ""
    if log_lines:
        logs = ('<pre style="background:#111827;color:#e5e7eb;padding:8px;border-radius:6px;font-size:12px;'
                'white-space:pre-wrap;margin-top:8px">' + esc("".join(log_lines)) + "</pre>")
    return "".join(head + rows) + logs + "</div>"


def _paths(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return Paths.from_config(cfg, config_path)


def watch(config_path, refresh=10, log_lines=8):
    """노트북 모니터링 셀. 셀을 멈춰도(■) 학습은 백그라운드에서 계속된다."""
    from IPython.display import HTML, display

    paths = _paths(config_path)
    handle = display(HTML("상태 파일을 기다리는 중…"), display_id=True)
    try:
        while True:
            status = read_json(paths.status)
            if status:
                s = summarize(status)
                handle.update(HTML(render_html(s, tail(paths.log, log_lines), gpu_line())))
                if not s["alive"] and s["state"] in ("finished", "partial", "interrupted"):
                    break
            time.sleep(refresh)
    except KeyboardInterrupt:
        print("모니터만 멈춤 (학습은 계속 진행 중)")


def main():
    p = argparse.ArgumentParser(description="REPO 진행 상황")
    p.add_argument("--config", required=True)
    p.add_argument("--watch", type=int, default=0, help="N초마다 갱신 (0이면 한 번만)")
    a = p.parse_args()
    paths = _paths(a.config)
    while True:
        status = read_json(paths.status)
        print(render_text(summarize(status), tail(paths.log), gpu_line()) if status else "아직 상태 파일 없음")
        if not a.watch:
            break
        time.sleep(a.watch)
        print("\033[2J\033[H", end="")


if __name__ == "__main__":
    main()


def disconnect_when_done(status_path, action, wait=300, poll=30):
    """실행이 시작된 것을 본 뒤, running 이 아닌 상태가 wait 초 이어지면 action() 을 부른다 (자동 재시작 대기는 넘긴다)."""
    import json
    import time

    seen, stopped_at = False, None
    while True:
        try:
            with open(status_path, encoding="utf-8") as f:
                state = json.load(f).get("state")
        except (OSError, ValueError):
            state = None
        if state == "running":
            seen, stopped_at = True, None
        elif seen and state:
            stopped_at = stopped_at or time.time()
            if time.time() - stopped_at >= wait:
                action()
                return
        time.sleep(poll)
