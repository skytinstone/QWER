"""단계가 끝날 때 논문 조각(paper/generated/<단계>-<블록>.tex)과 진행 현황(paper/README.md)을 만든다.

main.tex 의 \\stageblock{<단계>-<블록>}{TBD 설명} 은 조각 파일이 있으면 그것을, 없으면 노란 TBD 상자를 보여 준다.
"""
import re
import time
from collections import defaultdict

from .runtime import fmt_ts


def _tex(text):
    """자동 생성 문장·캡션의 밑줄(데이터셋·설정 이름 등)을 LaTeX 에서 깨지지 않게. 이미 \\_ 인 것은 그대로."""
    return re.sub(r"(?<!\\)_", r"\\_", text)

STATUS_KO = {"done": "완료", "running": "진행 중", "pending": "대기", "failed": "실패",
             "blocked": "보류", "waiting": "선행 단계 대기", "interrupted": "중단됨(재개 대기)"}


def write_stage(paths, spec, artifacts):
    gen = paths.paper / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    blocks = defaultdict(list)
    for a in artifacts:
        blocks[a.get("block", "main")].append(a)
    for block, arts in blocks.items():
        out = [f"% 자동 생성: {spec.name} 단계 ({fmt_ts(time.time())} KST). 손으로 고치지 말고 단계를 다시 돌릴 것."]
        for a in arts:
            label = a["name"].replace("_", "-")
            if a["kind"] == "figure":
                out += [r"\begin{figure}[t]", r"\centering",
                        rf"\includegraphics[width={a['width']}]{{figures/{a['name']}.pdf}}",
                        rf"\caption{{{_tex(a['caption'])}}}", rf"\label{{fig:{label}}}", r"\end{figure}"]
            elif a["kind"] == "table":
                out += [r"\begin{table}[t]", r"\centering", r"\small",
                        rf"\caption{{{_tex(a['caption'])}}}", rf"\label{{tab:{label}}}",
                        r"\begin{adjustbox}{max width=\linewidth}",
                        rf"\input{{tables/{a['name']}.tex}}", r"\end{adjustbox}", r"\end{table}"]
            else:
                out += [_tex(a["text"]), ""]
        (gen / f"{spec.name}-{block}.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def update_index(paths, state, specs):
    """GitHub 에서 바로 볼 수 있는 진행 현황: 단계별 상태와 지금까지 나온 그림·표."""
    from .runtime import read_json

    lines = [f"# QWER 실험 현황 — `{paths.run}`", "",
             f"마지막 갱신: {fmt_ts(time.time())} KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.", "",
             "| 단계 | 상태 | 소요 | 완료 시각 |", "|---|---|---|---|"]
    for s in specs:
        st = state.stage(s.name)
        mark = "✅" if st["status"] == "done" else "⏳"
        secs = st.get("active_seconds") or 0
        lines.append(f"| {s.title} (`{s.name}`) | {mark} {STATUS_KO.get(st['status'], st['status'])} "
                     f"| {int(secs // 60)}분 | {fmt_ts(st.get('finished'))} |")
    for s in specs:
        arts = read_json(paths.results / s.name / "artifacts.json", [])
        if not arts:
            continue
        lines += ["", f"## {s.title}", ""]
        for a in arts:
            if a["kind"] == "figure":
                lines += [f"**{a['caption']}**", "", f"![{a['name']}](figures/{a['name']}.png)", ""]
            elif a["kind"] == "table":
                md = paths.paper / "tables" / f"{a['name']}.md"
                lines += [f"**{a['caption']}**", "", md.read_text(encoding="utf-8") if md.exists() else "", ""]
            else:
                lines += [a["text"], ""]
    paths.paper.mkdir(parents=True, exist_ok=True)
    (paths.paper / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
