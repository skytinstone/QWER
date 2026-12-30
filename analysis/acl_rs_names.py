"""재구성 원고(main_restructure.tex) 부록용: 옛 판에서 가져온 표·그림의 모델 이름만 새 이름으로 바꾼 사본을 만든다.

- 표: results/tables/X.tex 를 읽어 옛 짧은 이름을 매크로(\\qwen{} 등)로 바꿔 results/tables/rsn_X.tex 로 쓴다.
  수치는 손대지 않는다(문자열 치환만). 원본 표와 그것을 만드는 스크립트(acl_main_table, acl_dev1, acl_risk,
  run_acl)는 main.tex 도 쓰므로 다시 돌리지 않는다.
- 그림: acl_mech 의 그리기 함수를 이름표만 바꿔 다시 부른다. 데이터는 acl_mech 의 load_probe·text_rows 가 읽고,
  여기에는 Deviation 4/5/6 와 P6 이후 등급의 셀을 빼는 가림이 이미 들어 있다.
  --check 를 주면 먼저 옛 이름으로 그려 git 에 있는 그림과 화소를 비교한다(같아야 데이터가 같다).
main.tex 와 git 에 있는 파일은 바꾸지 않는다.
"""
import argparse
import inspect
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

TABLES = ["acl_all_hypotheses", "dev1_metrics", "dev1_noise", "examples", "risk_aime", "risk_math500", "risk_split"]
TEX_SUB = [  # 옛 이름 → 재구성 원고의 매크로 (매크로 정의는 main_restructure.tex)
    (re.compile(r"Qwen3-4B-T(?![a-zA-Z])"), r"\\qwen{}"),
    (re.compile(r"R1-7B"), r"\\rone{}"),
    (re.compile(r"R1-8B"), r"\\roneeight{}"),
    (re.compile(r"R1-1\.5B"), r"\\ronesmall{}"),
]
NEW_LABEL = {"q4b": "Qwen3-4B-Thinking", "q4h": "Qwen3-4B-H", "r1q7": "R1-Qwen-7B", "r1q1": "R1-Qwen-1.5B",
             "q3r1": "R1-Qwen3-8B"}
OLD_NAMES = re.compile(r"Qwen3-4B-T(?![a-zA-Z])|R1-7B|R1-8B|R1-1\.5B")


def tables():
    for t in TABLES:
        src = (ROOT / "results" / "tables" / f"{t}.tex").read_text()
        out = src
        for pat, rep in TEX_SUB:
            out = pat.sub(rep, out)
        assert not OLD_NAMES.search(out), t
        if t == "examples":   # Revision 0.9: run names -> table words (the only rsn table still in the paper)
            out = out.replace("\\textit{BF16}", "\\textit{Full precision}").replace("\\textit{W3-wiki}", "\\textit{WikiText}")
            assert "BF16" not in out and "W3-" not in out, t
        head = f"% derived from {t}.tex by analysis/acl_rs_names.py: model names only, numbers unchanged\n"
        (ROOT / "results" / "tables" / f"rsn_{t}.tex").write_text(head + out)
        print(f"rsn_{t}.tex  ({len(OLD_NAMES.findall(src))} names)")
    # Revision 0.91: Table 16 (var_components.tex of acl_reanalysis.py) with the paper's source names; numbers unchanged
    src = (ROOT / "results" / "tables" / "var_components.tex").read_text()
    out = src.replace("Bootstrap SE of one cell (self / wiki)", "Bootstrap SE per cell (Self traces / WikiText)")
    out = out.replace("(self / wiki)", "(Self traces / WikiText)")   # 한 단 폭(219pt)에 맞춘다
    assert out.count("Self traces / WikiText") == 2, "var_components.tex layout changed"
    (ROOT / "results" / "tables" / "rsn_var_components.tex").write_text(
        "% derived from var_components.tex by analysis/acl_rs_names.py: source names only, numbers unchanged\n" + out)
    print("rsn_var_components.tex")


def _png(pdf, stem):
    subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(pdf), str(stem)], check=True)
    from PIL import Image
    return Image.open(f"{stem}.png").convert("RGB")


def _same(a_pdf, b_pdf, tmp):
    from PIL import ImageChops
    a, b = _png(a_pdf, tmp / "a"), _png(b_pdf, tmp / "b")
    return a.size == b.size and ImageChops.difference(a, b).getbbox() is None


def figures(check):
    import acl_mech as M

    rows, trows = M.load_probe(), M.text_rows()
    figdir = ROOT / "results" / "figures"
    if check:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            M.figure(rows, tmp / "G.pdf")
            M.figure_decomp(trows, tmp / "H.pdf")
            g = _same(tmp / "G.pdf", figdir / "acl_figG_predict.pdf", tmp)
            h = _same(tmp / "H.pdf", figdir / "acl_figH_decomp.pdf", tmp)
            print(f"check: old labels reproduce git figures  G={g}  H={h}")
            if not (g and h):
                return False
    # 이름표 바꾸기. 새 이름이 길어 한 단 폭에서는 라벨이 점과 겹치므로, 그림 G 는 두 단 폭(6.3 in, figure*)으로
    # 1:1 크기로 그린다(글자 크기는 원본과 같다). 그림 H 는 한 단 폭 그대로, x 축 제목만 오른쪽 정렬.
    # 데이터 선택(pts, by, rows)은 acl_mech 의 코드와 같고, 바꾼 줄에는 '# rsn' 표시를 단다.
    M.MODEL_LABEL.update(NEW_LABEL)
    M.DECOMP_ROWS[:] = [(c, OLD_NAMES.sub(lambda m: {"Qwen3-4B-T": NEW_LABEL["q4b"], "R1-7B": NEW_LABEL["r1q7"],
                                                     "R1-8B": NEW_LABEL["q3r1"], "R1-1.5B": NEW_LABEL["r1q1"]}[m[0]], n))
                        for c, n in M.DECOMP_ROWS]
    g = inspect.getsource(M.figure)
    reps = [
        ("def figure(", "def figure_rsn("),
        ("figsize=(3.03, 2.45)", "figsize=(6.3, 2.3)"),                                    # rsn: 두 단 폭
        ('Qwen3-4B-T {_signed(rq)}', 'Qwen3-4B-Thinking {_signed(rq)}'),                 # rsn: 이름
        ('f"Spearman \\u03c1\\nQwen3-4B-T\\n{_signed(rq)}\\nall {_signed(ra)}"',
         'f"Spearman \\u03c1\\nQwen3-4B-Thinking {_signed(rq)}\\nall {_signed(ra)}"'),       # rsn: 넓어져 세 줄로
        ("xytext=(3, -5) if below else (4, 0)", "xytext=(3, -4) if below else ((-5, 0) if m == \"r1q7\" else ((3, 2) if prec == \"w4\" else (4, 0)))"),   # rsn 1.0: 7B 는 왼쪽 같은 높이, Qwen3-4B four bits 는 점 위로(7B 글자와 겹침)
        ('va="top" if below else "center")', 'va="top" if below else ("bottom" if prec == "w4" else "center"), ha="right" if (m == "r1q7" and not below) else "left", '
         'bbox=dict(fc="white", ec="none", pad=0.3) if (m == "r1q7" and not below) else None)'),   # rsn 1.0: 흰 바탕으로 0 선 위에
        ("ncol=3, handletextpad=0.2", "ncol=4, handletextpad=0.2"),                        # rsn: 범례 4열 2줄
        ("rect=(0, 0, 1, 0.78)", "rect=(0, 0, 1, 0.83)"),
        # Revision 1.0: 글자 7pt 이상(점 라벨 6 → 7, ρ 6.3 → 7, 범례 6.2 → 7), 로그축 눈금은 윗첨자 없는 소수로
        ("fontsize=6, color=TEXT2, va=", "fontsize=7, color=TEXT2, va="),
        ('fontsize=6.3, color="#191919"', 'fontsize=7, color="#191919"'),
        ("fig.legend(h, lab, frameon=False, fontsize=6.2,", "fig.legend(h, lab, frameon=False, fontsize=7,"),
        ('ax.set_xscale("log")', 'ax.set_xscale("log"); ax.set_xticks([0.01, 0.03, 0.1, 0.3], ["0.01", "0.03", "0.1", "0.3"]); '
         'ax.xaxis.set_minor_formatter(__import__("matplotlib.ticker", fromlist=["NullFormatter"]).NullFormatter())'),
        ("figsize=(6.3, 2.3)", "figsize=(6.3, 2.45)"),
    ]
    for a, b in reps:
        assert g.count(a) == 1, a
        g = g.replace(a, b)
    # Revision 0.9: 실행 이름(BF16, W3-self ...)을 표의 낱말(Full precision, Self traces ...)로
    M.DECOMP_ROWS[:] = [(c, RUN_WORDS(n)) for c, n in M.DECOMP_ROWS]
    M.CALIB_LABEL.update({"self": "Self traces", "numina": "NuminaMath traces", "cl": "Self traces, KL-weighted"})
    for a, b in [('"KL(BF16 \\u2016 quantized)\\non own traces (log)"', '"KL(full precision \\u2016 quantized)\\non own traces (log)"'),
                 ('("W4" if prec == "w4" else "")', '("four bits" if prec == "w4" else "")'),
                 ('ax.annotate(tag.strip(),', 'ax.annotate(tag.strip().replace(" four bits", ", four bits"),'),
                 ('axs[0].set_ylabel("L vs BF16 (MATH-500)", color=TEXT2)',
                  'axs[0].set_ylabel("Length change vs. full precision\\n(MATH-500)", color=TEXT2)')]:
        assert g.count(a) == 1, a
        g = g.replace(a, b)
    h = inspect.getsource(M.figure_decomp)
    for a, b in [("def figure_decomp(", "def figure_decomp_rsn("),
                 ("ticks = [0.6, 1, 1.5, 2, 3, 4]", "ticks = [0.5, 1, 2, 4]"),   # rsn: 긴 이름표로 축이 좁아져 눈금이 겹쳤다 (1.0: ×0.6 → ×0.5)
                 ("lo, hi = min(vals) - 0.05, max(vals) + 0.05", "lo, hi = min(min(vals) - 0.05, math.log(0.5) - 0.04), max(vals) + 0.05"),
                 ("fontsize=6.5)", "fontsize=7)"),                                   # rsn 1.0: 글자 7pt 이상
                 ("fig.legend(h, lab, frameon=False, fontsize=6.3,", "fig.legend(h, lab, frameon=False, fontsize=7,"),
                 ("figsize=(3.03, 2.75)", "figsize=(3.03, 3.0)"),
                 ('ax.set_xlabel("ratio vs BF16, solved problems (log)", color=TEXT2)',
                  'ax.set_xlabel("ratio vs. full precision, solved problems (log)", color=TEXT2, loc="right")')]:  # rsn: 잘림 방지
        assert h.count(a) == 1, a
        h = h.replace(a, b)
    exec(compile(g, "acl_mech.figure (rsn)", "exec"), M.__dict__)
    exec(compile(h, "acl_mech.figure_decomp (rsn)", "exec"), M.__dict__)
    M.figure_rsn(rows, figdir / "rsn_acl_figG_predict.pdf")
    M.figure_decomp_rsn(trows, figdir / "rsn_acl_figH_decomp.pdf")
    print("rsn_acl_figG_predict.pdf, rsn_acl_figH_decomp.pdf")
    return True


RUN_SUB = [  # Revision 0.9: 부록 그림의 실행 이름 → 표의 낱말 (긴 것부터)
    ("W3-self, draw 1", "Self traces, draw 1"), ("W3-wiki, draw 1", "WikiText, draw 1"),
    ("W3-wiki, greedy", "WikiText, greedy"), ("W4-self", "Four bits, self traces"), ("W3-self", "Self traces"),
    ("W3-wiki", "WikiText"), ("W3-numina", "NuminaMath traces"), ("W3-cl", "KL-weighted"),
]


def RUN_WORDS(n):
    for a, b in RUN_SUB:
        n = n.replace(a, b)
    return n


def dev1_figures():
    """부록 그림 D(2x2 상호작용)와 F(결과 비율)를 이름표만 바꿔 다시 그린다. 데이터·계산은 acl_dev1 그대로.
    그림 D 의 D, C, I 값은 log 비 대신 % (exp(x)-1)로 쓴다(Revision 0.9 표 양식: log 값은 정의와 분산 표에만)."""
    import math

    import acl_dev1 as D

    loaded = D.load_cells(None, D.all_cells())
    res = D.analyse(loaded, False, False)
    figdir = ROOT / "results" / "figures"
    old = dict(D.COND)
    D.COND.update({"bf": ("Full precision", *old["bf"][1:]), "self": ("Self traces", *old["self"][1:]),
                   "wiki": ("WikiText", *old["wiki"][1:])})
    g = inspect.getsource(D.fig_interaction)
    pc = 'f"{100 * (math.exp(v) - 1):+.1f}".replace("-", "\\u2212")'
    for a, b in [("def fig_interaction(", "def fig_interaction_rsn("),
                 ('ax.set_xticks([0, 1], ["W3-self", "W3-wiki"])', 'ax.set_xticks([0, 1], ["Self traces", "WikiText"])'),
                 ('title = {"L": "Solved problems ($L$)", "ctir": "All samples (CTIR scale)"}',
                  'title = {"L": "Solved problems", "ctir": "All samples"}'),
                 ("""lines.append(f"{k} {_signed(c6[k]['est'])}{mark} [{_signed(c6[k]['lo'])}, {_signed(c6[k]['hi'])}]")""",
                  """_p = lambda v: """ + pc + """  # noqa: E731
            lines.append(f"{k} {_p(c6[k]['est'])}%{mark}")"""),   # rsn: 구간은 표 tests 에 (%로 쓰면 패널 폭을 넘는다)
                 ('axs[0].set_ylabel("length vs BF16 (log scale)", color=TEXT2)',
                  'axs[0].set_ylabel("Length change vs. full precision\\n(log scale)", color=TEXT2)'),
                 ('"BF16 noise floor"]', '"full-precision noise floor"]'),
                 # Revision 1.0: 글자 7pt 이상, 범례 두 줄(세 칸이면 양 끝이 잘렸다)
                 ('va="top", ha="left", fontsize=6.2,', 'va="top", ha="left", fontsize=7,'),
                 ('fontsize=6.5, loc="upper center", ncol=3,', 'fontsize=7, loc="upper center", ncol=2,'),
                 ("figsize=(3.03, 2.6)", "figsize=(3.03, 2.9)"),
                 ("rect=(0, 0, 1, 0.92)", "rect=(0, 0, 1, 0.86)")]:
        assert g.count(a) == 1, a
        g = g.replace(a, b)
    D.__dict__.setdefault("math", math)
    exec(compile(g, "acl_dev1.fig_interaction (rsn)", "exec"), D.__dict__)
    D.fig_interaction_rsn(res, figdir / "rsn_acl_figD_interaction.pdf")
    f = inspect.getsource(D.fig_outcomes)
    for a, b in [("def fig_outcomes(", "def fig_outcomes_rsn("),
                 ("figsize=(3.3, 2.0)", "figsize=(3.03, 2.0)"),       # rsn 1.0: 실리는 폭(0.48 textwidth)과 같게
                 ('va="center", fontsize=6,', 'va="center", fontsize=7,'),
                 ('fontsize=6.3, loc="lower right"', 'fontsize=7, loc="upper right"'),   # 아래 오른쪽은 4.8% 라벨과 겹쳤다
                 ('fig.savefig(path, bbox_inches="tight", pad_inches=0.02)', "fig.savefig(path)")]:
        assert f.count(a) == 1, a
        f = f.replace(a, b)
    exec(compile(f, "acl_dev1.fig_outcomes (rsn)", "exec"), D.__dict__)
    D.fig_outcomes_rsn(res, figdir / "rsn_acl_figF_outcomes.pdf")
    D.COND.clear()
    D.COND.update(old)
    print("rsn_acl_figD_interaction.pdf, rsn_acl_figF_outcomes.pdf")
    return True


# ---- 본문 Figure (5.1절): 확증 6셀의 출력 길이 생존 곡선(Kaplan-Meier)을 한 단 폭으로 ----
# 부록 Figure 8(acl_dev1.fig_km, 두 단 폭)을 본문으로 옮긴다(저자 승인 2026-12-28). 데이터는 draw 0 의 확증 6셀
# (q4b BF16 / W3-self / W3-wiki × greedy / sampling, MATH-500)만 읽는다. 이 셀들은 P0 등급이라 가림 대상이 아니다.
# 계산(S.km_curve, S.km_median)은 acl_dev1.fig_km 과 같고, 바꾼 것은 크기·이름표(본문 표의 낱말)·공유 x축 제목뿐이다.
KM_LABEL = {"bf": "Full precision", "self": "Self traces", "wiki": "WikiText"}


def km_data():
    import acl_dev1 as D
    import acl_mech as M
    from calibinfl.acl.cells import Cell

    cells = {k: Cell("q4b", p, c, d, "math500") for k, (p, c, d) in D.CONFIRM_CELLS.items()}
    for c in cells.values():
        assert not (M.is_dev4(c.prefix, c.bench) or M.is_late_cell(c.id) or M.is_late_prefix(c.prefix)), c.id
    loaded = D.load_cells(None, list(cells.values()))
    cd = {k: D._data(loaded, c, False) for k, c in cells.items()}
    assert all(v is not None for v in cd.values()), [k for k, v in cd.items() if v is None]
    return D, cd


def km_figure(check):
    D, cd = km_data()
    S = D.S
    figdir = ROOT / "results" / "figures"
    if check:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            D.fig_km({"confirm_data": cd}, tmp / "E.pdf")
            same = _same(tmp / "E.pdf", figdir / "acl_figE_km.pdf", tmp)
            print(f"check: acl_dev1.fig_km reproduces the git figure  E={same}")
            if not same:
                return False
    budget = 32768
    plt = D._plt_paper()
    plt.rcParams.update({"font.size": 8})   # all figure text 8 pt (acl_dev1 uses 7.5): ACLPUB asks for readable text
    fig, axs = plt.subplots(1, 2, figsize=(3.03, 1.75), sharey=True)
    for ax, dec in zip(axs, ("g", "s")):
        for cond, (_, col, ls) in D.COND.items():
            ts, ss = S.km_curve(cd[f"{cond}_{dec}"])
            ts, ss = ts + [budget], ss + [ss[-1]]
            ax.step([t / 1000 for t in ts], ss, where="post", color=col, ls=ls, lw=1.3, label=KM_LABEL[cond])
            med = S.km_median(cd[f"{cond}_{dec}"])
            if med is not None:
                ax.plot([med / 1000], [0.5], marker="|", ms=5, color=col)
        ax.axhline(0.5, color="#dddddd", lw=0.8, zorder=0)
        ax.set_xlim(0, budget / 1000)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_title({"g": "greedy", "s": "sampling"}[dec], fontsize=8, pad=2)
    axs[0].set_ylabel("share still generating", color=D.TEXT2)
    fig.supxlabel("generated tokens (thousands)", color=D.TEXT2, fontsize=8, y=0.02)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.2, handletextpad=0.4, columnspacing=0.9)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.04, 1, 0.86))   # a little air between legend and panel titles
    out = figdir / "rs_km.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(out.name)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tables()
    return 0 if (figures(a.check) and km_figure(a.check) and dev1_figures()) else 1


if __name__ == "__main__":
    sys.exit(main())
