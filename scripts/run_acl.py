"""ACL 2027 실행기 (RunPod). 레포 루트에서:

    python scripts/run_acl.py eval  <cell_id> [--limit N]   # 셀 평가 → results/acl/<model>/<cell>.jsonl
    python scripts/run_acl.py calib <model> <source> [--regenerate] [--seed S]   # calibration 궤적·창 (source: openr1|numina|wiki|mix*|r1trace|human|wikithink|selfchat)
    python scripts/run_acl.py quant <cell_id>               # 셀의 양자화 모델만 만들기
    python scripts/run_acl.py steps <tier> <model>          # launch.sh 가 돌릴 순서 출력
    python scripts/run_acl.py pilot                         # 처리량 파일럿 → docs/runpod_timing.md
    python scripts/run_acl.py check <cell_id>               # 셀 ID 검증과 설정 출력 (GPU 불필요)
    python scripts/run_acl.py status [model]                # 셀별 진행률 (완료 샘플/예정), 잡힌 lock, 파일럿
    python scripts/run_acl.py monitor <model>               # 현재 단계, 시작·경과, 예상 종료, GPU (runpod/monitor.ipynb 와 같음)
    python scripts/run_acl.py pretext <model>               # 텍스트 미저장·미완료 셀을 results/acl/_pre_text/ 로 (launch.sh 가 시작 때 호출)
    python scripts/run_acl.py smoke <model> [--force]       # 새 모델 GPU 스모크(MATH-500 10문제, 형식 오류율 ≤5%), 실패 시 종료 코드 4
    python scripts/run_acl.py vllm-info                     # vLLM 결정성(batch-invariant) 옵션 확인
    python scripts/run_acl.py probe-list                    # 사후 예측 분석(M) 대상 prefix (MATH-500 samp 완료, 미측정)
    python scripts/run_acl.py probe <prefix> [--cleanup]    # 설정 하나 측정 → results/acl/probe/<prefix>.json (--cleanup: 새로 만든 모델은 측정 후 삭제)
    python scripts/run_acl.py textfeat [model ...]          # 사후 텍스트 분석(T): 생성 텍스트 → results/acl/textstats/
    python scripts/run_acl.py rres-heldout                  # Deviation 7: 보류 128문제 → configs/subsets/openr1_heldout_128.json (CPU)
    python scripts/run_acl.py rres-detcheck <prefix>        # Deviation 7: 같은 창으로 메모리에서 다시 양자화해 저장된 가중치와 비트 비교
    python scripts/run_acl.py rres-hs                       # Deviation 7: 보류 궤적(BF16) → H_s ($ACL_WORK/rres/q4b/)
    python scripts/run_acl.py rres [--main] [--extra] [--cleanup] [prefix ...]   # Deviation 7: R → results/acl/rres/<prefix>.json
    python scripts/run_acl.py probe2-list                   # 메커니즘 측정 v2 대상 (probe.MECH_PREFIXES 순서, MATH-500 samp 완료, 미측정)
    python scripts/run_acl.py probe2 <prefix> [--cleanup]   # 메커니즘 측정 v2 → results/acl/probe2/<prefix>.json (Deviation 5)
    python scripts/run_acl.py textfeat2 [model ...]         # 첫 정답 후보 위치 → results/acl/textstats2/ (Deviation 5)
    python scripts/run_acl.py prune <tier>                  # 다 쓴 양자화 모델 삭제 (계획 셀 완료 + 사후 측정 있음 + v2 대상 아님)

환경변수: ACL_WORK(/workspace), ACL_LOCK_DIR(/workspace/locks), HF_HOME, HF_TOKEN, ACL_SYNC(1), ACL_GPU_UTIL(0.9),
          ACL_TEXTS($ACL_WORK/texts), ACL_BATCH_INVARIANT(0; 1 이면 greedy 에서 켬), ACL_CUT_LEVEL(0; plan.yaml cut_order 앞 n 묶음 제외),
          ACL_MIN_FREE_GB(40)
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibinfl.acl import calib, evaluate, quantize, store  # noqa: E402
from calibinfl.acl.cells import parse  # noqa: E402


def probe_targets():
    """MATH-500 samp 결과가 다 찬(500) 양자화 설정 중 아직 측정하지 않은 prefix."""
    from calibinfl.acl import probe

    out = []
    for f in sorted(store.results_dir().glob("*/*__samp__math500.jsonl")):
        cell = parse(f.stem)
        if cell.is_bf16 or probe.out_path(cell.prefix).exists():
            continue
        if len({r["problem_id"] for r in store.read(f)}) >= 500:
            out.append(cell.prefix)
    return out


def _complete_math500(prefix):
    f = store.cell_path(parse(f"{prefix}__samp__math500"))
    return f.exists() and len({r["problem_id"] for r in store.read(f)}) >= 500


def probe2_targets():
    """메커니즘 측정 v2: MECH_PREFIXES 중 MATH-500 samp 가 끝났고 아직 재지 않은 것 (사전 고정 순서)."""
    from calibinfl.acl import probe

    return [p for p in probe.MECH_PREFIXES if not probe.out_path_v2(p).exists() and _complete_math500(p)]


def run_probe2(prefix, cleanup=False):
    import shutil

    from calibinfl.acl import probe

    if probe.out_path_v2(prefix).exists():
        print(f"[probe2] 이미 있음: {probe.out_path_v2(prefix)}")
        return 0
    cell = parse(f"{prefix}__samp__math500")
    existed = quantize.is_done(cell)
    with store.Lock(f"quant__{cell.prefix}"):
        path = quantize.ensure(cell)
    with store.Lock(f"probe2__{cell.prefix}"):
        probe.run_v2(prefix, path, extra={"requantized": not existed})
    if cleanup and not existed:
        shutil.rmtree(path, ignore_errors=True)
        print(f"[probe2] 다시 만든 모델 삭제: {path}")
    return 0


def _cell_complete(cell):
    from calibinfl.acl import data
    from calibinfl.acl.cells import axes

    _, k = cell.sampling()
    need = sum(data.EXPECTED[b] for b in axes()["benchmarks"][cell.bench]) * k
    return len({(r["problem_id"], r["sample_idx"]) for r in store.read(store.cell_path(cell))}) >= need


def prune(tier, need_probe=True):
    """등급의 양자화 모델 중 다시 쓸 일이 없는 것을 지운다 (Deviation 5, 디스크 절약; dev4.sh 가 P10 뒤에 부른다).
    조건: 그 모델을 쓰는 계획 셀(모든 등급)이 다 끝났고, 사후 측정(M, v1)이 있고, 메커니즘 측정 v2 대상이 아님.
    need_probe=False (--no-probe): 사후 측정을 하지 않는 등급(Deviation 10 의 P16)용. 측정 조건만 빼고 나머지는 같다."""
    import shutil

    from calibinfl.acl import probe
    from calibinfl.acl.cells import plan, tier_cells

    p = plan()
    every = [parse(c) for g in ({**p["tiers"], **p.get("conditional", {})}).values() for c in g]
    out = []
    for pre in dict.fromkeys(c.prefix for c in tier_cells(tier) if not c.is_bf16):
        path = quantize.models_dir() / pre
        if not path.exists() or pre in probe.MECH_PREFIXES or (need_probe and not probe.out_path(pre).exists()):
            continue
        if all(_cell_complete(c) for c in every if c.prefix == pre):
            shutil.rmtree(path, ignore_errors=True)
            out.append(pre)
            print(f"[prune] 삭제: {path}")
    return out


PRUNE_AFTER_EVAL_TIERS = ("P16",)   # Deviation 10 (15절): 사후 측정을 하지 않는 등급


def prune_after_eval(cell_id):
    """ACL_PRUNE_AFTER_EVAL=1 일 때 eval 이 끝난 뒤 부른다: 셀이 PRUNE_AFTER_EVAL_TIERS 에 있으면 그 등급의 끝난 양자화 모델을
    지운다(prune --no-probe 와 같음). dev4.sh 는 바꾸지 않는다(실행 중인 셸 스크립트를 git pull 이 바꾸지 않도록)."""
    from calibinfl.acl.cells import plan

    groups = {**plan()["tiers"], **plan().get("conditional", {})}
    out = []
    for t in PRUNE_AFTER_EVAL_TIERS:
        if cell_id in groups.get(t, []) and not parse(cell_id).is_bf16:
            out += prune(t, need_probe=False)
    return out


def run_probe(prefix, cleanup=False):
    import shutil

    from calibinfl.acl import probe

    if probe.out_path(prefix).exists():
        print(f"[probe] 이미 있음: {probe.out_path(prefix)}")
        return 0
    cell = parse(f"{prefix}__samp__math500")
    existed = quantize.is_done(cell)
    with store.Lock(f"quant__{cell.prefix}"):
        path = quantize.ensure(cell)
    saved = json.loads((Path(path) / "QUANT_DONE").read_text())
    extra = {"requantized": not existed, **(probe.record_check(prefix, saved) if not existed else {})}
    with store.Lock(f"probe__{cell.prefix}"):
        probe.run(prefix, path, extra=extra)
    if cleanup and not existed:
        shutil.rmtree(path, ignore_errors=True)
        print(f"[probe] 다시 만든 모델 삭제: {path}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("cell")
    e.add_argument("--limit", type=int)
    c = sub.add_parser("calib")
    c.add_argument("model")
    c.add_argument("source", choices=["openr1", "numina", "wiki", "mix25", "mix50", "mix75",
                                      "r1trace", "human", "wikithink", "selfchat"])
    c.add_argument("--regenerate", action="store_true")
    c.add_argument("--seed", type=int, default=0)   # calibration 시드 (B4 반복: 1)
    q = sub.add_parser("quant")
    q.add_argument("cell")
    s = sub.add_parser("steps")
    s.add_argument("tier")
    s.add_argument("model")
    sub.add_parser("pilot")
    k = sub.add_parser("check")
    k.add_argument("cell")
    mo = sub.add_parser("monitor")
    mo.add_argument("model")
    pt = sub.add_parser("pretext")
    pt.add_argument("model")
    sub.add_parser("vllm-info")
    sm = sub.add_parser("smoke")
    sm.add_argument("model")
    sm.add_argument("--force", action="store_true")
    sub.add_parser("probe-list")
    pr = sub.add_parser("probe")
    pr.add_argument("prefix")
    pr.add_argument("--cleanup", action="store_true")
    tf = sub.add_parser("textfeat")
    tf.add_argument("models", nargs="*")
    pn = sub.add_parser("prune")
    pn.add_argument("tier")
    pn.add_argument("--no-probe", action="store_true", help="사후 측정(M) 여부를 보지 않는다 (P16)")
    sub.add_parser("probe2-list")
    p2 = sub.add_parser("probe2")
    p2.add_argument("prefix")
    p2.add_argument("--cleanup", action="store_true")
    t2 = sub.add_parser("textfeat2")
    t2.add_argument("models", nargs="*")
    sub.add_parser("rres-heldout")
    dc = sub.add_parser("rres-detcheck")
    dc.add_argument("prefix")
    sub.add_parser("rres-hs")
    rr = sub.add_parser("rres")
    rr.add_argument("prefixes", nargs="*")
    rr.add_argument("--main", action="store_true")     # 주 22개 (사전등록 12절)
    rr.add_argument("--extra", action="store_true")    # 기술용 W4·AWQ·cl (판정에 쓰지 않음)
    rr.add_argument("--cleanup", action="store_true")  # 여기서 다시 만든 모델은 잰 뒤 삭제
    st = sub.add_parser("status")
    st.add_argument("model", nargs="?")
    a = p.parse_args(argv)

    if a.cmd == "eval":
        done, total = evaluate.run_cell(a.cell, limit=a.limit)
        if done == total and os.environ.get("ACL_PRUNE_AFTER_EVAL") == "1":
            prune_after_eval(a.cell)
        return 0 if done == total else 3
    if a.cmd == "calib":
        with store.Lock(f"calib__{a.model}__{a.source}" + (f"_s{a.seed}" if a.seed else "")):
            print(calib.ensure_windows(a.model, a.source, regenerate=a.regenerate, seed=a.seed))
        return 0
    if a.cmd == "quant":
        cell = parse(a.cell)
        with store.Lock(f"quant__{cell.prefix}"):
            print(quantize.ensure(cell))
        return 0
    if a.cmd == "steps":
        for st in evaluate.steps(a.tier, a.model):
            print(" ".join(st))
        return 0
    if a.cmd == "pilot":
        print(json.dumps(evaluate.pilot(), indent=1))
        return 0
    if a.cmd == "monitor":
        from calibinfl.acl import monitor

        print(monitor.report(a.model))
        print()
        print(monitor.step_table(a.model))
        return 0
    if a.cmd == "pretext":
        evaluate.pretext(a.model)
        return 0
    if a.cmd == "vllm-info":
        import vllm

        names = sorted(getattr(__import__("vllm.envs", fromlist=["x"]), "environment_variables", {}))
        print(json.dumps({"vllm": vllm.__version__, "batch_invariant_env": evaluate.batch_invariant_available(),
                          "related_env": [n for n in names if any(k in n for k in ("INVARIANT", "DETERMIN", "BATCH"))]},
                         indent=1))
        return 0
    if a.cmd == "smoke":
        return 0 if evaluate.smoke(a.model, force=a.force) else 4   # 4 = 형식 오류율 초과 (launch 가 그 모델을 뺀다)
    if a.cmd == "probe-list":
        for pfx in probe_targets():
            print(pfx)
        return 0
    if a.cmd == "probe":
        return run_probe(a.prefix, a.cleanup)
    if a.cmd == "textfeat":
        from calibinfl.acl import textfeat

        print(f"[textfeat] {textfeat.run(a.models or None)} 셀 처리")
        from calibinfl.acl import examples   # 본문 예시 (선택 규칙은 calibinfl/acl/examples.py 머리말)

        print(f"[examples] {examples.run()} 셀")
        return 0
    if a.cmd == "prune":
        prune(a.tier, need_probe=not a.no_probe)
        return 0
    if a.cmd == "probe2-list":
        for pfx in probe2_targets():
            print(pfx)
        return 0
    if a.cmd == "probe2":
        return run_probe2(a.prefix, a.cleanup)
    if a.cmd == "textfeat2":
        from calibinfl.acl import textfeat

        print(f"[textfeat2] {textfeat.run_v2(a.models or None)} 셀 처리")
        return 0
    if a.cmd.startswith("rres"):
        from calibinfl.acl import hessres

        if a.cmd == "rres-heldout":
            hessres.build_heldout()
            return 0
        if a.cmd == "rres-detcheck":
            hessres.run_detcheck(a.prefix)
            return 0
        if a.cmd == "rres-hs":
            hessres.run_hs()
            return 0
        pre = list(a.prefixes) + (list(hessres.MAIN_PREFIXES) if a.main else []) + \
            (list(hessres.EXTRA_PREFIXES) if a.extra else [])
        if not pre:
            print("[rres] 설정 없음 (--main, --extra 또는 prefix)")
            return 1
        hessres.run_measure(list(dict.fromkeys(pre)), cleanup=a.cleanup)
        missing = [p for p in pre if not hessres.out_path(p).exists()]
        if missing:
            print(f"[rres] 결과 없는 설정 {len(missing)}개: {missing}")
            return 3
        return 0
    if a.cmd == "status":
        print(evaluate.status(a.model))
        return 0
    if a.cmd == "check":
        cell = parse(a.cell)
        sp, n = cell.sampling()
        print(json.dumps({"cell": cell.id, "label": cell.label, "hf_id": cell.hf_id(), "quant": quantize.spec(cell),
                          "sampling": sp, "samples": n, "out": str(store.cell_path(cell))}, indent=1, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
