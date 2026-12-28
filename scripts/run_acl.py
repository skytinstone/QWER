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

환경변수: ACL_WORK(/workspace), ACL_LOCK_DIR(/workspace/locks), HF_HOME, HF_TOKEN, ACL_SYNC(1), ACL_GPU_UTIL(0.9),
          ACL_TEXTS($ACL_WORK/texts), ACL_BATCH_INVARIANT(0; 1 이면 greedy 에서 켬), ACL_CUT_LEVEL(0; plan.yaml cut_order 앞 n 묶음 제외),
          ACL_MIN_FREE_GB(40)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwer.acl import calib, evaluate, quantize, store  # noqa: E402
from qwer.acl.cells import parse  # noqa: E402


def probe_targets():
    """MATH-500 samp 결과가 다 찬(500) 양자화 설정 중 아직 측정하지 않은 prefix."""
    from qwer.acl import probe

    out = []
    for f in sorted(store.results_dir().glob("*/*__samp__math500.jsonl")):
        cell = parse(f.stem)
        if cell.is_bf16 or probe.out_path(cell.prefix).exists():
            continue
        if len({r["problem_id"] for r in store.read(f)}) >= 500:
            out.append(cell.prefix)
    return out


def run_probe(prefix, cleanup=False):
    import shutil

    from qwer.acl import probe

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
    st = sub.add_parser("status")
    st.add_argument("model", nargs="?")
    a = p.parse_args(argv)

    if a.cmd == "eval":
        done, total = evaluate.run_cell(a.cell, limit=a.limit)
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
        from qwer.acl import monitor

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
        from qwer.acl import textfeat

        print(f"[textfeat] {textfeat.run(a.models or None)} 셀 처리")
        from qwer.acl import examples   # 본문 예시 (선택 규칙은 qwer/acl/examples.py 머리말)

        print(f"[examples] {examples.run()} 셀")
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
