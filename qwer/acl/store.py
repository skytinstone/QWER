"""결과 jsonl(샘플당 한 줄), resume, 공유 볼륨 lock.

경로: results/acl/<model>/<cell>.jsonl. 같은 파일을 두 프로세스가 쓰지 않도록 lock 파일을 공유 경로
(ACL_LOCK_DIR, 기본 /workspace/locks)에 둔다. 두 Pod 가 각자 클론을 써도 같은 셀을 동시에 돌리지 않는다.
"""
import json
import os
import socket
import time
from pathlib import Path

from .cells import ROOT

FIELDS = ["cell", "model", "problem_id", "benchmark", "sample_idx", "seed", "prompt_hash", "n_gen_tokens", "truncated",
          "has_think_end", "final_answer", "correct", "reasoning_candidates_correct", "git_commit", "vllm_version",
          "transformers_version", "gpu_name", "wall_time_s"]


def results_dir(root=None):
    return Path(root or os.environ.get("ACL_RESULTS", ROOT / "results" / "acl"))


def cell_path(cell, root=None):
    return results_dir(root) / cell.model / f"{cell.id}.jsonl"


def read(path):
    """기록된 레코드. 쓰다가 끊긴 마지막 줄은 건너뛴다."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return out


def done_keys(records):
    return {(r["cell"], r["problem_id"], r["sample_idx"]) for r in records}


def todo(cell_id, problems, n_samples, records):
    """아직 기록되지 않은 (problem, sample_idx) 목록. problems 는 {"id", ...} dict 목록(순서 유지)."""
    done = done_keys(records)
    return [(p, k) for p in problems for k in range(n_samples) if (cell_id, p["id"], k) not in done]


def text_path(cell, root=None):
    """생성 텍스트 보관 위치(git 밖): $ACL_TEXTS 또는 $ACL_WORK/texts/<model>/<cell>.jsonl.gz."""
    base = os.environ.get("ACL_TEXTS") or Path(os.environ.get("ACL_WORK", "/workspace")) / "texts"
    return Path(root or base) / cell.model / f"{cell.id}.jsonl.gz"


def append_text(path, cell_id, problem_id, sample_idx, text):
    """gzip 멤버를 한 줄씩 덧붙인다(이어 붙인 gzip 도 gzip.open 으로 한 번에 읽힌다)."""
    import gzip

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps({"cell": cell_id, "problem_id": problem_id, "sample_idx": sample_idx, "text": text},
                           ensure_ascii=False) + "\n")


def read_texts(path):
    import gzip

    out = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[(r["problem_id"], r["sample_idx"])] = r["text"]
    except (FileNotFoundError, EOFError):
        pass
    return out


def append(path, rec):
    missing = [k for k in FIELDS if k not in rec]
    if missing:
        raise ValueError(f"필드 누락: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class LockHeld(RuntimeError):
    pass


def lock_dir():
    return Path(os.environ.get("ACL_LOCK_DIR", "/workspace/locks"))


class Lock:
    """O_EXCL 로 만드는 lock 파일 (네트워크 볼륨에서 flock 을 믿지 않는다).

    같은 호스트의 죽은 PID 가 남긴 lock 은 지운다. 다른 호스트의 lock 은 자동으로 지우지 않는다
    (그 Pod 가 살아 있는지 알 수 없음) → 사람이 확인 후 지우거나 ACL_FORCE_UNLOCK=1.
    """

    def __init__(self, name, directory=None):
        self.path = Path(directory or lock_dir()) / f"{name}.lock"

    def _owner(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        me = {"host": socket.gethostname(), "pid": os.getpid(), "since": time.time()}
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner = self._owner() or {}
                stale = owner.get("host") == me["host"] and not _alive(owner.get("pid"))
                if stale or os.environ.get("ACL_FORCE_UNLOCK") == "1":
                    self.path.unlink(missing_ok=True)
                    continue
                raise LockHeld(f"{self.path} 를 다른 프로세스가 잡고 있음: {owner}")
            with os.fdopen(fd, "w") as f:
                json.dump(me, f)
            return self
        raise LockHeld(f"{self.path} lock 실패")

    def release(self):
        owner = self._owner()
        if owner and owner.get("pid") == os.getpid() and owner.get("host") == socket.gethostname():
            self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
