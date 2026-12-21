"""resume 목록, 기록 필드, lock."""
import json

import pytest

from calibinfl.acl import store
from calibinfl.acl.cells import parse

CELL = parse("q4b__w3__self__samp__aime")


def _rec(pid, k, **kw):
    r = dict.fromkeys(store.FIELDS)
    r.update(cell=CELL.id, problem_id=pid, sample_idx=k, **kw)
    return r


def test_resume_only_missing(tmp_path):
    path = tmp_path / "x.jsonl"
    probs = [{"id": "aime24-60"}, {"id": "aime24-61"}]
    store.append(path, _rec("aime24-60", 0))
    store.append(path, _rec("aime24-60", 2))
    store.append(path, _rec("aime24-61", 3))
    with open(path, "a") as f:
        f.write('{"cell": "broken')  # 쓰다가 끊긴 줄
    todo = store.todo(CELL.id, probs, 4, store.read(path))
    assert [(p["id"], k) for p, k in todo] == [("aime24-60", 1), ("aime24-60", 3), ("aime24-61", 0),
                                               ("aime24-61", 1), ("aime24-61", 2)]


def test_other_cell_records_do_not_count(tmp_path):
    path = tmp_path / "x.jsonl"
    r = _rec("aime24-60", 0)
    r["cell"] = "q4b__bf16__none__samp__aime"
    store.append(path, r)
    assert len(store.todo(CELL.id, [{"id": "aime24-60"}], 1, store.read(path))) == 1


def test_append_requires_fields(tmp_path):
    with pytest.raises(ValueError):
        store.append(tmp_path / "x.jsonl", {"cell": "a"})


def test_cell_path_by_model(tmp_path):
    assert store.cell_path(CELL, tmp_path) == tmp_path / "q4b" / f"{CELL.id}.jsonl"


def test_lock_exclusive(tmp_path):
    a = store.Lock("eval__x", tmp_path).acquire()
    with pytest.raises(store.LockHeld):
        store.Lock("eval__x", tmp_path).acquire()
    a.release()
    store.Lock("eval__x", tmp_path).acquire().release()


def test_stale_lock_same_host(tmp_path):
    import socket

    p = tmp_path / "eval__y.lock"
    p.write_text(json.dumps({"host": socket.gethostname(), "pid": 2 ** 22 + 12345, "since": 0}))
    store.Lock("eval__y", tmp_path).acquire().release()


def test_lock_other_host_kept(tmp_path):
    p = tmp_path / "eval__z.lock"
    p.write_text(json.dumps({"host": "other-pod", "pid": 1, "since": 0}))
    with pytest.raises(store.LockHeld):
        store.Lock("eval__z", tmp_path).acquire()
