"""반복 루프 판정 (Deviation 1, 2026-12-18).

정의: 출력의 마지막 TAIL(4,096) 토큰 안에서 같은 N(64)토큰 연속열이 서로 겹치지 않게 MIN_REP(3)번 이상 나오면 loop = 1.
"겹치지 않게" = 같은 연속열의 두 출현 시작 위치가 N 이상 떨어져 있어야 따로 센다(앞에서부터 탐욕적으로 센다).
생성 시점에 vLLM 의 out.token_ids 로 계산해 결과 레코드에 넣는다.
"""
TAIL = 4096
N = 64
MIN_REP = 3


def loop_features(ids, tail=TAIL, n=N, min_rep=MIN_REP):
    """반환 {"loop": 0/1, "loop_start": 반복 연속열의 첫 출현 위치(전체 출력 기준 토큰 인덱스) 또는 None,
    "tail_unique_ratio": 마지막 tail 토큰의 서로 다른 n-gram 비율(n-gram 이 없으면 None)}."""
    ids = list(ids)
    off = max(0, len(ids) - tail)
    t = ids[off:]
    m = len(t) - n + 1
    if m <= 0:
        return {"loop": 0, "loop_start": None, "tail_unique_ratio": None}
    last, count, first = {}, {}, {}
    hit = None
    for i in range(m):
        g = tuple(t[i:i + n])
        if g not in last:
            last[g], count[g], first[g] = i, 1, i
        elif i - last[g] >= n:
            last[g] = i
            count[g] += 1
            if count[g] >= min_rep and (hit is None or first[g] < hit):
                hit = first[g]
    return {"loop": int(hit is not None), "loop_start": None if hit is None else off + hit,
            "tail_unique_ratio": round(len(last) / m, 4)}
