#!/usr/bin/env bash
# ACL 심사용 익명 스냅샷 브랜치(acl2027-anon)를 만든다. 작업 트리는 건드리지 않는다(git plumbing 만 사용).
#   bash tools/make_anon_snapshot.sh            # acl2027 → acl2027-anon (새 커밋 하나, 작성자 Anonymous)
#   git push origin acl2027-anon                # 그 다음 anonymous.4open.science My work → ⋯ → Edit 에서 Commit 을 새 스냅샷으로 바꾸고 Save changes (자동 갱신은 유료라 꺼져 있음)
# 넣는 것: ACL 연구 코드·설정·사전등록·결정 기록·테스트·RunPod 스크립트·결과(jsonl, 표, 보고서, acl 그림).
# 빼는 것: paper/(실명 PDF·이전 원고), 이전 프로젝트 결과·설정·문서, 노트북, tools/.
# runpod/ 의 저장소 주소·git 사용자 이름·이메일은 자리표시자로 바꾼다(익명화 사이트의 용어 치환은 PDF 에 적용되지 않으므로
# 바이너리는 acl 그림과 원고 그림(rs_·rsn_acl_fig)만 넣는다).
set -euo pipefail
SRC=${1:-acl2027}
DST=acl2027-anon
cd "$(git rev-parse --show-toplevel)"

INCLUDE=(qwer analysis configs/acl configs/subsets tests/acl runpod scripts/run_acl.py scripts/check_overlap.py
         docs/preregistration_acl.md docs/decision_log.md docs/acl_assumptions.md docs/overlap_report.md
         docs/runpod_timing.md requirements-acl.txt requirements.txt .gitignore
         results/acl results/tables results/reports)

IDX=$(mktemp); trap 'rm -f "$IDX"' EXIT
export GIT_INDEX_FILE="$IDX"
git read-tree --empty
for p in "${INCLUDE[@]}"; do
  git ls-tree -r --full-tree "$SRC" -- "$p" | grep -v '/__pycache__/' | git update-index --index-info
done
git ls-tree -r --full-tree "$SRC" -- results/figures | grep -E 'results/figures/(acl_fig|rs_|rsn_acl_fig)' | git update-index --index-info
git update-index --force-remove runpod/monitor.ipynb 2>/dev/null || true

# runpod/ 텍스트의 신원 정보를 자리표시자로
while read -r mode sha _ path; do
  new=$(git cat-file blob "$sha" | sed -e 's#skytinstone/QWER#ANONYMOUS/REPO#g' \
        -e "s#SHiBA's MASTER#anonymous#g" -e 's#110448207+skytinstone@users.noreply.github.com#anonymous@example.com#g' \
        -e 's#skytinstone#ANONYMOUS#g' | git hash-object -w --stdin)
  git update-index --cacheinfo "$mode,$new,$path"
done < <(git ls-files -s -- runpod)

# 이전 보고서와 실명 arXiv 판으로 이어지는 단서를 가린다 (2026-12-21):
#  - 패키지 qwer/ → calibinfl/, 텍스트의 qwer·QWER 표기 치환 (import, 경로, Pod 클론 이름, QWER-CL)
#  - docs/decision_log.md 에서 arXiv 실명판·이전 보고서·저자를 언급하는 행(실명판·저장소 첫 ID)은 내용 칸만 가린다(날짜·전후 표시는 유지)
ANON_PY=$(cat <<'PY'
import re, sys
path = sys.argv[1]
data = sys.stdin.buffer.read()
try:
    s = data.decode("utf-8")
except UnicodeDecodeError:
    sys.stdout.buffer.write(data); sys.exit(0)
if "\x00" in s:
    sys.stdout.buffer.write(data); sys.exit(0)
if path == "docs/decision_log.md":
    out = []
    for line in s.split("\n"):
        if line.startswith("| 20") and re.search(r"실명|2612\.|shin2026|QWER-265C|qwer\.sty|Horcrux|horcrux|skytinstone", line):
            cells = line.split(" | ")
            if len(cells) >= 4:
                line = " | ".join([cells[0], "(익명 심사를 위해 가림)"] + ["-"] * (len(cells) - 3) + [cells[-1]])
        else:
            line = line.replace("(`\\anonv{익명}{arXiv}` 매크로, arXiv v2 출력은 바이트 단위 불변)", "")
        out.append(line)
    s = "\n".join(out)
if path.startswith("results/") and (path.endswith(".jsonl") or path.endswith(".json")):
    # 실행 커밋 해시는 공개 저장소로 이어지므로 상수로 바꾼다(다른 필드·수치는 그대로)
    s = re.sub(r'("git_commit":\s*)"[0-9a-fA-F]+"', r'\1"redacted"', s)
# 이 저장소의 커밋 해시(7자 이상 접두 포함)는 공개 저장소로 이어지므로 가린다(본문도 커밋 식별자를 밝히지 않음)
import os
_commits = open(os.environ["ANON_COMMITS"]).read().split()
def _mask(m):
    h = m.group(0)
    return "<commit withheld>" if any(c.startswith(h) for c in _commits) else h
if not path.startswith("results/acl/"):
    s = re.sub(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])", _mask, s)
# 이전 보고서의 arXiv 번호는 v2 에서 실명판으로 이어지므로 뺀다 (2026-12-30, 익명판 PDF 와 같음)
s = re.sub(r",\s*arXiv:?\s*2612\.01177(?:v\d+)?", "", s)
s = re.sub(r"arXiv:?\s*2612\.01177(?:v\d+)?", "arXiv number withheld", s)
s = re.sub(r"2612\.01177(?:v\d+)?", "(arXiv number withheld)", s)
s = s.replace("QWER-CL", "KL-weighted GPTQ (W3-cl)")
s = re.sub(r"QWER", "REPO", s)
s = re.sub(r"(?<![A-Za-z0-9])qwer(?![A-Za-z0-9])", "calibinfl", s)
sys.stdout.buffer.write(s.encode("utf-8"))
PY
)
export ANON_COMMITS=$(mktemp); git rev-list --all > "$ANON_COMMITS"
while read -r mode sha _ path; do
  new=$(git cat-file blob "$sha" | python3 -c "$ANON_PY" "$path" | git hash-object -w --stdin)
  npath=$(printf '%s' "$path" | sed -E 's#^qwer/#calibinfl/#')
  [ "$npath" != "$path" ] && git update-index --force-remove "$path"
  git update-index --add --cacheinfo "$mode,$new,$npath"
done < <(git ls-files -s)

README=$(cat <<'EOF'
# The Calibration Trap: WikiText Calibration Lengthens Reasoning in Three-Bit GPTQ — code and data

Anonymous snapshot for review.

- `docs/preregistration_acl.md` — preregistration and its deviations (sections 6–15; Deviations 1–10 there are
  Amendments 1–10 in the paper); `docs/decision_log.md` — every later decision with its date and whether it was made
  before or after results were seen. Both documents are written in Korean.
- `configs/acl/` — cell definitions (`axes.yaml`) and run tiers (`plan.yaml`).
- `calibinfl/acl/` — calibration windows, GPTQ quantization, generation, scoring, statistics, text features.
- `scripts/run_acl.py` — entry point (`calib`, `quant`, `eval`, `probe`, `textfeat`); `runpod/` — the run scripts.
- `analysis/acl_dev1.py` (confirmatory tests), `acl_study2.py` (second confirmatory study), `acl_mech.py` (post hoc),
  `acl_report.py`, `acl_risk.py`, `acl_figures.py`, `acl_dev4.py`, `acl_dev5.py`, `acl_dev7.py`, `acl_dev10.py`
  (registered tests of Amendments 4–10), `acl_restructure.py` and `acl_rs_names.py` (the tables, figures and in-text
  numbers of the paper) — every number and table of the paper is computed from `results/acl/**.jsonl` by these
  scripts.
- `results/` — per-sample outputs (`results/acl/`), generated tables, reports and figures.
- `tests/acl/` — CPU tests (`pytest -q tests/acl`).

Install: `pip install -r requirements-acl.txt`.
EOF
)
h=$(printf '%s\n' "$README" | git hash-object -w --stdin)
git update-index --add --cacheinfo "100644,$h,README.md"

TREE=$(git write-tree)
PARENT=()
git rev-parse -q --verify "refs/heads/$DST" >/dev/null && PARENT=(-p "$DST")
SRC_SHA=$(git rev-parse --short "$SRC")
C=$(GIT_AUTHOR_NAME=Anonymous GIT_AUTHOR_EMAIL=anonymous@example.com \
    GIT_COMMITTER_NAME=Anonymous GIT_COMMITTER_EMAIL=anonymous@example.com \
    git commit-tree "$TREE" ${PARENT[@]+"${PARENT[@]}"} -m "anonymous snapshot")
git update-ref "refs/heads/$DST" "$C"
echo "$DST → $C (원본 $SRC_SHA), 파일 $(git ls-tree -r "$C" | wc -l | tr -d ' ')개"
