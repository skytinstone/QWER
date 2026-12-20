"""단계가 끝날 때 결과(results/, paper/)를 커밋하고 push 한다. 실패해도 실험은 멈추지 않는다."""
import os
import subprocess


def _git(repo, *args, check=True):
    # 인증 정보가 없을 때 비밀번호 프롬프트에서 멈추지 않도록
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env,
                          encoding="utf-8", errors="replace", check=check, timeout=300)


def sync(paths, git_cfg, message, log=print):
    if not git_cfg.get("enabled", True):
        return False
    repo = paths.repo
    if _git(repo, "rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
        log(f"git 저장소가 아니라 업로드 건너뜀: {repo}")
        return False
    targets = [p for p in (paths.results, paths.paper) if p.exists()]
    try:
        _git(repo, "add", "--", *[str(p) for p in targets])
        if _git(repo, "diff", "--cached", "--quiet", check=False).returncode != 0:
            _git(repo, "commit", "-m", message)
            log(f"커밋: {message}")
        if not git_cfg.get("push", True):
            return True
        remote = git_cfg.get("remote", "origin")
        branch = git_cfg.get("branch") or _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        for attempt in range(3):
            r = _git(repo, "push", remote, f"HEAD:{branch}", check=False)
            if r.returncode == 0:
                log(f"push 완료 → {remote}/{branch}")
                return True
            # 다른 곳(로컬 PC 등)에서 먼저 올린 커밋이 있으면 받아서 다시 시도
            _git(repo, "pull", "--rebase", "--autostash", remote, branch, check=False)
        log(f"push 실패 (다음 단계 끝날 때 다시 시도): {r.stderr.strip()[-300:]}")
    except subprocess.CalledProcessError as e:
        log(f"git 오류 (실험은 계속): {(e.stderr or '').strip()[-300:]}")
    except subprocess.TimeoutExpired:
        log("git 시간 초과 (실험은 계속)")
    return False
