"""생성 텍스트($ACL_TEXTS 또는 $ACL_WORK/texts)를 HF 비공개 dataset 으로 올린다 (실행이 끝난 뒤 한 번).

    HF_TOKEN=... python scripts/upload_texts.py <namespace>/<repo>     # 예: myname/qwer-acl-texts

토큰은 환경변수로만 받는다. 저장소가 없으면 private 으로 만든다.
"""
import os
import sys
from pathlib import Path


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    from huggingface_hub import HfApi

    src = Path(os.environ.get("ACL_TEXTS") or Path(os.environ.get("ACL_WORK", "/workspace")) / "texts")
    if not src.exists():
        print(f"텍스트 폴더 없음: {src}")
        return 1
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(argv[0], repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(src), repo_id=argv[0], repo_type="dataset", path_in_repo="texts")
    print(f"올림: {src} → datasets/{argv[0]}/texts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
