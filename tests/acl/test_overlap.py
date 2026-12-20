"""중복 검사기: 정규화 차이만 있는 같은 문제를 잡고, 다른 문제는 잡지 않는지."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_overlap as O  # noqa: E402

BENCH = [("math500-a", r"Find $x$ if $\dfrac{1}{2}x = 3$ and $x > 0$. Express your answer in simplest form."),
         ("aime25-0", "Find the sum of all integer bases $b>9$ for which $17_b$ is a divisor of $97_b$."),
         ("math500-b", "What power of 4 is equal to 8? Express your answer as a common fraction.")]


def test_normalize_ignores_latex_and_space():
    a = r"Find $x$ if $\dfrac{1}{2}x = 3$ and $x > 0$."
    b = r"find   x  if \frac{1}{2}x=3 and x>0."
    c = r"Find $x$ if $\left(\tfrac{1}{2}\right)\!x = 3$ and $x > 0$."
    assert O.normalize(a) == O.normalize(b)
    assert O.normalize(c) == O.normalize(r"find x if (\frac{1}{2})x=3 and x>0.")


def test_exact_after_normalization():
    idx = O.Index(BENCH)
    m = idx.match(r"FIND x IF \frac{1}{2} x = 3 AND x>0.  Express your answer in simplest form.")
    assert m == ("math500-a", "exact", 1.0)


def test_ngram_near_duplicate():
    idx = O.Index(BENCH)
    m = idx.match("Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b. (AIME 2025 I, P1)")
    assert m and m[0] == "aime25-0" and m[1] == "13gram" and m[2] >= 0.5


def test_unrelated_not_matched():
    idx = O.Index(BENCH)
    assert idx.match("Let ABC be a triangle with AB = 13, BC = 14 and CA = 15. Find its area.") is None


def test_overlap_ratio_shorter_side():
    a, b = O.normalize("abcdefghijklmnopqrstuvwxyz"), O.normalize("abcdefghijklmnopq")
    assert O.overlap(b, a) == 1.0  # 짧은 쪽 13-gram 이 모두 긴 쪽에 있음
    assert O.overlap("short", "short") == 1.0 and O.overlap("short", "other") == 0.0
