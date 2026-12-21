"""답 추출(</think> 있음/없음, \\boxed 중첩, 잘림)과 H4 후보 추출."""
from calibinfl.acl import scoring


def test_after_think_end():
    t = "reasoning \\boxed{3} more</think>So the answer is \\boxed{5}."
    s = scoring.score(t, False, "5")
    assert s["final_answer"] == "5" and s["correct"] and s["has_think_end"]


def test_final_only_after_think_end():
    t = "reasoning \\boxed{5}</think>Final: \\boxed{4}"
    s = scoring.score(t, False, "5")
    assert s["final_answer"] == "4" and not s["correct"]
    assert s["reasoning_candidates_correct"]  # H4: 중간 정답 후 최종 오답


def test_no_think_end_reads_whole_text():
    t = "think a lot \\boxed{2} then \\boxed{7}"
    s = scoring.score(t, False, "7")
    assert s["final_answer"] == "7" and s["correct"] and not s["has_think_end"]


def test_nested_boxed():
    t = "</think>\\boxed{\\frac{1}{2}}"
    s = scoring.score(t, False, "\\frac{1}{2}")
    assert s["final_answer"] == "\\frac{1}{2}" and s["correct"]
    assert scoring.all_boxed("\\boxed{a_{1}+\\sqrt{2}} x \\boxed {3}") == ["a_{1}+\\sqrt{2}", "3"]


def test_truncated_is_wrong():
    t = "...</think>\\boxed{5}"
    s = scoring.score(t, True, "5")
    assert s["final_answer"] is None and not s["correct"]


def test_no_boxed_is_wrong():
    s = scoring.score("</think>The answer is 5.", False, "5")
    assert s["final_answer"] is None and not s["correct"]


def test_reasoning_part():
    assert scoring.reasoning_part("abc</think>def</think>") == "abc"
    assert scoring.reasoning_part("no end") == "no end"


def test_candidates_boxed_and_answer_is():
    r = "First the answer is 12. Hmm, wait, \\boxed{13}. So the answer is $\\frac{3}{4}$ and the Answer is: 7</think>\\boxed{9}"
    c = scoring.reasoning_candidates(r)
    assert c == ["13", "12", "\\frac{3}{4}", "7"]
    assert "9" not in c  # </think> 이후는 추론 구간이 아니다


def test_answer_is_decimal_kept():
    assert scoring.answer_is("so the answer is 3.5 here") == ["3.5 here"]
    assert scoring.answer_is("the answer is 3.5.") == ["3.5"]


def test_h4_flag_truncated_sample():
    s = scoring.score("long thought, the answer is 70 ... keep going", True, "70")
    assert not s["correct"] and s["reasoning_candidates_correct"]


def test_h4_flag_false_when_no_correct_candidate():
    s = scoring.score("\\boxed{1}</think>\\boxed{2}", False, "3")
    assert not s["reasoning_candidates_correct"] and s["n_reasoning_candidates"] == 1
