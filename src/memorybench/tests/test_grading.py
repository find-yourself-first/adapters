import json
import os
from types import SimpleNamespace

import pytest

from memorybench import score
from memorybench.oracle import oracle, uses_judge


@pytest.mark.parametrize("kind", ["symlink", "directory", "fifo", "permission"])
def test_bad_artifact_gets_zero(tmp_path, monkeypatch, kind):
    answer = tmp_path / "answer.txt"
    if kind == "symlink":
        answer.symlink_to(tmp_path / "absent")
    elif kind == "directory":
        answer.mkdir()
    elif kind == "fifo":
        os.mkfifo(answer)
    else:
        answer.touch()

        def deny(path, *args, **kwargs):
            if path == answer:
                raise PermissionError
            return read_text(path, *args, **kwargs)

        read_text = type(answer).read_text
        monkeypatch.setattr(type(answer), "read_text", deny)
    (tmp_path / "reward.txt").write_text("1")
    score.verify({"judge_subset": "NFCats"}, answer, tmp_path)
    assert (tmp_path / "reward.txt").read_text() == "0.0"
    assert json.loads((tmp_path / "score.json").read_text()) == {
        "status": "invalid",
        "score": 0,
    }


def test_failed_reference_leaves_no_stale_reward(tmp_path):
    answer = tmp_path / "answer.txt"
    answer.write_text("answer")
    reward = tmp_path / "reward.txt"
    reward.write_text("1")
    with pytest.raises(ValueError):
        score.verify({"category": 8, "golden_answer": "x"}, answer, tmp_path)
    assert not reward.exists()


def test_references_and_grading_modes():
    assert not uses_judge("LexEval-Judge")
    assert not uses_judge("Locomo-9")
    assert uses_judge("JuDGE")
    assert oracle({"pr-abstract": "news"}, "JRE-L") == "news"
    assert json.loads(oracle({"ground_truth": "issue"}, "LimitGen-Syn")) == {
        "limitations": ["issue"]
    }
    for subset in (
        "NFCats",
        "WritingBench-Creative&Design",
        "IdeaBench",
        "HelloBench-Academic&Knowledge-QA",
    ):
        assert uses_judge(subset)
        assert oracle({}, subset) is None


def test_missing_judge_configuration(monkeypatch):
    monkeypatch.delenv("EVALUATE_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="EVALUATE_MODEL"):
        score.judge({"judge_subset": "IdeaBench"}, "answer")


@pytest.mark.parametrize("value", [0.6, -1, float("nan"), True, None])
def test_judge_result_validation(tmp_path, monkeypatch, value):
    for key in ("EVALUATE_MODEL", "EVALUATE_BASE_URL", "EVALUATE_API_KEY"):
        monkeypatch.setenv(key, "dummy")
    answer = tmp_path / "answer.txt"
    answer.write_text("example")
    reference = {
        "judge_subset": "JRE-L",
        "input_prompt": "question",
        "info": {"pr-abstract": "example"},
    }

    def grade(question, info, response):
        assert question == "question" and response == info["pr-abstract"]
        return {"llm_judge_score": value or 0, "judge_error": value is None}

    fake = SimpleNamespace(
        evaluate_single=grade, _contains_judge_error=lambda m: m["judge_error"]
    )
    monkeypatch.setattr(score, "_build_judge", lambda subset: (None, fake))
    if value == 0.6:
        score.verify(reference, answer, tmp_path)
        assert float((tmp_path / "reward.txt").read_text()) == 0.6
    else:
        with pytest.raises((RuntimeError, ValueError)):
            score.verify(reference, answer, tmp_path)
        assert not (tmp_path / "reward.txt").exists()


@pytest.mark.parametrize("name", ["NFCats", "DialSim-friends"])
def test_short_judge_distinguishes_failure_from_zero(name):
    responses = iter(["wrong" if name.startswith("DialSim") else "2", "", "", ""])
    module = SimpleNamespace(SYS_PROMPT="", USER_PROMPT="", prompt_template="{} {}")
    model = SimpleNamespace(generate_response=lambda *a, **k: next(responses))
    evaluator = SimpleNamespace(dataset_name=name, openai_model=model)
    args = (module, evaluator, "question", {"golden_answer": "reference"}, "answer")
    assert score._short_judge(*args) == (0.4 if name == "NFCats" else 0.0)
    with pytest.raises(ValueError, match="valid rating"):
        score._short_judge(*args)
