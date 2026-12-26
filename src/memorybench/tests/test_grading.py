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


@pytest.fixture
def judge_settings(monkeypatch):
    for key in ("EVALUATE_MODEL", "EVALUATE_BASE_URL", "EVALUATE_API_KEY"):
        monkeypatch.setenv(key, "dummy")


@pytest.mark.parametrize(
    "reply",
    [
        "I cannot rate these 5 criteria.",
        "3/5",
        "###Score of the answer: 3 or 4",
        "I refuse. ###Score of the answer: 5",
        "0",
        None,
    ],
)
def test_nfcats_rejects_ambiguous_ratings(reply, judge_settings, tmp_path, monkeypatch):
    responses = iter([reply] * 3 + ["###Score of the answer: 3"])
    module = SimpleNamespace(prompt_template="{} {}")
    model = SimpleNamespace(generate_response=lambda *a, **k: next(responses))
    evaluator = SimpleNamespace(dataset_name="NFCats", openai_model=model)
    monkeypatch.setattr(score, "_build_judge", lambda subset: (module, evaluator))
    answer = tmp_path / "answer.txt"
    answer.write_text("example")
    reference = {"judge_subset": "NFCats", "input_prompt": "query", "info": {}}
    with pytest.raises(ValueError, match="valid rating"):
        score.verify(reference, answer, tmp_path)
    assert not (tmp_path / "reward.txt").exists()
    assert score.judge(reference, "example") == 0.6


def test_nfcats_retries_then_accepts_single_integer():
    responses = iter(["I cannot rate these 5 criteria.", "1 2", "  4\n"])
    module = SimpleNamespace(prompt_template="{} {}")
    model = SimpleNamespace(generate_response=lambda *a, **k: next(responses))
    evaluator = SimpleNamespace(dataset_name="NFCats", openai_model=model)
    assert score._short_judge(module, evaluator, "query", {}, "response") == 0.8


def _checklist_row(index, rating):
    return {"checklist_id": index, "reason": "example", "evaluation_score": rating}


@pytest.mark.parametrize(
    "item", [None, {"checklist_id": 1, "evaluation_score": 1, "reason": 42}]
)
def test_checklist_rejects_wrong_types(item):
    model = SimpleNamespace(generate_response=lambda: json.dumps([item]))
    wrapper = score._ChecklistJudge(model, [{"checklist_id": 1}])
    with pytest.raises(TypeError, match="checklist"):
        wrapper.generate_response()


@pytest.mark.parametrize(
    "bad_row",
    [
        _checklist_row(1, 1),  # duplicate ID, valid-looking full scores
        _checklist_row(3, 1),
        _checklist_row(2.4, 1),
        _checklist_row(2, 0.7),
        _checklist_row(2, True),
        _checklist_row(2, "1"),
        {"checklist_id": 2, "evaluation_score": 1},
    ],
)
def test_checklist_validation_precedes_numeric_conversion(bad_row):
    checklist = [{"checklist_id": 1}, {"checklist_id": 2}]
    bad = json.dumps([_checklist_row(1, 1), bad_row])
    good = json.dumps([_checklist_row(2, 0.25), _checklist_row(1, 1)])
    responses = iter([bad, good])
    wrapper = score._ChecklistJudge(
        SimpleNamespace(generate_response=lambda: next(responses)), checklist
    )
    with pytest.raises(ValueError):
        wrapper.generate_response()
    assert wrapper.generate_response() == good


def test_duplicate_checklist_exhaustion_is_judge_failure(
    judge_settings, tmp_path, monkeypatch
):
    duplicate = json.dumps([_checklist_row(1, 1), _checklist_row(1, 1)])
    evaluator = SimpleNamespace(
        openai_model=SimpleNamespace(generate_response=lambda: duplicate),
        _contains_judge_error=lambda m: m.get("judge_error", False),
    )

    def grade(*args):
        # Upstream retries parse failures, then reports judge_error.
        for _ in range(3):
            try:
                evaluator.openai_model.generate_response()
                return {"llm_judge_score": 1}
            except ValueError:
                continue
        return {"judge_error": True, "llm_judge_score": 0}

    evaluator.evaluate_single = grade
    monkeypatch.setattr(score, "_build_judge", lambda subset: (None, evaluator))
    answer = tmp_path / "answer.txt"
    answer.write_text("example")
    reference = {
        "judge_subset": "HelloBench-Academic&Knowledge-QA",
        "input_prompt": "query",
        "info": {"checklist": [{"checklist_id": 1}, {"checklist_id": 2}]},
    }
    with pytest.raises(RuntimeError, match="Upstream judge failed"):
        score.verify(reference, answer, tmp_path)
    assert not (tmp_path / "reward.txt").exists()


@pytest.mark.parametrize(
    "answer",
    [
        "{}",
        "no answer",
        '{"limitations": []}',
        '{"limitations": " "}',
        '{"limitations": 1}',
        '{"limitations": ["ok", null]}',
        '["idea"]',
        '```json\n{"limitations": [false]}\n```',
    ],
)
def test_invalid_limitgen_answer_keeps_zero_without_judge(
    tmp_path, monkeypatch, answer
):
    monkeypatch.setattr(score, "judge", lambda *a: pytest.fail("Judge must not run"))
    path = tmp_path / "answer.txt"
    path.write_text(answer)
    score.verify({"judge_subset": "LimitGen-Syn"}, path, tmp_path)
    assert json.loads((tmp_path / "score.json").read_text()) == {
        "status": "invalid",
        "score": 0,
    }
    assert float((tmp_path / "reward.txt").read_text()) == 0


@pytest.mark.parametrize(
    "answer",
    [
        '{"limitations":"a"}',
        '{"limitations":["a","b","c",false]}',
        'intro\n```json\n{"limitations":["a"]}\n```\ntext',
    ],
)
def test_limitgen_valid_answers_pass_through_and_judge_failures_propagate(
    tmp_path, monkeypatch, answer
):
    def grade(reference, response):
        assert response == answer
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr(score, "judge", grade)
    path = tmp_path / "answer.txt"
    path.write_text(answer)
    with pytest.raises(RuntimeError, match="judge unavailable"):
        score.verify({"judge_subset": "LimitGen-Syn"}, path, tmp_path)
    assert not (tmp_path / "reward.txt").exists()
