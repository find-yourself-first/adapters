import json

import pytest

from memorybench.adapter import oracle
from memorybench.score import evaluate, verify


@pytest.mark.parametrize(
    "cat,gold,response,expected",
    [
        (1, "apples, pears", "apple", 0.5),
        (2, "in May", "June", 0),
        (3, "Tokyo; Kyoto", "Tokyo", 1),
        (4, "the running dogs", "run dog", 1),
        (5, '{"a":"not mentioned","b":"there"}', "(a)", 1),
        (5, '{"b":"no information available","a":"yes"}', "a", 0),
    ],
)
def test_locomo(cat, gold, response, expected):
    info = {"category": cat, "golden_answer": gold}
    assert evaluate(info, response) == expected
    assert evaluate(info, oracle(info)) == 1


def test_raw_rouge():
    info = {"golden_answer": "法律援助。"}
    assert 0.999999 < evaluate(info, "法律援助") < 1
    assert evaluate(info, "！！") == 0


def test_status(tmp_path):
    answer = tmp_path / "answer.txt"
    info = {"category": 4, "golden_answer": "blue"}
    verify(info, answer, tmp_path)
    assert json.loads((tmp_path / "score.json").read_text())["status"] == "nop"
    answer.write_text("green")
    verify(info, answer, tmp_path)
    assert json.loads((tmp_path / "score.json").read_text()) == {
        "status": "ok",
        "score": 0,
    }
    (tmp_path / "reward.txt").unlink()
    answer.write_bytes(b"\xff")
    verify(info, answer, tmp_path)
    assert json.loads((tmp_path / "score.json").read_text()) == {
        "status": "invalid",
        "score": 0.0,
    }
    assert float((tmp_path / "reward.txt").read_text()) == 0


def test_long_rouge():
    text = " ".join(["法律援助"] * 1100)
    assert 0.999999 < evaluate({"golden_answer": text}, text) < 1
