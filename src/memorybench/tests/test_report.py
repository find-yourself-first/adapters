import json

import pytest

from memorybench.report import compare


def test_pairs(tmp_path):
    jobs, tasks = tmp_path / "jobs", tmp_path / "tasks"
    for i in range(4):
        for arm in ("none", "bm25"):
            name = f"q{i}-{arm}"
            task = tasks / name
            task.mkdir(parents=True)
            (task / "task.toml").write_text(
                f'[task]\nname="thuir/{name}"\n[metadata]\nsubset="test"\narm="{arm}"\ntest_idx={i}'
            )
            if i == 1 and arm == "none":
                continue
            trial = jobs / name
            logs = trial / "verifier"
            logs.mkdir(parents=True)
            score = 0.5 if arm == "bm25" else 0
            failure = {"exception_type": "Timeout"} if i == 2 else None
            result = {
                "task_name": "thuir/" + name,
                "exception_info": failure,
                "verifier_result": {"rewards": {"reward": score}},
            }
            (trial / "result.json").write_text(json.dumps(result))
            status = "nop" if i == 3 and arm == "none" else "ok"
            (logs / "score.json").write_text(
                json.dumps({"status": status, "score": score})
            )
    report = compare(tasks, jobs)["test"]
    assert report["pairs"] == 1 and report["mean_delta"] == 0.5
    assert [row["none"]["status"] for row in report["rows"]] == [
        "ok",
        "missing",
        "error",
        "nop",
    ]
    duplicate = jobs / "another"
    duplicate.mkdir()
    (duplicate / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Duplicate"):
        compare(tasks, jobs)


def test_multi_arm_zeros_and_missing_trials():
    from memorybench.report import summarize

    zero = {"status": "invalid", "score": 0}
    answer = {"status": "ok", "score": 0.7}
    blank = {"status": "nop", "score": 0}
    error = {"status": "error"}
    report = summarize(
        {
            1: {"none": answer, "mem0": blank, "bm25": zero},
            2: {"none": zero, "mem0": answer, "bm25": error},
            3: {"none": answer, "mem0": answer},
        },
        {"bm25", "mem0", "none"},
    )
    assert report["comparisons"]["mem0"] == {
        "pairs": 3,
        "mean_delta": 0,
        "wins": 1,
        "losses": 1,
        "ties": 1,
        "excluded": 0,
    }
    assert report["arms"]["bm25"]["counts"] == {"invalid": 1, "error": 1, "missing": 1}
    assert report["comparisons"]["bm25"]["mean_delta"] == -0.7
    assert report["pairs"] == 1
    assert report["arms"]["mem0"]["mean"] == pytest.approx(1.4 / 3)


def test_backend_only_job_reports_missing_baseline():
    from memorybench.report import summarize

    report = summarize({1: {"bm25": {"status": "ok", "score": 0.5}}}, {"bm25"})
    assert report["arms"]["none"]["counts"] == {"missing": 1}
    assert report["arms"]["bm25"]["mean"] == 0.5
    assert report["comparisons"]["bm25"]["pairs"] == 0
    assert report["comparisons"]["bm25"]["mean_delta"] is None
