import json

import pytest
from dirhash import dirhash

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
                "task_checksum": dirhash(task, "sha256"),
                "exception_info": failure,
                "verifier_result": {"rewards": {"reward": score}},
            }
            (trial / "result.json").write_text(json.dumps(result))
            status = "nop" if i == 3 and arm == "none" else "ok"
            (logs / "score.json").write_text(
                json.dumps({"status": status, "score": score})
            )
    report = compare(tasks, jobs)["test"]
    assert "pairs" not in report and "mean_delta" not in report
    assert report["comparisons"]["bm25"]["pairs"] == 2
    assert report["comparisons"]["bm25"]["mean_delta"] == 0.5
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


@pytest.fixture
def recorded_trial(tmp_path):
    task = tmp_path / "tasks/sample"
    trial = tmp_path / "job/sample__trial"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(
        '[task]\nname="thuir/sample"\n[metadata]\nsubset="Locomo-0"\narm="none"\ntest_idx=143\n'
    )
    (task / "instruction.md").write_text("Original context")
    (task / "tests/score.py").write_text("# grader")
    (trial / "verifier").mkdir(parents=True)
    # Independent fixture from Harbor 0.31.0 Packager and Task.checksum.
    lock = {
        "task": {
            "digest": "sha256:13b4106b4f06836ba0f2f712a142007f9903d259707cd0d4999a8e5008c78e9e"
        }
    }
    (trial / "lock.json").write_text(json.dumps(lock))
    result = {
        "task_name": "thuir/sample",
        "task_checksum": "0ed44944b098851d136e8b8a96cbef7430dfc571688226188813cd6094ce5f27",
        "verifier_result": {"rewards": {"reward": 1}},
    }
    (trial / "result.json").write_text(json.dumps(result))
    (trial / "verifier/score.json").write_text('{"status":"ok","score":1}')
    return task, trial


@pytest.mark.parametrize("source", ["both", "lock", "checksum"])
@pytest.mark.parametrize("changed", ["instruction.md", "tests/score.py", "task.toml"])
def test_reject_same_name_different_contents(recorded_trial, source, changed):
    task, trial = recorded_trial
    if source == "checksum":
        (trial / "lock.json").unlink()
    if source == "lock":
        path = trial / "result.json"
        result = json.loads(path.read_text())
        del result["task_checksum"]
        path.write_text(json.dumps(result))
    report = compare(task.parent, trial.parent)
    assert report["Locomo-0"]["arms"]["none"]["mean"] == 1
    with (task / changed).open("a") as stream:
        stream.write("\n# rebuilt")
    with pytest.raises(ValueError, match="mismatch for thuir/sample"):
        compare(task.parent, trial.parent)


def test_matching_lock_does_not_override_stale_result(recorded_trial):
    task, trial = recorded_trial
    path = trial / "result.json"
    result = json.loads(path.read_text())
    result["task_checksum"] = "0" * 64
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="checksum mismatch for thuir/sample"):
        compare(task.parent, trial.parent)


def test_unverifiable_score_is_not_counted(recorded_trial):
    task, trial = recorded_trial
    path = trial / "result.json"
    result = json.loads(path.read_text())
    del result["task_checksum"]
    path.write_text(json.dumps(result))
    (trial / "lock.json").unlink()
    with pytest.raises(ValueError, match="Missing task digest.*thuir/sample"):
        compare(task.parent, trial.parent)
    # A setup failure can predate the lock. Keep it visible but unscored.
    result["exception_info"] = {"exception_type": "SetupError"}
    path.write_text(json.dumps(result))
    assert compare(task.parent, trial.parent)["Locomo-0"]["arms"]["none"] == {
        "counts": {"error": 1},
        "mean": None,
    }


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
    assert report["comparisons"]["bm25"]["pairs"] == 1
    assert report["arms"]["mem0"]["mean"] == pytest.approx(1.4 / 3)


def test_backend_only_job_reports_missing_baseline():
    from memorybench.report import summarize

    report = summarize({1: {"bm25": {"status": "ok", "score": 0.5}}}, {"bm25"})
    assert report["arms"]["none"]["counts"] == {"missing": 1}
    assert report["arms"]["bm25"]["mean"] == 0.5
    assert report["comparisons"]["bm25"]["pairs"] == 0
    assert report["comparisons"]["bm25"]["mean_delta"] is None


@pytest.mark.parametrize(
    "failure,status,value",
    [
        ("AgentTimeoutError", "ok", 0.02),
        ("ContextWindowExceededError", "nop", 0),
        ("NonZeroAgentExitCodeError", "invalid", 0),
    ],
)
def test_valid_exception_keeps_reward_and_checks_identity(
    recorded_trial, failure, status, value
):
    task, trial = recorded_trial
    path = trial / "result.json"
    result = json.loads(path.read_text())
    result.update(exception_info={"exception_type": failure}, reward_valid=True)
    result["verifier_result"]["rewards"]["reward"] = value
    path.write_text(json.dumps(result))
    (trial / "verifier/score.json").write_text(
        json.dumps({"score": value, "status": status})
    )
    report = compare(task.parent, trial.parent)["Locomo-0"]
    assert report["arms"]["none"] == {"counts": {status: 1}, "mean": value}
    assert report["rows"][0]["none"]["exception_type"] == failure
    (trial / "lock.json").unlink()
    del result["task_checksum"]
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Missing task digest"):
        compare(task.parent, trial.parent)


def test_graded_exceptions_change_paired_delta(tmp_path):
    from memorybench.report import read_score, summarize

    logs = tmp_path / "verifier"
    logs.mkdir()
    (logs / "score.json").write_text('{"status":"ok","score":0.02}')
    result = {
        "exception_info": {"exception_type": "AgentTimeoutError"},
        "reward_valid": True,
        "verifier_result": {"rewards": {"reward": 0.02}},
    }

    def paired():
        failed = read_score(tmp_path, result)
        items = {
            i: {
                "none": {"status": "ok", "score": 0.14},
                "bm25": failed if i < 10 else {"status": "ok", "score": 0.15},
            }
            for i in range(50)
        }
        return summarize(items, {"none", "bm25"})["comparisons"]["bm25"]

    assert paired()["pairs"] == 50
    assert paired()["mean_delta"] == pytest.approx(-0.016)
    result["exception_info"]["exception_type"] = "VerifierTimeoutError"
    result["reward_valid"] = False
    assert paired()["pairs"] == 40
    assert paired()["mean_delta"] == pytest.approx(0.01)
    result["reward_valid"] = True
    result["verifier_result"]["rewards"]["reward"] = 0.4
    assert paired()["excluded"] == 10


@pytest.mark.parametrize(
    "service,source,transfer,status,score,excluded",
    [
        (None, "/logs/artifacts", "failed", "nop", 0, 1),
        ("main", "/logs/artifacts/", "failed", "ok", 0.3, 1),
        ("main", "/logs/artifacts/answer.txt", "failed", "ok", 0.3, 1),
        (None, "/logs/artifacts", "empty", "nop", 0, 0),
        (None, "/logs/artifacts", "ok", "nop", 0, 0),
        ("sidecar", "/logs/artifacts", "failed", "ok", 0.3, 0),
        (None, "/logs/other", "failed", "ok", 0.3, 0),
    ],
)
def test_answer_transfer(
    recorded_trial, service, source, transfer, status, score, excluded
):
    from memorybench.report import read_score, summarize

    _, trial = recorded_trial
    (trial / "artifacts").mkdir()
    (trial / "artifacts/manifest.json").write_text(
        json.dumps([{"source": source, "status": transfer, "service": service}])
    )
    (trial / "verifier/score.json").write_text(
        json.dumps({"status": status, "score": score})
    )
    result = {
        "exception_info": {"exception_type": "AgentTimeoutError"},
        "reward_valid": True,
        "verifier_result": {"rewards": {"reward": score}},
    }
    baseline = read_score(trial, result)
    assert baseline["status"] == ("error" if excluded else status)
    comparison = summarize(
        {1: {"none": baseline, "bm25": {"status": "ok", "score": 0.6}}},
        {"none", "bm25"},
    )["comparisons"]["bm25"]
    assert comparison["pairs"] == 1 - excluded
    assert comparison["excluded"] == excluded
    assert comparison["mean_delta"] == (None if excluded else 0.6 - score)


def test_server_failure_placeholder_only_for_verified_unscored_trials(recorded_trial):
    task, trial = recorded_trial
    path = trial / "result.json"
    result = json.loads(path.read_text())
    digest = json.loads((trial / "lock.json").read_text())["task"]["digest"]
    result.update(
        exception_info={"exception_type": "CancelledError"},
        reward_valid=False,
        verifier_result=None,
        task_checksum=digest.removeprefix("sha256:"),
    )
    path.write_text(json.dumps(result))
    assert compare(task.parent, trial.parent)["Locomo-0"]["arms"]["none"]["counts"] == {
        "error": 1
    }
    for valid, verifier in [(True, None), (False, {"rewards": {"reward": 1}})]:
        result.update(reward_valid=valid, verifier_result=verifier)
        path.write_text(json.dumps(result))
        with pytest.raises(ValueError, match="checksum mismatch"):
            compare(task.parent, trial.parent)
    result.update(reward_valid=False, verifier_result=None)
    path.write_text(json.dumps(result))
    (trial / "lock.json").unlink()
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare(task.parent, trial.parent)
