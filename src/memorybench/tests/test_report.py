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
