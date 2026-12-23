import json
import tomllib

import pytest

from memorybench.adapter import MemoryBenchAdapter


def test_tasks(tmp_path, monkeypatch):
    def fixture(name, root):
        return (
            [],
            [
                {
                    "test_idx": 12,
                    "input_prompt": "question",
                    "lang": "zh",
                    "info": {"golden_answer": "hidden"},
                }
            ],
            {},
        )

    monkeypatch.setattr("memorybench.adapter.load", fixture)
    adapter = MemoryBenchAdapter(tmp_path, subsets=["LexEval-QA"])
    adapter.run()
    assert len(list(tmp_path.iterdir())) == 2
    for task in tmp_path.iterdir():
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["task"]["name"] == "thuir/" + task.name
        assert "hidden" not in (task / "instruction.md").read_text()
        assert "question" in (task / "instruction.md").read_text()
        assert [p.name for p in (task / "environment").iterdir()] == ["Dockerfile"]
        assert (
            json.loads((task / "tests/reference.json").read_text())["golden_answer"]
            == "hidden"
        )
    with pytest.raises(FileExistsError):
        adapter.run()
    with pytest.raises(ValueError):
        MemoryBenchAdapter(tmp_path, task_ids=["absent"]).run()


def test_verifier_checks_output(tmp_path):
    import subprocess

    from memorybench.adapter import PACKAGE

    script = PACKAGE / "task-template/tests/test.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert script.stat().st_mode & 0o111
    # Simulate a successful process that failed to publish a reward.
    body = (
        script.read_text()
        .replace("python -I /tests/score.py", "true")
        .replace("/logs/verifier", str(tmp_path))
    )
    assert subprocess.run(["bash", "-c", body], check=False).returncode != 0
