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


def _sample(subset, root):
    return (
        [
            {"test_idx": i, "dialog": [{"role": "user", "content": f"train {i}"}]}
            for i in range(3)
        ],
        [
            {
                "test_idx": 5,
                "input_prompt": "question",
                "lang": "en",
                "info": {"golden_answer": "hidden"},
            }
        ],
        {},
    )


def test_preflight_preserves_all_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr("memorybench.adapter.load", _sample)
    conflict = tmp_path / "memorybench-lexeval-qa-5-bm25"
    conflict.mkdir()
    for overwrite in (True, False):
        with pytest.raises(FileExistsError):
            MemoryBenchAdapter(
                tmp_path, subsets=["LexEval-QA"], overwrite=overwrite
            ).run()
        assert list(tmp_path.iterdir()) == [conflict]


def test_checkpoints_and_custom_backend(tmp_path, monkeypatch):
    from memorybench.report import compare

    monkeypatch.setattr("memorybench.adapter.load", _sample)
    seen = []

    class Custom:
        model = 'test "only"'

        def __init__(self, train, corpus):
            seen.append([d["test_idx"] for d in train])

        def retrieve(self, question, k):
            assert question == "question" and k == 5
            return [("id", "one example")]

    MemoryBenchAdapter(
        tmp_path,
        subsets=["LexEval-QA"],
        arms=["none", "custom"],
        checkpoints=[0, 1, 3],
        factories={"custom": Custom},
    ).run()
    assert seen == [[], [1], [1, 0, 2]]
    assert len(list(tmp_path.iterdir())) == 6
    for task in tmp_path.iterdir():
        config = tomllib.loads((task / "task.toml").read_text())
        meta = config["metadata"]
        assert config["agent"]["network_mode"] == "no-network"
        assert "network_mode" not in config["environment"]
        assert len(meta["snapshot_id"]) == 64
        if meta["arm"] == "custom":
            assert meta["backend_model"] == Custom.model
            assert meta["training_dialogs"] == meta["checkpoint"]
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    assert set(compare(tmp_path, jobs)) == {f"LexEval-QA@{s}" for s in [0, 1, 3]}


def test_bad_combinations_do_not_create_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr("memorybench.adapter.load", _sample)
    for kwargs in [
        {"arms": ["mem0"], "subsets": ["DialSim-friends"]},
        {"checkpoints": [4]},
        {"checkpoints": [-1]},
        {"arms": ["unknown"]},
        {"arms": ["../bad"], "factories": {"../bad": object}},
        {"arms": ["none"], "factories": {"none": object}},
    ]:
        with pytest.raises(ValueError):
            MemoryBenchAdapter(tmp_path, **kwargs).run()
    assert not list(tmp_path.iterdir())


def test_judge_isolated_from_agent(tmp_path, monkeypatch):
    monkeypatch.setattr("memorybench.adapter.load", _sample)
    monkeypatch.setenv("EVALUATE_API_KEY", "should-never-be-copied")
    MemoryBenchAdapter(
        tmp_path, subsets=["HelloBench-Academic&Knowledge-QA"], arms=["none"]
    ).run()
    (task,) = tmp_path.iterdir()
    assert task.name == "memorybench-hellobench-academic-and-knowledge-qa-5-none"
    assert not (task / "solution").exists()
    cfg = tomllib.loads((task / "task.toml").read_text())
    assert cfg["verifier"]["env"]["EVALUATE_API_KEY"] == "${EVALUATE_API_KEY}"
    assert "env" not in cfg["agent"]
    agent_image = (task / "environment/Dockerfile").read_text()
    assert "/opt/memorybench" not in agent_image and "JUDGE_REF" not in agent_image
    verifier_image = (task / "tests/Dockerfile").read_text()
    assert "JUDGE_REF" in verifier_image and verifier_image.rstrip().endswith(
        "COPY . /tests/"
    )
    assert cfg["verifier"]["environment_mode"] == "separate"
    assert "hidden" not in (task / "instruction.md").read_text()
    assert (
        json.loads((task / "tests/reference.json").read_text())["input_prompt"]
        == "question"
    )


def test_failed_backend_preserves_existing_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr("memorybench.adapter.load", _sample)

    def fail(*args):
        raise RuntimeError("backend unavailable")

    with pytest.raises(RuntimeError, match="backend unavailable"):
        MemoryBenchAdapter(
            tmp_path, arms=["none", "bad"], factories={"bad": fail}
        ).run()
    assert not list(tmp_path.iterdir())


def test_chat_role_preservation(monkeypatch, tmp_path):
    original = [
        {"role": "system", "content": "Follow the rubric."},
        {"role": "user", "content": "Which law?"},
    ]

    def sample(name, root):
        train, test, corpus = _sample(name, root)
        test[0]["input_prompt"] = original
        return train, test, corpus

    class Capture:
        model = "test"

        def retrieve(self, question, k):
            assert question == "Which law?"
            return []

    monkeypatch.setattr("memorybench.adapter.load", sample)
    MemoryBenchAdapter(
        tmp_path,
        subsets=["JuDGE"],
        arms=["custom"],
        factories={"custom": lambda *_: Capture()},
    ).run()
    (task,) = tmp_path.iterdir()
    assert (
        (task / "instruction.md")
        .read_text()
        .startswith("System:\nFollow the rubric.\n\nUser:\n")
    )
    assert (
        json.loads((task / "tests/reference.json").read_text())["input_prompt"]
        == original
    )


@pytest.mark.parametrize(
    "subset", ["LexEval-Judge", "LexEval-QA", "LexEval-Summarization"]
)
def test_lexeval_judge_opt_in(tmp_path, monkeypatch, subset):
    from memorybench.adapter import PACKAGE
    from memorybench.report import compare

    monkeypatch.setattr("memorybench.adapter.load", _sample)
    MemoryBenchAdapter(tmp_path, subsets=[subset], arms=["none"]).run()
    MemoryBenchAdapter(
        tmp_path, subsets=[subset], arms=["bm25"], judge_lexeval=True
    ).run()
    (baseline,) = tmp_path.glob("*-none")
    (judged,) = tmp_path.glob("*-bm25")
    assert not (baseline / "tests/Dockerfile").exists()
    assert (judged / "tests/Dockerfile").read_bytes() == (
        PACKAGE / "Dockerfile.judge"
    ).read_bytes()
    assert (judged / "environment/Dockerfile").read_bytes() == (
        baseline / "environment/Dockerfile"
    ).read_bytes()
    assert json.loads((judged / "tests/reference.json").read_text()) == {
        "input_prompt": "question",
        "judge_subset": subset,
        "info": {"golden_answer": "hidden"},
    }
    with pytest.raises(ValueError, match="Mixed scoring protocols"):
        compare(tmp_path, tmp_path)


def test_shared_baseline(tmp_path, monkeypatch):
    from dirhash import dirhash

    from memorybench.report import compare

    monkeypatch.setattr("memorybench.adapter.load", _sample)
    tasks, job = tmp_path / "tasks", tmp_path / "jobs"
    MemoryBenchAdapter(
        tasks, subsets=["LexEval-QA"], checkpoints=[1, 0, 3], share_baseline=True
    ).run()
    assert len(list(tasks.iterdir())) == 4
    (baseline,) = tasks.glob("*-none")
    for task in tasks.iterdir():
        trial = job / task.name
        (trial / "verifier").mkdir(parents=True)
        value = 0.25 if task == baseline else 0.75
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "thuir/" + task.name,
                    "task_checksum": dirhash(task, "sha256"),
                    "verifier_result": {"rewards": {"reward": value}},
                }
            )
        )
        (trial / "verifier/score.json").write_text(
            json.dumps({"status": "ok", "score": value})
        )
    report = compare(tasks, job)
    assert set(report) == {"LexEval-QA@0", "LexEval-QA@1", "LexEval-QA@3"}
    for group in report.values():
        assert group["rows"][0]["baseline_task"] == "thuir/" + baseline.name
        assert group["comparisons"]["bm25"]["mean_delta"] == 0.5
        assert group["scoring"] == "native"
    (job / baseline.name / "result.json").unlink()
    for group in compare(tasks, job).values():
        assert group["comparisons"]["bm25"]["excluded"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [{"checkpoints": [1]}, {"arms": ["bm25"]}, {"limit": 2}, {"task_ids": ["sample"]}],
)
def test_shared_baseline_requires_full_selection(tmp_path, kwargs):
    with pytest.raises(ValueError, match="share-baseline"):
        MemoryBenchAdapter(
            tmp_path, share_baseline=True, **{"checkpoints": [0, 1], **kwargs}
        ).plan()


@pytest.mark.parametrize(
    "old_shared,new_shared,new_steps",
    [(False, True, [0, 1]), (True, True, [1, 2]), (True, False, [1, 2])],
)
def test_shared_baseline_rejects_stale_tasks_before_overwrite(
    tmp_path, monkeypatch, old_shared, new_shared, new_steps
):
    monkeypatch.setattr("memorybench.adapter.load", _sample)
    MemoryBenchAdapter(
        tmp_path, subsets=["LexEval-QA"], checkpoints=[0, 1], share_baseline=old_shared
    ).run()

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    original = snapshot()
    with pytest.raises(FileExistsError, match="Conflicting baseline"):
        MemoryBenchAdapter(
            tmp_path,
            subsets=["LexEval-QA"],
            checkpoints=new_steps,
            share_baseline=new_shared,
            overwrite=True,
        ).run()
    assert snapshot() == original


def test_shared_baseline_replacement_and_disjoint_steps(tmp_path, monkeypatch):
    from memorybench.report import compare

    monkeypatch.setattr("memorybench.adapter.load", _sample)
    for steps in ([0, 1], [0, 1], [2, 3]):
        MemoryBenchAdapter(
            tmp_path,
            subsets=["LexEval-QA"],
            checkpoints=steps,
            share_baseline=True,
            overwrite=True,
        ).run()
    assert len(list(tmp_path.iterdir())) == 6
    assert set(compare(tmp_path, tmp_path)) == {f"LexEval-QA@{i}" for i in range(4)}
