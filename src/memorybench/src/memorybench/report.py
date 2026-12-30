"""Compare one Harbor job with its expected tasks at each replay checkpoint."""

import argparse
import hashlib
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from dirhash import dirhash

SCORED = {"ok", "invalid", "nop"}


def task_digest(task: Path) -> str:
    """Harbor 0.31 Packager.compute_content_hash for our generated task layout."""
    # The adapter emits no symlinks or custom ignore files. Harbor's package
    # digest hashes sorted relative paths and file hashes, unlike Task.checksum.
    files = []
    for path in task.rglob("*"):
        rel = path.relative_to(task)
        if path.is_symlink() or path.name in {".gitignore", ".harborignore"}:
            raise ValueError(
                f"Expected an unmodified generated task: {task.name}/{rel}"
            )
        if not path.is_file() or "__pycache__" in rel.parts:
            continue
        if path.name == ".DS_Store" or path.name.endswith(
            (".pyc", ".swp", ".swo", "~")
        ):
            continue
        if rel.parts[0] in ("environment", "tests", "solution", "steps") or (
            rel.as_posix()
            in ("task.toml", "instruction.md", "README.md", "trajectory.json")
        ):
            files.append(rel.as_posix())
    digest = hashlib.sha256()
    for name in sorted(files):
        file_hash = hashlib.sha256((task / name).read_bytes()).hexdigest()
        digest.update(f"{name}\0{file_hash}\n".encode())
    return "sha256:" + digest.hexdigest()


def check_trial(task: Path, trial: Path, result: dict) -> None:
    """Reject mixed snapshots before counting any scores for this job."""
    name = result["task_name"]
    lock = trial / "lock.json"
    has_lock = lock.exists()
    if has_lock:
        try:
            recorded = json.loads(lock.read_text())["task"]["digest"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid trial lock for {name}") from exc
        if recorded != task_digest(task):
            raise ValueError(f"Trial lock digest mismatch for {name}")
    if "task_checksum" in result:
        # Harbor Server synthesizes this placeholder before a trial has a result.
        # Its checksum is the verified package digest without the sha256: prefix.
        if (
            has_lock
            and result.get("exception_info")
            and result.get("reward_valid") is False
            and result.get("verifier_result") is None
            and result["task_checksum"] == recorded.removeprefix("sha256:")
        ):
            return
        if result["task_checksum"] != dirhash(task, "sha256"):
            raise ValueError(f"Task checksum mismatch for {name}")
    elif not has_lock and (
        not result.get("exception_info") or result.get("reward_valid") is True
    ):
        raise ValueError(f"Missing task digest and checksum for {name}")


def check_answer_transfer(trial: Path) -> None:
    """A failed best-effort export can leave either a missing or a partial answer."""
    manifest = trial / "artifacts/manifest.json"
    if not manifest.exists():
        return  # Older exports do not always include a manifest.
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list):
        raise TypeError("Invalid artifact manifest")
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("Invalid artifact entry")
        if entry.get("service") not in (None, "main"):
            continue
        if not isinstance(entry["source"], str):
            raise TypeError("Invalid artifact source")
        if entry["source"].rstrip("/") not in (
            "/logs/artifacts",
            "/logs/artifacts/answer.txt",
        ):
            continue
        if entry["status"] == "failed":
            raise ValueError("Answer transfer failed")


def read_score(trial, result):
    failure = result.get("exception_info")
    if failure and result.get("reward_valid") is not True:
        return {"status": "error", "reason": failure["exception_type"]}
    try:
        check_answer_transfer(trial)
        score = json.loads((trial / "verifier/score.json").read_text())
        reward = result["verifier_result"]["rewards"]["reward"]
        if (
            result.get("reward_valid") is False
            or type(reward) not in (float, int)
            or type(score["score"]) not in (float, int)
            or not 0 <= reward <= 1
            or score["score"] != reward
            or score["status"] not in SCORED
            or (score["status"] != "ok" and reward != 0)
        ):
            raise ValueError("inconsistent reward")
        if failure:
            score["exception_type"] = failure["exception_type"]
        return score
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "error", "reason": str(exc)}


def summarize(items, arms):
    rows = [items[idx] for idx in sorted(items)]
    summaries = {}
    comparisons = {}
    for arm in ["none", *sorted(arms - {"none"})]:
        observations = [row.setdefault(arm, {"status": "missing"}) for row in rows]
        scores = [v["score"] for v in observations if v["status"] in SCORED]
        summaries[arm] = {
            "counts": dict(Counter(v["status"] for v in observations)),
            "mean": fmean(scores) if scores else None,
        }
        if arm == "none":
            continue
        pairs = [
            (row[arm], row["none"])
            for row in rows
            if row[arm]["status"] in SCORED and row["none"]["status"] in SCORED
        ]
        deltas = [value["score"] - base["score"] for value, base in pairs]
        comparisons[arm] = {
            "pairs": len(pairs),
            "excluded": len(rows) - len(pairs),
            "mean_delta": fmean(deltas) if pairs else None,
            "wins": sum(d > 0 for d in deltas),
            "ties": deltas.count(0),
            "losses": sum(d < 0 for d in deltas),
        }

    return {"rows": rows, "arms": summaries, "comparisons": comparisons}


def compare(tasks: Path, job: Path):
    expected = {}
    for path in sorted(tasks.glob("*/task.toml")):
        config = tomllib.loads(path.read_text())
        name = config["task"]["name"]
        if name in expected:
            raise ValueError(f"Duplicate task: {name}")
        expected[name] = path.parent, config["metadata"]
    if not expected or not job.is_dir():
        raise ValueError("Expected a dataset and one Harbor job directory")
    results = {}
    for path in job.glob("*/result.json"):
        result = json.loads(path.read_text())
        name = result["task_name"]
        if name in results:
            raise ValueError(f"Duplicate trial: {name}")
        if name not in expected:
            raise ValueError(f"Unexpected task: {name}")
        check_trial(expected[name][0], path.parent, result)
        results[name] = read_score(path.parent, result)

    groups = defaultdict(dict)
    arms = defaultdict(set)
    protocols = {}
    for name, (_, meta) in expected.items():
        idx, subset, arm = meta["test_idx"], meta["subset"], meta["arm"]
        scoring = meta.get("scoring", "unspecified")
        if protocols.setdefault(subset, scoring) != scoring:
            raise ValueError(f"Mixed scoring protocols for {subset}")
        steps = meta.get("shared_checkpoints", [meta.get("checkpoint")])
        if "shared_checkpoints" in meta and (
            arm != "none" or not steps or steps[0] != meta.get("checkpoint")
        ):
            raise ValueError(f"Invalid shared baseline: {name}")
        for step in steps:
            key = subset if step is None else f"{subset}@{step}"
            row = groups[key].setdefault(idx, {"test_idx": idx})
            if arm in row:
                raise ValueError(f"Duplicate arm: {name}")
            arms[key].add(arm)
            row[arm] = results.get(name, {"status": "missing"})
            if len(steps) > 1:
                row["baseline_task"] = name
    return {
        key: {"scoring": protocols[key.split("@")[0]], **summarize(items, arms[key])}
        for key, items in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.tasks, args.job), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
