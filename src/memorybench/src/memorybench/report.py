"""Join a single Harbor job to the expected held-out tasks, including missing trials."""

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def read_score(trial, result):
    if failure := result.get("exception_info"):
        return {"status": "error", "reason": failure["exception_type"]}
    try:
        score = json.loads((trial / "verifier/score.json").read_text())
        reward = result["verifier_result"]["rewards"]["reward"]
        if (
            result.get("reward_valid") is False
            or not 0 <= reward <= 1
            or score["score"] != reward
            or score["status"] not in ("ok", "nop")
            or (score["status"] == "nop" and reward != 0)
        ):
            raise ValueError("inconsistent reward")
        return score
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "error", "reason": str(exc)}


def compare(tasks: Path, job: Path):
    expected = {}
    for path in tasks.glob("*/task.toml"):
        config = tomllib.loads(path.read_text())
        name = config["task"]["name"]
        if name in expected:
            raise ValueError(f"Duplicate task: {name}")
        expected[name] = config["metadata"]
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
        results[name] = read_score(path.parent, result)
    groups = defaultdict(dict)
    for name, meta in expected.items():
        idx = meta["test_idx"]
        row = groups[meta["subset"]].setdefault(idx, {"test_idx": idx})
        arm = meta["arm"]
        if arm in row:
            raise ValueError(f"Duplicate arm: {name}")
        row[arm] = results.get(name, {"status": "missing"})
    report = {}
    for subset, items in groups.items():
        rows = [items[idx] for idx in sorted(items)]
        deltas = []
        for row in rows:
            for arm in ("none", "bm25"):
                row.setdefault(arm, {"status": "missing"})
            if row["none"]["status"] == row["bm25"]["status"] == "ok":
                deltas.append(row["bm25"]["score"] - row["none"]["score"])
        report[subset] = {
            "rows": rows,
            "pairs": len(deltas),
            "mean_delta": fmean(deltas) if deltas else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.tasks, args.job), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
