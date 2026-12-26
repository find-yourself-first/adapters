"""Compare one Harbor job with its expected tasks at each replay checkpoint."""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

SCORED = {"ok", "invalid", "nop"}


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
            or score["status"] not in SCORED
            or (score["status"] != "ok" and reward != 0)
        ):
            raise ValueError("inconsistent reward")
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

    # Keep the original non-blank BM25 summary for existing consumers.
    legacy = [
        row["bm25"]["score"] - row["none"]["score"]
        for row in rows
        if "bm25" in row
        and row["bm25"]["status"] in {"ok", "invalid"}
        and row["none"]["status"] in {"ok", "invalid"}
    ]
    return {
        "rows": rows,
        "arms": summaries,
        "comparisons": comparisons,
        "pairs": len(legacy),
        "mean_delta": fmean(legacy) if legacy else None,
    }


def compare(tasks: Path, job: Path):
    expected = {}
    for path in sorted(tasks.glob("*/task.toml")):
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
    arms = defaultdict(set)
    for name, meta in expected.items():
        idx = meta["test_idx"]
        key = meta["subset"]
        if "checkpoint" in meta:
            key += f"@{meta['checkpoint']}"
        row = groups[key].setdefault(idx, {"test_idx": idx})
        arm = meta["arm"]
        if arm in row:
            raise ValueError(f"Duplicate arm: {name}")
        arms[key].add(arm)
        row[arm] = results.get(name, {"status": "missing"})
    return {key: summarize(items, arms[key]) for key, items in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.tasks, args.job), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
