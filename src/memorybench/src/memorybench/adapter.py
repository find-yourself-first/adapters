"""Materialize one immutable task per selected question and study arm."""

import json
import shutil
from pathlib import Path

from .data import COUNTS, REVISION, load
from .replay import Replay

PACKAGE = Path(__file__).parent


class MemoryBenchAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit=None,
        overwrite=False,
        task_ids=None,
        subsets=None,
        arms=("none", "bm25"),
        data_dir=None,
        max_sessions=None,
    ):
        self.output_dir = output_dir
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = set(task_ids or [])
        self.subsets = subsets or COUNTS
        self.arms = arms
        self.data_dir = data_dir
        self.max_sessions = max_sessions

    def run(self):
        if self.limit is not None and self.limit < 1:
            raise ValueError("limit must be positive")
        if self.max_sessions is not None and self.max_sessions < 0:
            raise ValueError("max-sessions must be nonnegative")
        selected = {}
        for subset in dict.fromkeys(self.subsets):
            prefix = f"memorybench-{subset.lower()}-"
            if self.task_ids and not any(t.startswith(prefix) for t in self.task_ids):
                continue
            train, test, corpus = load(subset, self.data_dir)
            replay = Replay(train, corpus)
            for row in test:
                for arm in self.arms:
                    task_id = f"{prefix}{row['test_idx']}-{arm}"
                    if not self.task_ids or task_id in self.task_ids:
                        selected[task_id] = (subset, row, arm, replay)
        if missing := self.task_ids - selected.keys():
            raise ValueError(f"Unknown task IDs: {sorted(missing)}")
        for task_id in list(selected)[: self.limit]:
            self.render(task_id, *selected[task_id])

    def render(self, task_id, subset, row, arm, replay):
        target = self.output_dir / task_id
        if target.exists() and not self.overwrite:
            raise FileExistsError(target)
        prompt, meta = replay.prompt(
            row["input_prompt"], row["lang"], arm, self.max_sessions
        )
        meta.update(
            task_id=task_id,
            subset=subset,
            idx=row["test_idx"],
            arm=arm,
            revision=REVISION,
            chars=len(prompt),
            retrieved=json.dumps(meta["retrieved"]),
            truncated=json.dumps(meta["truncated"]),
        )
        if target.exists():
            if not (target / "task.toml").is_file() or target.is_symlink():
                raise FileExistsError(target)
            shutil.rmtree(target)
        shutil.copytree(PACKAGE / "task-template", target)
        for name in ("task.toml", "instruction.md"):
            path = target / name
            path.write_text(path.read_text().format(prompt=prompt, **meta))
        info = row["info"]
        (target / "solution/answer.txt").write_text(oracle(info))
        (target / "tests/reference.json").write_text(json.dumps(info))
        for file in ("score.py", "LICENSE-THUIR"):
            shutil.copyfile(PACKAGE / file, target / "tests" / file)


def oracle(info):
    gold = info["golden_answer"]
    if info.get("category") == 5:
        return next(
            key
            for key, value in json.loads(gold).items()
            if "not mentioned" in value.lower()
            or "no information available" in value.lower()
        )
    return gold.split(";")[0].strip() if info.get("category") == 3 else gold
