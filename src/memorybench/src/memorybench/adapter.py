"""Materialize one immutable task per question, checkpoint and memory condition."""

import json
import re
import shutil
import tempfile
import tomllib
from pathlib import Path

from .data import COUNTS, REVISION, load
from .oracle import oracle, uses_judge
from .replay import ARMS, Replay, validate_backends

PACKAGE = Path(__file__).parent
DEFAULT_SUBSETS = ("LexEval-QA", "LexEval-Summarization", "Locomo-0")
JUDGE_ENV = """
[verifier.env]
EVALUATE_MODEL = "${EVALUATE_MODEL}"
EVALUATE_BASE_URL = "${EVALUATE_BASE_URL}"
EVALUATE_API_KEY = "${EVALUATE_API_KEY}"
"""


def task_prefix(subset):
    return "memorybench-" + subset.lower().replace("&", "-and-") + "-"


def check_target(path, overwrite):
    if path.is_symlink():
        raise FileExistsError(path)
    if not path.exists():
        return
    config = path / "task.toml"
    if not overwrite or not config.is_file() or config.is_symlink():
        raise FileExistsError(path)
    if (
        tomllib.loads(config.read_text()).get("task", {}).get("name")
        != "thuir/" + path.name
    ):
        raise FileExistsError(path)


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
        checkpoints=None,
        backend_config=None,
        factories=None,
        judge_lexeval=False,
        share_baseline=False,
    ):
        self.output_dir = output_dir
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = set(task_ids or [])
        self.subsets = tuple(dict.fromkeys(subsets or DEFAULT_SUBSETS))
        self.arms = tuple(dict.fromkeys(arms))
        self.data_dir = data_dir
        self.max_sessions = max_sessions
        self.checkpoints = tuple(dict.fromkeys(checkpoints or [None]))
        self.backend_config = backend_config
        self.factories = factories or {}
        self.judge_lexeval = judge_lexeval
        self.share_baseline = share_baseline

    def plan(self):
        if self.share_baseline and (
            len(self.checkpoints) < 2
            or "none" not in self.arms
            or self.task_ids
            or self.limit is not None
        ):
            raise ValueError(
                "--share-baseline requires multiple checkpoints, the none arm "
                "and no task ID or limit filters"
            )
        if self.limit is not None and self.limit < 1:
            raise ValueError("limit must be positive")
        if self.max_sessions is not None and self.max_sessions < 0:
            raise ValueError("max-sessions must be nonnegative")
        if not self.arms or set(self.factories).intersection(ARMS):
            raise ValueError("Select an arm and do not override built-in backends")
        for arm in self.arms:
            if not re.fullmatch("[a-z][a-z0-9-]*", arm) or (
                arm not in ARMS and arm not in self.factories
            ):
                raise ValueError(f"Invalid backend name: {arm}")
        # Validate every selected path before indexing, contacting services or writing.
        planned = []
        found = set()
        for subset in self.subsets:
            if subset not in COUNTS:
                raise ValueError(f"Unknown subset: {subset}")
            prefix = task_prefix(subset)
            if self.task_ids and not any(t.startswith(prefix) for t in self.task_ids):
                continue
            train, test, corpus = load(subset, self.data_dir)
            for step in self.checkpoints:
                if step is not None and not 0 <= step <= len(train):
                    raise ValueError(
                        f"Checkpoint {step} outside 0..{len(train)} for {subset}"
                    )
                tag = "" if step is None else f"at-{step}-"
                tasks = []
                for row in test:
                    for arm in self.arms:
                        name = f"{prefix}{tag}{row['test_idx']}-{arm}"
                        if (
                            self.share_baseline
                            and arm == "none"
                            and step != self.checkpoints[0]
                        ):
                            continue
                        if self.task_ids and name not in self.task_ids:
                            continue
                        found.add(name)
                        if self.limit and len(found) > self.limit:
                            continue
                        if arm == "mem0" and subset.startswith("DialSim-"):
                            raise ValueError(
                                f"{subset} lacks dialog_mem0 in snapshot {REVISION}"
                            )
                        check_target(self.output_dir / name, self.overwrite)
                        tasks.append((name, row, arm))
                if tasks:
                    planned.append((subset, step, train, corpus, tasks))
            if not self.task_ids and self.limit and len(found) >= self.limit:
                break
        if missing := self.task_ids - found:
            raise ValueError(f"Unknown task IDs: {sorted(missing)}")
        self._check_baseline_overlap(planned)
        selected = {arm for *_, tasks in planned for _, _, arm in tasks}
        validate_backends(selected, self.backend_config, self.factories)
        return planned

    def _check_baseline_overlap(self, planned):
        """A retained task can supply a baseline outside its named checkpoint."""
        replaced = set()
        coverage = set()
        for subset, step, _, _, tasks in planned:
            for name, row, arm in tasks:
                if arm == "none" and step is not None:
                    replaced.add(name)
                    for count in self.checkpoints if self.share_baseline else (step,):
                        coverage.add((subset, row["test_idx"], count))
        if not coverage:
            return
        for task in self.output_dir.glob("memorybench-*-at-*-none"):
            if task.name in replaced:
                continue
            config = task / "task.toml"
            if task.is_symlink() or config.is_symlink() or not config.is_file():
                raise FileExistsError(f"Cannot verify retained baseline {task.name}")
            meta = tomllib.loads(config.read_text())["metadata"]
            if meta["arm"] != "none":
                continue
            for step in meta.get("shared_checkpoints", [meta.get("checkpoint")]):
                if (meta["subset"], meta["test_idx"], step) in coverage:
                    raise FileExistsError(
                        f"Conflicting baseline {task.name}. Use a fresh output directory."
                    )

    def run(self):
        planned = self.plan()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=self.output_dir, prefix=".replay-"
        ) as temp:
            stage = Path(temp)
            for subset, step, train, corpus, tasks in planned:
                replay = Replay(
                    train,
                    corpus,
                    train_limit=step,
                    backend_config=self.backend_config,
                    factories=self.factories,
                )
                for name, row, arm in tasks:
                    self.render(
                        stage / name, subset, row, arm, replay, step, len(train)
                    )
            # A failed backend or scorer setup must leave existing tasks untouched.
            for task in sorted(stage.iterdir()):
                target = self.output_dir / task.name
                check_target(target, self.overwrite)
                if target.exists():
                    shutil.rmtree(target)
                task.rename(target)

    def render(self, target, subset, row, arm, replay, step, train_size):
        # Upstream retrieves with the user turn only. Preserve the system
        # instruction in Harbor's single text field and pass both turns to the judge.
        original = row["input_prompt"]
        question = original[-1]["content"] if isinstance(original, list) else original
        prompt, meta = replay.prompt(question, row["lang"], arm, self.max_sessions)
        if isinstance(original, list):
            prompt = f"System:\n{original[0]['content']}\n\nUser:\n{prompt}"
        judge = uses_judge(subset, judge_lexeval=self.judge_lexeval)
        meta.update(
            task_id=target.name,
            subset=subset,
            idx=row["test_idx"],
            arm=arm,
            revision=REVISION,
            chars=len(prompt),
            training_dialogs=0
            if arm == "none"
            else train_size
            if step is None
            else step,
            checkpoint="" if step is None else f"checkpoint = {step}",
            scoring="llm-as-judge" if judge else "native",
        )
        for key in (
            "retrieved",
            "truncated",
            "backend_model",
            "snapshot_id",
            "namespace",
        ):
            meta[key] = json.dumps(meta[key], ensure_ascii=False, allow_nan=False)
        shutil.copytree(PACKAGE / "task-template", target)
        instruction = target / "instruction.md"
        instruction.write_text(instruction.read_text().format(prompt=prompt))
        config = target / "task.toml"
        if self.share_baseline and arm == "none":
            meta["checkpoint"] += (
                f"\nshared_checkpoints = {json.dumps(self.checkpoints)}"
            )
        text = config.read_text().format(**meta)
        if judge:
            shutil.copyfile(PACKAGE / "Dockerfile.judge", target / "tests/Dockerfile")
            text += JUDGE_ENV
        tomllib.loads(text)
        config.write_text(text)
        info = row["info"]
        answer = oracle(info, subset)
        if answer is None:
            shutil.rmtree(target / "solution")
        else:
            (target / "solution/answer.txt").write_text(answer)
        reference = (
            {"judge_subset": subset, "input_prompt": row["input_prompt"], "info": info}
            if judge
            else info
        )
        (target / "tests/reference.json").write_text(json.dumps(reference))
        for file in ("score.py", "LICENSE-THUIR"):
            shutil.copyfile(PACKAGE / file, target / "tests" / file)
