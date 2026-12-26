"""Optional comparison against an unmodified THUIR checkout on PYTHONPATH."""

import os
import sys
from pathlib import Path

import pytest

from memorybench.adapter import oracle
from memorybench.data import COUNTS, load
from memorybench.score import evaluate


@pytest.mark.skipif(
    "MEMORYBENCH_DATA" not in os.environ,
    reason="requires pinned snapshot and THUIR checkout",
)
@pytest.mark.parametrize(
    "subset", [s for s in COUNTS if s.startswith(("LexEval-", "Locomo-"))]
)
def test_native(subset):
    from src.dataset.LexEval import LexEval_Dataset
    from src.dataset.Locomo import Locomo_Dataset

    sys.setrecursionlimit(max(20000, sys.getrecursionlimit()))
    _, test, _ = load(subset, Path(os.environ["MEMORYBENCH_DATA"]))
    native, metric = (
        (Locomo_Dataset, "f1")
        if subset.startswith("Locomo-")
        else (LexEval_Dataset, "rougel")
    )
    for row in reversed(test):
        info = row["info"]
        gold = oracle(info)
        for response in (gold, "unrelated answer", gold[: max(1, len(gold) // 2)]):
            expected = native.evaluate_single(
                None, row["input_prompt"], info, response
            )[metric]
            assert abs(evaluate(info, response) - expected) <= 1e-6, row["test_idx"]
            if response == gold:
                assert abs(expected - 1) <= 1e-6, row["test_idx"]
