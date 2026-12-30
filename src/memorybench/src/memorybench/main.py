import argparse
from pathlib import Path

from .adapter import MemoryBenchAdapter
from .data import COUNTS
from .replay import ARMS

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "memorybench"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated tasks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Generate only the first N tasks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tasks",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
        help="Only generate these task IDs",
    )
    parser.add_argument(
        "--data-dir", type=Path, help="Local root of the pinned snapshot"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--subsets", choices=list(COUNTS), nargs="+")
    selection.add_argument(
        "--all-subsets",
        dest="subsets",
        action="store_const",
        const=tuple(COUNTS),
        help="All 28 standard subsets, including LLM-judged tasks",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        help="Training-dialog counts after seeded shuffle, e.g. 0 10 20",
    )
    parser.add_argument(
        "--backend-config",
        type=Path,
        help="JSON service configuration for embeddings or Mem0",
    )
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=["none", "bm25"])
    parser.add_argument(
        "--max-sessions",
        type=int,
        help="Conversation baseline context budget in sessions",
    )
    parser.add_argument(
        "--judge-lexeval",
        action="store_true",
        help="Use the pinned LLM judge for LexEval instead of ROUGE-L (may incur fees)",
    )
    parser.add_argument(
        "--share-baseline",
        action="store_true",
        help="Run the no-memory baseline once and reuse it across complete checkpoints",
    )
    args = parser.parse_args()

    MemoryBenchAdapter(**vars(args)).run()


if __name__ == "__main__":
    main()
