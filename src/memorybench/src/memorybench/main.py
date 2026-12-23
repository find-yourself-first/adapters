import argparse
from pathlib import Path

from .adapter import MemoryBenchAdapter
from .data import COUNTS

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
    parser.add_argument("--subsets", choices=list(COUNTS), nargs="+")
    parser.add_argument(
        "--arms", choices=["none", "bm25"], nargs="+", default=["none", "bm25"]
    )
    parser.add_argument(
        "--max-sessions", type=int, help="Locomo baseline context budget"
    )
    args = parser.parse_args()

    MemoryBenchAdapter(**vars(args)).run()


if __name__ == "__main__":
    main()
