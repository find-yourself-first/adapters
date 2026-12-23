# MemoryBench on Harbor

## Overview

This adapter replays feedback from the ordinary [THUIR/MemoryBench snapshot](https://huggingface.co/datasets/THUIR/MemoryBench/tree/3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d) in single-dataset, off-policy mode. Each held-out question appears twice, once without training memory and once with BM25 message retrieval.

| Subset | Training dialogues | Held out | Harbor tasks | Metric |
| --- | ---: | ---: | ---: | --- |
| LexEval-QA | 200 | 50 | 100 | Chinese ROUGE-L F1 |
| LexEval-Summarization | 200 | 50 | 100 | Chinese ROUGE-L F1 |
| Locomo-0 | 20 | 5 | 10 | English category-specific F1 or abstention |

The 105 questions yield 210 tasks. Other configurations, online feedback, mixed datasets and model training are out of scope.

## What is MemoryBench?

[MemoryBench](https://github.com/THUIR/MemoryBench/tree/0b34dc1b39ca23236f381df03de7fe20f77f8c15) measures how previous user interactions affect answers to new questions. These subsets cover Chinese legal questions and summaries and English questions about a long conversation.

## Adapter Features

- Checks SHA-256 digests, split counts and disjoint IDs. Shuffles training dialogues with seed 42 and builds one in-memory Whoosh index per subset. As in THUIR, each training dialogue and each Locomo corpus turn is committed separately. Combining commits can change the order and membership of the top five hits. Test queries only read that index.
- Uses the upstream BM25-M message format, OrGroup query and top five hits. Locomo uses `dialog_bm25` and indexes dated turns from the matching corpus. Its baseline keeps the original conversation context.
- Logs the subset, arm, source ID, data revision, retrieval IDs, seed, prompt length, session count and truncation flag in each task. The agent writes plain UTF-8 to `/logs/artifacts/answer.txt`. Harbor transfers artifacts to a fresh verifier container. The build context contains only a Dockerfile.
- Scores Chinese text with jieba and rouge. Locomo uses stemmed token overlap, comma-separated multi-answer matching, the first semicolon-delimited target for category 3, and the original category 5 choice and abstention rules. Oracle writes the reference or corresponding choice.

## Generated Task Structure

```text
datasets/memorybench/memorybench-lexeval-qa-128-bm25/
├── task.toml
├── instruction.md
├── environment/Dockerfile
├── solution/{solve.sh,answer.txt}
└── tests/{test.sh,score.py,reference.json,LICENSE-THUIR}
```

## Run Evaluation / Harness

Registry use (`harbor run -d thuir/memorybench`) requires future publication. Generate local tasks first. From the repository root run one agent per job.

```bash
harbor run -c src/memorybench/run_memorybench.yaml --job-name memorybench-oracle
harbor run -p datasets/memorybench -a nop -n 3 --job-name memorybench-nop
cd src/memorybench
uv run --locked memorybench-report ../../datasets/memorybench ../../jobs/memorybench-oracle
```

For a model comparison, use a single job over both arms with the same dated model, agent version, prompt wrapper, generation limits, temperature and timeout. Keep the Harbor config with each run. The report joins by subset and original ID, lists arm scores and computes the mean paired difference (BM25 minus baseline). An answered zero counts. Missing or blank answers receive zero with status `nop`. Technical failures and absent trials appear as `error` and `missing`. Only two `ok` results form a pair. Duplicate trials are rejected.

## Usage: Create Task Directories

```bash
cd src/memorybench
uv sync --locked
uv run --locked memorybench --output-dir ../../datasets/memorybench
uv run --locked memorybench --output-dir ../../datasets/qa --subsets LexEval-QA --limit 2
```

Use `--data-dir` for an offline snapshot containing the seven paths listed in `src/memorybench/SHA256SUMS`. Otherwise the CLI downloads those files from Hugging Face at the pinned revision. `--arms none bm25` is the default. Select exact directory names with `--task-ids`. Limits count tasks in source order. Use a fresh directory per experiment. `--overwrite` replaces selected task directories only.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
| --- | --- | --- | ---: | --- | --- | --- |
| Pending | Pending | ROUGE-L / F1 | 0 | 105 questions × 2 arms | Unmeasured | Unmeasured |

Formal model parity is pending coordination. No paid runs, registry entry or parity results exist yet. The following offline check compares the same answers against the original scorer and the adapter for every held-out ID, with absolute tolerance 1e-6. The replay tests also compare ordered retrieval IDs and complete generated instructions against digests from the original BM25 agent with a prompt echo and the same output-file instruction. Run from the adapter directory with the pinned data root in `MEMORYBENCH_DATA`.

```bash
git clone https://github.com/THUIR/MemoryBench.git ../../tmp/thuir-source
git -C ../../tmp/thuir-source checkout 0b34dc1b39ca23236f381df03de7fe20f77f8c15
PYTHONPATH="$PWD/src:$PWD/../../tmp/thuir-source" MEMORYBENCH_DATA="$MEMORYBENCH_DATA" uv run --locked pytest -q tests/test_native.py tests/test_replay.py
```

## Notes & Caveats

The original LLM harness probes the model for Locomo context capacity. Offline generation keeps all sessions by default. Set `--max-sessions N` to reproduce a known baseline prefix budget. The adapter adds one output-file instruction. Match it on the original side for any model experiment.

ROUGE 1.0.1 reconstructs long common subsequences recursively. Both the verifier and the native comparison allow 20,000 Python frames so long legal answers can be scored. A default recursion limit may make upstream return zero after catching RecursionError. Perfect lexical overlap normally yields 0.999999995 due to the library epsilon. Rewards retain that value. Oracle and NOP are controls and cannot establish a memory benefit.

The upstream repository and dataset card specify MIT. The adapted code retains the upstream license. Check source dataset terms before redistribution. Generated tasks include private evaluation material and should stay outside the adapter package.

## Installation / Prerequisites

Use Python 3.12, uv, Docker with Compose v2 and Buildx, and Harbor 0.31.0 (`uv tool install harbor==0.31.0`). The verifier requires Harbor's separate environment and artifact transfer support. Image builds need registry and PyPI access. Task execution uses no network.

## Troubleshooting

Check Docker connectivity and Compose before running. Inspect the trial exception and verifier logs if a score is missing. On digest mismatch, restore the exact pinned files. Run `uv run --locked pytest -q` for local tests. Native checks require the extra checkout and snapshot described above.

## Citation

```bibtex
@inproceedings{ai2026memorybench,
  title = {MemoryBench: A Benchmark for Memory and Continual Learning in {LLM} Systems},
  author = {Qingyao Ai and Yichen Tang and Changyue Wang and Jianming Long and Weihang Su and Yiqun Liu},
  booktitle = {Forty-third International Conference on Machine Learning},
  year = {2026},
  url = {https://openreview.net/forum?id=If4X4W2HWx}
}
```

## Authors & Contributions

Original benchmark by Qingyao Ai and coauthors at THUIR. Adapter contributions and issue reports are welcome in [harbor-index/adapters](https://github.com/harbor-index/adapters).
