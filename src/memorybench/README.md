# MemoryBench on Harbor

## Overview

This adapter replays feedback from the ordinary [THUIR/MemoryBench snapshot](https://huggingface.co/datasets/THUIR/MemoryBench/tree/3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d) in single-dataset, off-policy mode. By default each held-out question appears twice, once without training memory and once with BM25 message retrieval.

| Subset | Training dialogues | Held out | Harbor tasks | Metric |
| --- | ---: | ---: | ---: | --- |
| LexEval-QA | 200 | 50 | 100 | Chinese ROUGE-L F1 |
| LexEval-Summarization | 200 | 50 | 100 | Chinese ROUGE-L F1 |
| Locomo-0 | 20 | 5 | 10 | English category-specific F1 or abstention |

The default selection retains the original 105 questions and 210 tasks. Use `--all-subsets` to opt into all 28 subsets (819 questions, 1,638 tasks with the two default arms). Each subset has independent training data. The expansion covers all three domains and all four input/output length combinations. It does not pool training examples across subsets.

| Domain | Subsets | Held out | Families |
| --- | ---: | ---: | --- |
| Legal | 5 | 241 | LexEval, JuDGE, WritingBench |
| Academic & Knowledge | 6 | 244 | HelloBench, IdeaBench, JRE-L, LimitGen, WritingBench |
| Open-Domain | 17 | 334 | LoCoMo, DialSim, NFCats, HelloBench, WritingBench, WritingPrompts |

**Default scoring.** LexEval (3 subsets) and LoCoMo (10) use native metrics for 200 questions. The remaining 15 subsets use the [upstream LLM judge branch](https://github.com/THUIR/MemoryBench/tree/29e1012f165e7e8bb42bc4c6d97a9f799db2011d) for 619 questions. These scores use a different evaluation protocol from main-branch composite metrics. Report them separately. The adapter provides reference solutions where available (451 questions). HelloBench, WritingBench, NFCats and IdeaBench supply rubrics, source material or prompts without an oracle answer (368 questions). Use an answering agent on those tasks. A reference answer does not guarantee a perfect judge score.

## What is MemoryBench?

[MemoryBench](https://github.com/THUIR/MemoryBench/tree/0b34dc1b39ca23236f381df03de7fe20f77f8c15) measures how previous user interactions affect answers to new questions. A fixed held-out question is paired across conditions to measure whether retrieving prior feedback helps or hurts the answer. The agent receives a frozen prompt. It cannot change the index during testing.

## Adapter Features

- Checks SHA-256 digests, split counts and disjoint IDs. Shuffles training dialogues with seed 42 and builds one in-memory Whoosh index per subset. As in THUIR, each training dialogue and each Locomo corpus turn is committed separately. Combining commits can change the order and membership of the top five hits. Test queries only read that index.
- Uses the upstream BM25-M message format, OrGroup query and top five hits. Locomo uses `dialog_bm25` and indexes dated turns from the matching corpus. Its baseline keeps the original conversation context.
- Logs the subset, arm, source ID, data revision, retrieval IDs, seed, prompt length, session count and truncation flag in each task. The agent writes plain UTF-8 to `/logs/artifacts/answer.txt`. Harbor transfers artifacts to a fresh verifier container. The agent build context contains only the native Dockerfile. For judged tasks Harbor builds a separate verifier from `tests/Dockerfile`. Only this image includes the pinned judge code, rubrics and bundled tests. Keep verifier images private because they contain references.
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

For a model comparison, use a single job over both arms with the same dated model, agent version, prompt wrapper, generation limits, temperature and timeout. Keep the Harbor config with each run. For a backend-only job the baseline is marked missing and the paired delta is undefined. The report groups by subset and optional checkpoint, then joins by the original question ID. Each backend in `comparisons` is paired with `none`. Positive mean deltas favor that backend. Counts include wins, ties, losses and exclusions. Missing or blank answer files (`nop`) and malformed files (`invalid`) score zero. When Harbor marks a reward valid, keep it even for a timeout, context overflow or non-zero agent exit. The row records the exception type. An exception without an explicit valid reward, a verifier failure, an inconsistent score or a missing trial is excluded and counted. A failed main-service answer export in `artifacts/manifest.json` invalidates even a partial answer. An empty directory is a valid blank answer. Older jobs without a manifest cannot distinguish transfer loss from a missing answer. Use `comparisons.bm25.pairs` and `comparisons.bm25.mean_delta` in place of the removed top-level fields that excluded blank responses. Each group reports its scoring protocol. Mixing protocols within a subset is rejected. Duplicate trials are rejected. Use a separate job for each repeat.

For optional LexEval judging, generate a separate dataset with `--judge-lexeval`, for example `uv run --locked memorybench --subsets LexEval-QA --judge-lexeval --output-dir ../../datasets/lexeval-judge`. This selects the pinned judge's rubric and normalized score (rating divided by 10) for all selected LexEval tasks, including the subset named LexEval-Judge. The flag leaves LoCoMo and other families unchanged. The default uses native ROUGE-L for all three LexEval subsets. Use distinct output directories even though the task names match.

LLM-judged tasks need build-time access to GitHub (codeload and raw content) and PyPI. The Dockerfile verifies the pinned judge source tree and NLTK tokenizer checksums. Set `EVALUATE_API_KEY`, `EVALUATE_BASE_URL` and `EVALUATE_MODEL` for Harbor. Only the separate verifier receives these variables. Use an OpenAI-compatible judge supporting structured JSON and chat template options. Pin and record its version with your job. Verifier calls can incur charges. The judge sees the question, response and annotations. The agent runs without network access after setup. Native tasks require no judge credentials.

Keep the generated task directory with the job. Before pairing, the report checks the task package digest in each trial's `lock.json` and the legacy `task_checksum` in `result.json` when present. Every recorded digest must match. For unscored Harbor Server failure placeholders only, accept the verified lock digest without its prefix in place of a legacy directory checksum. A scored trial needs at least one of these identifiers. If a mismatch occurs, use the original unmodified task directory or rerun the job. Reusing a name after changing the context budget, retrieval snapshot or grader does not preserve task identity.

### Invalid answers and judge failures

The following validation rules tighten error handling relative to the pinned upstream judge. Use the same rules on both sides of a parity comparison.

- HelloBench requires one score per checklist ID, with no duplicates, a string reason and a numeric score from the upstream scale. NFCats accepts a single integer from 1 through 5, optionally preceded by `###Score of the answer:`. An invalid judge reply is retried up to three total attempts. Exhaustion fails the verifier without a reward.
- LimitGen-Syn expects a JSON object, optionally in a fenced JSON block, with a `limitations` string or list of strings. The first three entries at most are evaluated. Missing, empty or malformed limitations in a nonblank answer score zero as `invalid` and remain in the comparison. No judge call is made for these answers. Missing or blank answers retain the common `nop` behavior.

## Usage: Create Task Directories

```bash
cd src/memorybench
uv sync --locked
uv run --locked memorybench --output-dir ../../datasets/memorybench
uv run --locked memorybench --output-dir ../../datasets/qa --subsets LexEval-QA --limit 2
```

Use `--data-dir` for an offline snapshot containing the selected paths listed in `src/memorybench/SHA256SUMS`. Otherwise the CLI downloads those files from Hugging Face at the pinned revision. `--arms none bm25` is the default. Select exact directory names with `--task-ids`. Limits count tasks in source order. Use a fresh directory per experiment. `--overwrite` replaces selected task directories only.

### Additional subsets and memory backends

Run from this adapter directory. Quote names containing `&`. Limits count individual tasks, so use complete question groups when comparing arms. Task IDs replace `&` with `-and-`.

```bash
uv run --locked memorybench --all-subsets --arms none bm25 --output-dir ../../datasets/standard
uv run --locked memorybench --subsets Locomo-0 Locomo-1 --arms none bm25 bm25-dialog --checkpoints 0 10 20 --output-dir ../../datasets/steps
uv run --locked memorybench --subsets LexEval-QA --arms none embedder-message embedder-dialog mem0 --backend-config backend.example.json --output-dir ../../datasets/services
```

| Arm | Generation behavior |
| --- | --- |
| `none` | No training feedback. Corpus tasks keep the conversation (optional session cap). |
| `bm25`, `bm25-dialog` | Whoosh BM25 over messages or dialogue queries. |
| `embedder-message`, `embedder-dialog` | OpenAI-compatible `/embeddings` with float32 squared L2 search over messages or dialogue queries. |
| `mem0` | Synchronous self-hosted Mem0 REST server using `/memories` and `/search`. Excludes DialSim because its three splits lack `dialog_mem0` in this snapshot. |

The last three arms send training data, corpus turns and questions to the configured services during generation. Use only approved endpoints. The example URLs are local. Optional environment variables are `MEMORYBENCH_EMBEDDING_API_KEY` (Bearer) and `MEMORYBENCH_MEM0_API_KEY` (X-API-Key). Keep credentials out of config files. Mem0's model field records the server configuration for provenance. Configure the actual models on the server. Each subset/checkpoint gets a new Mem0 user ID, recorded in `metadata.namespace`. Data remains on the service until cleared by its operator. Rebuilding snapshots repeats ingestion and can be expensive even with `--limit 1`. The adapter stores only retrieved evidence in prompts, with ordered IDs and a SHA-256 of the rendered context in task metadata. Preserve generated tasks to reproduce nondeterministic backends.

For a Python extension pass `factories={"my-backend": factory}` and include `"my-backend"` in `arms` when constructing `MemoryBenchAdapter`. Each factory receives independent deep copies of the shuffled training prefix and corpus and returns an object with a `model` label and a read-only `retrieve(question, k)` method returning up to k ordered (ID, text) pairs. Built-in names are reserved.

For feedback experiments include `--arms none bm25 bm25-dialog`. In the [reviewer's audit](https://github.com/harbor-index/adapters/pull/148#pullrequestreview-6552641267), only 1 of 525 message hits contained feedback, while dialogue retrieval supplied feedback on 101 of 105 questions. The two original arms remain the default for reproducibility.

### Checkpoints

`--checkpoints` specifies absolute dialogue counts, bounded by the training split of every selected subset. Each checkpoint rebuilds from a prefix of the same seed-42 shuffle. Zero retains any required source corpus. Each prefix uses the same test questions and independent state. The report keys are `subset@count`. Compare the paired delta across checkpoints to track effects of accumulating feedback. For generative backends this measures independent rebuilds rather than one evolving service instance. Online learning, user simulation and retention tests remain future work.

By default each checkpoint runs its own baseline. Add `--share-baseline` to the multi-checkpoint command above to run each identical no-memory question only at the first listed step (70 tasks instead of 90). The report reuses that trial across the declared steps and records its name in `baseline_task`. A missing or failed baseline affects each paired comparison. These are correlated observations, not independent repeats. This option requires the none arm and at least two checkpoints. It cannot be combined with `--limit` or `--task-ids`. Use a fresh output directory.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
| --- | --- | --- | ---: | --- | --- | --- |
| Pending | Pending | ROUGE-L / F1 | 0 | 105 questions × 2 arms | Unmeasured | Unmeasured |

Formal model parity is pending coordination. The proposed protocol uses three runs per side per arm with identical question IDs and generation settings. Report mean and sample SEM across runs for each subset, arm, checkpoint and metric, plus paired deltas and exclusions. Do not use a pooled Harbor job mean. Confirm the primary LexEval metric with maintainers before running. If judging, pin the same judge model snapshot, rubric revision and settings on both sides and report its scores separately. No paid runs, registry entry or parity results exist yet. The following offline check compares the same answers against the original scorer and the adapter for the 13 native-scored subsets, with absolute tolerance 1e-6. The replay tests also compare ordered retrieval IDs and complete generated instructions against digests from the original BM25 agent with a prompt echo and the same output-file instruction. These frozen digests cover the original three subsets. Run from the adapter directory with the full pinned data root in `MEMORYBENCH_DATA`.

```bash
git clone https://github.com/THUIR/MemoryBench.git ../../tmp/thuir-source
git -C ../../tmp/thuir-source checkout 0b34dc1b39ca23236f381df03de7fe20f77f8c15
PYTHONPATH="$PWD/src:$PWD/../../tmp/thuir-source" MEMORYBENCH_DATA="$MEMORYBENCH_DATA" uv run --locked pytest -q tests/test_native.py tests/test_replay.py
```

## Notes & Caveats

The original LLM harness probes the model for Locomo context capacity. Offline generation keeps all sessions by default. Set `--max-sessions N` to reproduce a known baseline prefix budget. For the proposed initial parity run use all LoCoMo sessions on both sides and a model with sufficient context. If the prompt does not fit, agree on a shared prefix budget before running. Aggregate the per-question results from upstream `evaluate_details.json`. The pinned upstream summary can drop NumPy-valued category 1 scores. JuDGE and LimitGen-Syn use separate system and user turns. Retrieval uses only the user question. Harbor renders both roles in one instruction and the judge receives the original message list. Match this formatting on the original side. The adapter adds one output-file instruction. Match it on the original side for any model experiment.

LoCoMo's full-history baseline and retrieved arms expose different evidence. The [review](https://github.com/harbor-index/adapters/pull/148#pullrequestreview-6552641267) found complete evidence in 50/50 baseline prompts, 24/50 dialogue prompts and 3/50 message prompts, and identified some train/test content overlap upstream. Interpret differences as effects of the whole context policy.

### DialSim baseline history

`--max-sessions N` keeps the first N sessions in the no-memory prompt. A uniform ten-session cap retains only 0.4–1.3% of the sessions and can make retrieval look more effective by removing evidence from the baseline. The [follow-up review](https://github.com/harbor-index/adapters/pull/148#pullrequestreview-6567510551) matched the following session counts to all 17 published baseline prompts per subset for each model.

| Subset | Qwen3-8B and Qwen3-32B | Mistral-Small-3.2-24B | DeepSeek-V4-Flash (full history) |
| --- | ---: | ---: | ---: |
| `DialSim-friends` | 93 | 317 | 787 |
| `DialSim-bigbang` | 76 | 267 | 805 |
| `DialSim-theoffice` | 262 | 960 | 2,347 |

Generate each subset separately when the cap differs. For example, run these commands from the adapter directory to reproduce the Qwen3 baselines.

```bash
uv run --locked memorybench --subsets DialSim-friends --arms none --max-sessions 93 --output-dir ../../datasets/dialsim-qwen3
uv run --locked memorybench --subsets DialSim-bigbang --arms none --max-sessions 76 --output-dir ../../datasets/dialsim-qwen3
uv run --locked memorybench --subsets DialSim-theoffice --arms none --max-sessions 262 --output-dir ../../datasets/dialsim-qwen3
```

Omit `--max-sessions` for full history. For a different model, check its context budget on every question, match the session prefix on both sides and record `metadata.sessions` and `metadata.truncated`. Keep capped runs separate from LoCoMo.

### LexEval-QA scoring

ROUGE 1.0.1 reconstructs long common subsequences recursively. At Python's default recursion limit, upstream can catch a `RecursionError` and return zero. The [reviewer](https://github.com/harbor-index/adapters/pull/148#pullrequestreview-6552641267) reproduced this on 96 of 400 [published answers](https://huggingface.co/datasets/THUIR/MemoryBench-Results). The table shows the mean ROUGE-L difference (BM25 minus no memory) across 50 questions per model, before and after rescoring the same answers. The published runs pooled memory across the Legal domain.

| Answering model | Published delta | Delta at 20,000 frames |
| --- | ---: | ---: |
| Qwen3-8B | +0.037 | +0.007 |
| Qwen3-32B | +0.036 | +0.009 |
| Mistral-Small-3.2-24B | +0.026 | +0.015 |
| DeepSeek-V4-Flash | +0.027 | −0.004 |

The estimated gain shrank for all four models and changed sign only for DeepSeek-V4-Flash. These figures describe the reviewer's reanalysis. Adapter parity remains unmeasured. Both the verifier and the native comparison allow 20,000 Python frames. Use identical limits on both sides. Perfect lexical overlap normally yields 0.999999995 due to the library epsilon. Rewards retain that value. Lexical overlap and judge ratings can disagree. Oracle and NOP are controls and cannot establish a memory benefit.

The upstream repository and dataset card specify MIT. The adapted code retains the upstream license. Check source dataset terms before redistribution. Generated tasks include private evaluation material and should stay outside the adapter package.

## Installation / Prerequisites

Use Python 3.12, uv, Docker with Compose v2 and Buildx, and Harbor 0.31.0 (`uv tool install harbor==0.31.0`). The verifier requires Harbor's separate environment and artifact transfer support. Image builds need registry and PyPI access. Native grading is local. LLM grading needs access to the chosen judge endpoint.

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
