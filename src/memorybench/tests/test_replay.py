import hashlib
import os
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from memorybench.adapter import MemoryBenchAdapter
from memorybench.data import COUNTS, load
from memorybench.replay import Replay


def test_digest(tmp_path):
    path = tmp_path / "dataset/LexEval-QA/train/data-00000-of-00001.arrow"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA"):
        load("LexEval-QA", tmp_path)


def test_isolation():
    train = [
        {"dialog": [{"role": "user", "content": "lunar " + str(i)}], "test_idx": i}
        for i in range(10)
    ]
    replay = Replay(train, {})

    def query(q):
        return replay.prompt(q, "en", "bm25", None)

    expected = query("lunar")
    # THUIR 0b34dc1 with one commit per conversation, including score ties.
    order = (6, 7, 3, 2, 8)
    assert expected[1]["retrieved"] == [f"conv_{i}_0" for i in order]
    context = "\n".join(f"Speaker user says: lunar {i}" for i in order)
    assert expected[0] == (
        f"Context:\n{context}\n\nUser: \nlunar\n\n"
        "Based on the context provided, respond naturally and appropriately to the user's input above."
    )
    assert replay.prompt("lunar", "en", "none", None)[0] == "lunar"
    assert not Replay([], {}).prompt("lunar", "en", "bm25", None)[1]["retrieved"]
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(query, ["other", "lunar", "lunar"]))[1:] == [
            expected,
            expected,
        ]


def test_corpus():
    corpus = {
        "session_1": [{"speaker": "A", "text": "pear", "dia_id": "D1:1"}],
        "session_1_date_time": "May",
    }
    replay = Replay(
        [{"test_idx": 3, "dialog_bm25": [{"role": "user", "content": "apple"}]}], corpus
    )
    assert "A: pear" in replay.prompt("fruit", "en", "none", None)[0]
    assert replay.prompt("fruit", "en", "none", 0)[1]["truncated"]
    assert replay.prompt("pear", "en", "bm25", None)[1]["retrieved"] == ["May Turn 1"]
    assert replay.prompt("apple", "en", "bm25", None)[1]["retrieved"] == ["conv_3_0"]


# Frozen from THUIR 0b34dc1 BM25Agent with a prompt echo, seed 42, k=5,
# and the same output-file instruction. Keep source data out of the fixtures.
@pytest.mark.skipif(
    "MEMORYBENCH_DATA" not in os.environ, reason="requires pinned snapshot"
)
@pytest.mark.parametrize(
    "subset,top5_sha,prompt_sha",
    [
        (
            "LexEval-QA",
            "46002c24f688f2c2ca504cc01e88cb4c9d5f1ffc4ccde8a5690f0d518348abdc",
            "a0d1899a2de155a4ad5a22f10a8910588bcd9e27e149712c06ce040476651829",
        ),
        (
            "LexEval-Summarization",
            "64bc3012b515aff5f6ca2c3b1ffdc5a18efb4d08327c6e5cc3878d79b40fdb30",
            "f867ac823235f6348c4616f44315787f6ff4597c38571a5a73fc5127c1ce9793",
        ),
        (
            "Locomo-0",
            "e3bbf903e89d2c493ed7f804db16fee2fc92ebe0f6c5ea0a9702fbb0ab50b638",
            "4d8bc742ec901ab65ed53cfcb0fbff4e02b65ba9158de262ef91728405608305",
        ),
    ],
)
def test_native_retrieval(tmp_path, subset, top5_sha, prompt_sha):
    MemoryBenchAdapter(
        tmp_path,
        subsets=[subset],
        arms=["bm25"],
        data_dir=Path(os.environ["MEMORYBENCH_DATA"]),
    ).run()
    ordered = hashlib.sha256()
    prompts = hashlib.sha256()
    tasks = sorted(tmp_path.iterdir(), key=lambda p: int(p.name.split("-")[-2]))
    assert len(tasks) == COUNTS[subset][1]
    for task in tasks:
        ids = tomllib.loads((task / "task.toml").read_text())["metadata"]["retrieved"]
        ordered.update(("|".join(ids) + "\n").encode())
        prompts.update(hashlib.sha256((task / "instruction.md").read_bytes()).digest())
    assert (ordered.hexdigest(), prompts.hexdigest()) == (top5_sha, prompt_sha)
