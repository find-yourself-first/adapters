import os
from pathlib import Path

import pytest

from memorybench.data import COUNTS, HASHES, dialog_fields, dialsim_conversation, load


def test_snapshot_coverage():
    assert len(COUNTS) == 28
    assert sum(test for _, test in COUNTS.values()) == 819
    expected = {
        f"dataset/{name}/{split}/data-00000-of-00001.arrow"
        for name in COUNTS
        for split in ("train", "test")
    }
    expected.update(
        f"corpus/{name}.jsonl"
        for name in COUNTS
        if name.startswith(("DialSim-", "Locomo-"))
    )
    assert set(HASHES) == expected
    assert all(len(bytes.fromhex(digest)) == 32 for digest in HASHES.values())


def test_dialsim_sessions_keep_original_turn_numbers():
    raw = (
        "[Date: May 4, Session #7]\n\nA: example: one\nignored\nB: reply\n"
        "[Date: May 5, Session #11]\n\nC: second session"
    )
    assert dialsim_conversation(raw) == {
        "session_1_date_time": "May 4, Session #7",
        "session_1": [
            {"dia_id": "D7:1", "speaker": "A", "text": "example: one"},
            {"dia_id": "D7:3", "speaker": "B", "text": "reply"},
        ],
        "session_2_date_time": "May 5, Session #11",
        "session_2": [{"dia_id": "D11:1", "speaker": "C", "text": "second session"}],
    }


def test_dialog_fields():
    assert dialog_fields("NFCats") == ["dialog"]
    assert "dialog_mem0" in dialog_fields("Locomo-9")
    assert "dialog_mem0" not in dialog_fields("DialSim-friends")


@pytest.mark.skipif(
    "MEMORYBENCH_DATA" not in os.environ, reason="requires pinned snapshot"
)
@pytest.mark.parametrize("name", COUNTS)
def test_pinned_subset(name):
    train, test, corpus = load(name, Path(os.environ["MEMORYBENCH_DATA"]))
    assert (len(train), len(test)) == COUNTS[name]
    assert all(isinstance(row[k], list) for row in train for k in dialog_fields(name))
    assert all(
        set(row) == {"dataset_name", "test_idx", "input_prompt", "lang", "info"}
        for row in test
    )
    assert all(isinstance(row["info"], dict) for row in test)
    assert bool(corpus) == name.startswith(("Locomo-", "DialSim-"))
    if corpus:
        assert corpus["session_1"] and "session_1_date_time" in corpus
    if name.startswith("Locomo-"):
        assert all(isinstance(row["info"]["golden_answer"], str) for row in test)
