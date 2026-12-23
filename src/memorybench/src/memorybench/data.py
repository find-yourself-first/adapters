"""Read only the ordinary THUIR snapshot. No dataset scripts or model calls."""

import ast
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa

REVISION = "3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d"
COUNTS = {
    "LexEval-QA": (200, 50),
    "LexEval-Summarization": (200, 50),
    "Locomo-0": (20, 5),
}
HASHES = {
    name: digest
    for digest, name in (
        line.split()
        for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    )
}


def read_file(name: str, root: Path | None) -> bytes:
    if root is None:
        base = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        with urlopen(
            f"{base}/datasets/THUIR/MemoryBench/resolve/{REVISION}/{name}", timeout=90
        ) as response:
            data = response.read()
    else:
        data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return data


def decode(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return json.loads(value)


def load(name: str, root: Path | None) -> tuple[list, list, dict]:
    counts = COUNTS[name]
    key = "dialog_bm25" if name == "Locomo-0" else "dialog"
    splits = []
    seen = set()
    for split, count in zip(("train", "test"), counts):
        raw = read_file(f"dataset/{name}/{split}/data-00000-of-00001.arrow", root)
        fields = ["test_idx", "dataset_name"] + (
            [key] if split == "train" else ["input_prompt", "lang", "info"]
        )
        rows = pa.ipc.open_stream(raw).read_all().select(fields).to_pylist()
        if len(rows) != count:
            raise ValueError(f"Unexpected {name}/{split} size")
        for row in rows:
            idx = row["test_idx"]
            if (
                type(idx) is not int
                or idx < 0
                or idx in seen
                or row["dataset_name"] != name
            ):
                raise ValueError(f"Invalid or repeated ID in {name}: {idx}")
            seen.add(idx)
            if split == "train":
                row[key] = decode(row[key])
            else:
                info = row["info"] = decode(row["info"])
                if name == "Locomo-0":
                    convert = json.dumps if info["category"] == 5 else str
                    info["golden_answer"] = convert(info["golden_answer"])
        splits.append(rows)
    corpus = {}
    if name == "Locomo-0":
        record = json.loads(read_file("corpus/Locomo-0.jsonl", root))
        corpus = json.loads(record["text"])["conversation"]
        if "session_1" not in corpus:
            raise ValueError("Missing Locomo sessions")
    return splits[0], splits[1], corpus
