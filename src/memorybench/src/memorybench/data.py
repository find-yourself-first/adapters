"""Read the pinned standard THUIR snapshot without running dataset scripts."""

import ast
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pyarrow as pa

REVISION = "3acd60a4bd35b43b408f0e6db4c5f1e88df5e96d"
COUNTS = {
    "LexEval-QA": (200, 50),
    "LexEval-Summarization": (200, 50),
    **{f"Locomo-{i}": (20, 5) for i in range(10)},
    "DialSim-bigbang": (66, 17),
    "DialSim-friends": (66, 17),
    "DialSim-theoffice": (67, 17),
    "HelloBench-Academic&Knowledge-QA": (170, 43),
    "HelloBench-Academic&Knowledge-Writing": (65, 17),
    "HelloBench-Creative&Design": (181, 47),
    "IdeaBench": (200, 50),
    "JRE-L": (200, 50),
    "JuDGE": (200, 50),
    "LexEval-Judge": (200, 50),
    "LimitGen-Syn": (200, 50),
    "NFCats": (200, 50),
    "WritingBench-Academic&Engineering": (133, 34),
    "WritingBench-Creative&Design": (336, 86),
    "WritingBench-Politics&Law": (160, 41),
    "WritingPrompts": (200, 50),
}
HASHES = {
    name: digest
    for digest, name in (
        line.split()
        for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    )
}


def read_file(name: str, root: Path | None) -> bytes:
    expected = HASHES[name]
    if root is None:
        base = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        with urlopen(
            f"{base}/datasets/THUIR/MemoryBench/resolve/{REVISION}/{quote(name)}",
            timeout=90,
        ) as response:
            data = response.read()
    else:
        data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return data


def decode(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return json.loads(value)


def dialsim_conversation(text: str) -> dict:
    """Match THUIR src/dataset/utils.py (LICENSE-THUIR), including turn IDs."""
    sessions = re.finditer(
        r"\[Date: (.*?), Session #(\d+)\]\n\n(.*?)(?=(?:\[Date:)|$)", text, re.DOTALL
    )
    conversation = {}
    for i, match in enumerate(sessions, start=1):
        date, number, body = match.groups()
        turns = []
        for j, line in enumerate(body.strip().split("\n"), start=1):
            speaker, colon, message = line.partition(":")
            if colon:
                turns.append(
                    {
                        "speaker": speaker.strip(),
                        "dia_id": f"D{number}:{j}",
                        "text": message.strip(),
                    }
                )
        conversation[f"session_{i}_date_time"] = f"{date}, Session #{number}"
        conversation[f"session_{i}"] = turns
    return conversation


def dialog_fields(name: str) -> list[str]:
    if not name.startswith(("Locomo-", "DialSim-")):
        return ["dialog"]
    fields = [
        "dialog_bm25",
        "dialog_bm25_dialog",
        "dialog_embedder",
        "dialog_embedder_dialog",
    ]
    # This revision has no Mem0 training dialogues for DialSim.
    if name.startswith("Locomo-"):
        fields.append("dialog_mem0")
    return fields


def load(name: str, root: Path | None) -> tuple[list, list, dict]:
    counts = COUNTS[name]
    dialogs = dialog_fields(name)
    splits = []
    seen = set()
    for split, count in zip(("train", "test"), counts):
        raw = read_file(f"dataset/{name}/{split}/data-00000-of-00001.arrow", root)
        prompt = (
            "input_chat_messages"
            if name in {"JuDGE", "LimitGen-Syn"}
            else "input_prompt"
        )
        fields = ["test_idx", "dataset_name"] + (
            dialogs if split == "train" else [prompt, "lang", "info"]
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
                for key in dialogs:
                    row[key] = decode(row[key])
            else:
                if prompt == "input_chat_messages":
                    messages = decode(row.pop(prompt))
                    if [m["role"] for m in messages] != ["system", "user"]:
                        raise ValueError(f"Unexpected message roles in {name}/{idx}")
                    row["input_prompt"] = messages
                info = row["info"] = decode(row["info"])
                if name.startswith("Locomo-"):
                    convert = json.dumps if info["category"] == 5 else str
                    info["golden_answer"] = convert(info["golden_answer"])
        splits.append(rows)
    corpus = {}
    if name.startswith(("Locomo-", "DialSim-")):
        text = json.loads(read_file(f"corpus/{name}.jsonl", root))["text"]
        corpus = (
            json.loads(text)["conversation"]
            if name.startswith("Locomo-")
            else dialsim_conversation(text)
        )
        if "session_1" not in corpus:
            raise ValueError(f"Missing sessions in {name}")
    return splits[0], splits[1], corpus
