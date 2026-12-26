"""Retrieval only. The answering agent never runs in a memory backend."""

import json
import logging
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from whoosh.fields import ID, STORED, TEXT, Schema
from whoosh.filedb.filestore import RamStorage
from whoosh.qparser import OrGroup, QueryParser

DIALOG_FIELDS = {
    "bm25": "dialog_bm25",
    "bm25-dialog": "dialog_bm25_dialog",
    "embedder-message": "dialog_embedder",
    "embedder-dialog": "dialog_embedder_dialog",
    "mem0": "dialog_mem0",
}
ARMS = ("none", *DIALOG_FIELDS)


class Backend(Protocol):
    model: str

    def retrieve(self, question: str, k: int) -> list[tuple[str, str]]:
        """Return (document ID, rendered evidence) in relevance order."""
        ...


Factory = Callable[[list, dict], Backend]


def validate_backends(arms, backend_config: Path | None = None, factories=None) -> dict:
    custom = set(factories or {})
    if custom.intersection(ARMS):
        raise ValueError("Custom factories cannot replace built-in arms")
    unknown = set(arms) - set(ARMS) - custom
    if unknown:
        raise ValueError(f"Unknown arms: {sorted(unknown)}")
    config = json.loads(Path(backend_config).read_text()) if backend_config else {}
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object in --backend-config")
    for name in ("embedding", "mem0"):
        if name == "embedding" and not set(arms).intersection(
            ("embedder-message", "embedder-dialog")
        ):
            continue
        if name == "mem0" and name not in arms:
            continue
        settings = config.get(name)
        if not isinstance(settings, dict) or not all(
            isinstance(settings.get(k), str) and settings[k].strip()
            for k in ("model", "base_url")
        ):
            raise ValueError(
                f"--backend-config requires {name}.base_url and {name}.model"
            )
        if set(settings) - {"base_url", "model"}:
            raise ValueError(f"Expected only {name}.base_url and {name}.model")
        url = urlsplit(settings["base_url"])
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                f"Invalid {name}.base_url (credentials belong in the environment)"
            )
    return config


def sessions(corpus):
    i = 1
    while (key := f"session_{i}") in corpus:
        yield corpus[key + "_date_time"], corpus[key]
        i += 1


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    index_text: str


def documents(dialogs, corpus, by_dialog):
    """Yield one group per Whoosh commit, including the upstream spelling."""
    for idx, messages in dialogs:
        if by_dialog:
            query = next((m["content"] for m in messages if m["role"] == "user"), None)
            if query is None:
                raise ValueError(f"Missing user message in dialogue {idx}")
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            yield [Document(f"conv_{idx}", text, query)]
        else:
            group = []
            for i, msg in enumerate(messages):
                text = f"Speaker {msg['role']} says: {msg['content']}"
                group.append(Document(f"conv_{idx}_{i}", text, text))
            yield group
    for date, turns in sessions(corpus):
        if by_dialog:
            text = f"Coversation [{date}]:\n" + "".join(
                f"Speaker {t['speaker']}says : {t['text']}\n" for t in turns
            )
            yield [Document(date, text, text)]
        else:
            for t in turns:
                stamp = date + " Turn " + t["dia_id"].split(":")[1]
                text = f"{stamp}\nSpeaker {t['speaker']}says : {t['text']}"
                yield [Document(stamp, text, text)]


class BM25:
    model = "whoosh-2.7.4"

    def __init__(self, groups, by_dialog):
        schema = Schema(doc_id=ID(stored=True, unique=True), content=TEXT(stored=True))
        if by_dialog:
            schema = Schema(
                doc_id=ID(stored=True, unique=True),
                query_text=TEXT(stored=True),
                content=STORED,
            )
        self.field = "query_text" if by_dialog else "content"
        # Whoosh derives the on-disk writer scratch directory from indexname.
        # Default MAIN.tmp is shared and removed on commit by concurrent jobs.
        self.index = RamStorage().create_index(
            schema, indexname="mb" + uuid.uuid4().hex
        )
        # Combining writes changes the order of tied top-k results.
        for group in groups:
            with self.index.writer() as writer:
                for doc in group:
                    fields = {"query_text": doc.index_text} if by_dialog else {}
                    writer.add_document(doc_id=doc.id, content=doc.text, **fields)

    def retrieve(self, question, k):
        with self.index.searcher() as searcher:
            query = QueryParser(self.field, self.index.schema, group=OrGroup).parse(
                question
            )
            return [
                (hit["doc_id"], hit["content"])
                for hit in searcher.search(query, limit=k)
            ]


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward endpoint authentication to a redirect target.
        return None


def _post(base_url, path, payload):
    headers = {"Content-Type": "application/json"}
    if path == "/embeddings":
        if key := os.getenv("MEMORYBENCH_EMBEDDING_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
    elif key := os.getenv("MEMORYBENCH_MEM0_API_KEY"):
        headers["X-API-Key"] = key
    request = Request(
        base_url.rstrip("/") + path, json.dumps(payload).encode(), headers
    )
    with build_opener(_NoRedirects()).open(request, timeout=120) as response:
        return json.load(response)


class Embedding:
    """Exact float32 squared L2 search, as in upstream's flat FAISS index."""

    def __init__(self, groups, settings):
        self.model = settings["model"]
        self.url = settings["base_url"]
        self.docs = [doc for group in groups for doc in group]
        if self.docs:
            self.vectors = np.stack([self.embed(doc.index_text) for doc in self.docs])

    def embed(self, text):
        result = _post(self.url, "/embeddings", {"model": self.model, "input": [text]})
        vector = np.asarray(result["data"][0]["embedding"], dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("Invalid embedding vector")
        return vector

    def retrieve(self, question, k):
        if not self.docs:
            return []
        vector = self.embed(question)
        if vector.shape != self.vectors.shape[1:]:
            raise ValueError("Embedding dimension changed")
        distances = np.sum((self.vectors - vector) ** 2, axis=1)
        return [
            (self.docs[i].id, self.docs[i].text)
            for i in np.argsort(distances, kind="stable")[:k]
        ]


class Mem0:
    """Synchronous self-hosted Mem0 REST API, isolated per replay."""

    def __init__(self, dialogs, corpus, settings):
        self.model = settings["model"]
        self.url = settings["base_url"]
        self.namespace = "memorybench-" + uuid.uuid4().hex
        logging.getLogger(__name__).info("Mem0 user_id: %s", self.namespace)
        for _, messages in dialogs:
            self.add(messages)
        for date, turns in sessions(corpus):
            for turn in turns:
                speaker = turn["speaker"]
                role = "user" if speaker == corpus["speaker_a"] else "assistant"
                self.add(
                    [
                        {
                            "role": role,
                            "content": f"Speaker {speaker}says : {turn['text']}",
                        }
                    ],
                    metadata={
                        "speaker": speaker,
                        "timestamp": date,
                        "turn_date": date + " Turn " + turn["dia_id"].split(":")[1],
                    },
                )

    def add(self, messages, **kwargs):
        response = _post(
            self.url,
            "/memories",
            {"user_id": self.namespace, "messages": messages, **kwargs},
        )
        if not isinstance(response.get("results"), list):
            raise ValueError("Expected synchronous Mem0 ingestion results")

    def retrieve(self, question, k):
        response = _post(
            self.url,
            "/search",
            {"user_id": self.namespace, "query": question, "top_k": k},
        )
        hits = response["results"][:k]
        if any(hit.get("user_id", self.namespace) != self.namespace for hit in hits):
            raise ValueError("Mem0 returned a result from a different user")
        return [(hit["id"], "- " + hit["memory"]) for hit in hits]


def build_backend(arm, train, corpus, settings):
    key = DIALOG_FIELDS[arm] if corpus else "dialog"
    if arm == "mem0" and corpus and "speaker_a" not in corpus:
        raise ValueError("DialSim lacks dialog_mem0 in the pinned snapshot")
    dialogs = [(row["test_idx"], row[key]) for row in train]
    if arm == "mem0":
        return Mem0(dialogs, corpus, settings["mem0"])
    by_dialog = arm.endswith("-dialog")
    groups = documents(dialogs, corpus, by_dialog)
    if arm.startswith("embedder-"):
        return Embedding(groups, settings["embedding"])
    return BM25(groups, by_dialog)
