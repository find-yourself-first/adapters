"""THUIR single/off-policy BM25-M. See LICENSE-THUIR."""

import random

from whoosh.fields import ID, TEXT, Schema
from whoosh.filedb.filestore import RamStorage
from whoosh.qparser import OrGroup, QueryParser


class Replay:
    def __init__(self, train: list, corpus: dict):
        self._index = RamStorage().create_index(
            Schema(doc_id=ID(stored=True, unique=True), content=TEXT(stored=True))
        )
        self.sessions = []
        dialogs = list(train)
        random.Random(42).shuffle(dialogs)
        key = "dialog_bm25" if corpus else "dialog"
        # Match THUIR's commit boundaries. Whoosh segment merges affect
        # both the order of tied hits and which ones make the top five.
        for row in dialogs:
            with self._index.writer() as writer:
                for i, msg in enumerate(row[key]):
                    writer.add_document(
                        doc_id=f"conv_{row['test_idx']}_{i}",
                        content=f"Speaker {msg['role']} says: {msg['content']}",
                    )
        # Retain the upstream missing space before "says" and its turn IDs.
        while (session := f"session_{len(self.sessions) + 1}") in corpus:
            lines = []
            for turn in corpus[session]:
                stamp = (
                    corpus[session + "_date_time"]
                    + " Turn "
                    + turn["dia_id"].split(":")[1]
                )
                with self._index.writer() as writer:
                    writer.add_document(
                        doc_id=stamp,
                        content=f"{stamp}\nSpeaker {turn['speaker']}says : {turn['text']}",
                    )
                lines.append(f"{turn['speaker']}: {turn['text']}\n")
            self.sessions.append("".join(lines))

    def prompt(
        self, question: str, lang: str, arm: str, max_sessions: int | None
    ) -> tuple[str, dict]:
        meta = {"retrieved": [], "truncated": False, "sessions": 0, "seed": 42, "k": 0}
        if arm == "none":
            if not self.sessions:
                return question, meta
            sessions = self.sessions[:max_sessions]
            context = "".join(sessions)
            meta.update(
                sessions=len(sessions), truncated=len(sessions) < len(self.sessions)
            )
        elif arm == "bm25":
            with self._index.searcher() as searcher:
                query = QueryParser("content", self._index.schema, group=OrGroup).parse(
                    question
                )
                hits = list(searcher.search(query, limit=5))
                context = "\n".join(h["content"] for h in hits)
                meta.update(retrieved=[h["doc_id"] for h in hits], k=5)
        else:
            raise ValueError(arm)
        if lang == "zh":
            return (
                f"相关知识：\n{context}\n\n用户输入：\n{question}\n\n请根据提供的相关知识准确、自然地回答用户的输入。",
                meta,
            )
        if lang == "en":
            return (
                f"Context:\n{context}\n\nUser: \n{question}\n\nBased on the context provided, respond naturally and appropriately to the user's input above.",
                meta,
            )
        raise ValueError(lang)
