"""THUIR single-dataset, off-policy replay. See LICENSE-THUIR."""

import hashlib
import random
from copy import deepcopy
from pathlib import Path
from threading import Lock

from .backends import (
    ARMS,
    Backend,
    Factory,
    build_backend,
    sessions,
    validate_backends,
)

__all__ = ["ARMS", "Replay", "memory_prompt", "validate_backends"]


class Replay:
    """Build each index lazily from the same shuffled prefix, then query read-only."""

    def __init__(
        self,
        train: list,
        corpus: dict,
        *,
        train_limit: int | None = None,
        backend_config: Path | None = None,
        factories: dict[str, Factory] | None = None,
    ):
        if train_limit is not None and not 0 <= train_limit <= len(train):
            raise ValueError("train_limit outside training split")
        dialogs = list(train)
        random.Random(42).shuffle(dialogs)
        self.train = dialogs[:train_limit]
        self.corpus = corpus
        self.config = backend_config
        self.factories = factories or {}
        self.backends: dict[str, Backend] = {}
        self.lock = Lock()

    def _backend(self, arm):
        with self.lock:
            if arm not in self.backends:
                config = validate_backends((arm,), self.config, self.factories)
                if arm in self.factories:
                    # A plugin may normalize messages in place. Keep the shared
                    # rows and corpus pristine for other arms and checkpoints.
                    backend = self.factories[arm](
                        deepcopy(self.train), deepcopy(self.corpus)
                    )
                else:
                    backend = build_backend(arm, self.train, self.corpus, config)
                self.backends[arm] = backend
            return self.backends[arm]

    def prompt(
        self, question: str, lang: str, arm: str, max_sessions: int | None
    ) -> tuple[str, dict]:
        meta = {
            "retrieved": [],
            "truncated": False,
            "sessions": 0,
            "seed": 42,
            "k": 0,
            "backend_model": "",
            "namespace": "",
        }
        if arm == "none":
            history = list(sessions(self.corpus))
            selected = history[:max_sessions]
            context = "".join(
                f"{turn['speaker']}: {turn['text']}\n"
                for _, turns in selected
                for turn in turns
            )
            meta.update(sessions=len(selected), truncated=len(selected) < len(history))
        else:
            backend = self._backend(arm)
            hits = backend.retrieve(question, 5)
            context = "\n".join(text for _, text in hits)
            meta.update(
                retrieved=[doc_id for doc_id, _ in hits],
                k=5,
                backend_model=backend.model,
                namespace=getattr(backend, "namespace", ""),
            )
        meta["snapshot_id"] = hashlib.sha256(context.encode()).hexdigest()
        if arm == "none" and not self.corpus:
            return question, meta
        if arm == "mem0":
            return memory_prompt(context, question, lang), meta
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


def memory_prompt(context, question, lang):
    if lang == "en":
        return f"User Memories:\n{context}\n\nUser input: \n{question}\n\nBased on the memories provided, respond naturally and appropriately to the user's input above."
    if lang == "zh":
        return f"用户记忆：\n{context}\n\n用户输入：\n{question}\n\n请根据提供的记忆，自然且恰当地回应用户的上述输入。"
    raise ValueError(lang)
