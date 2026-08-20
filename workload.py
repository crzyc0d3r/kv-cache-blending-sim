"""Synthetic request workloads that stress KV-cache reuse policies.

A request is modeled as an ordered list of segments. Each segment has a
stable identity (so a cache can recognize it) and a token count. Three
workloads reproduce the situations where exact-prefix caching breaks:

1. multi_doc_rag   — queries pull random subsets of a document corpus;
                     previously cached documents reappear behind
                     different neighbors.
2. shuffled_order  — the same document set appears in a different order
                     on every request (identical content, permuted).
3. growing_chat    — a conversation whose history grows each turn, so
                     everything after the stable system prefix keeps
                     changing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """A contiguous chunk of prompt tokens with a stable identity."""

    seg_id: str      # identity for cache lookup ("doc:7", "sys", "turn:3")
    tokens: int      # length in tokens
    reusable: bool   # False for always-fresh parts (the user query)


@dataclass
class Request:
    name: str
    segments: list[Segment]

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.segments)


SYSTEM = Segment("sys", 400, True)


def multi_doc_rag(n_requests: int = 200, corpus_size: int = 50,
                  docs_per_query: int = 4, seed: int = 7) -> list[Request]:
    rng = random.Random(seed)
    docs = {i: Segment(f"doc:{i}", rng.randint(600, 1400), True)
            for i in range(corpus_size)}
    reqs = []
    for r in range(n_requests):
        chosen = rng.sample(sorted(docs), docs_per_query)
        segs = [SYSTEM] + [docs[i] for i in chosen] + [
            Segment(f"query:{r}", rng.randint(20, 80), False)
        ]
        reqs.append(Request(f"rag-{r}", segs))
    return reqs


def shuffled_order(n_requests: int = 100, n_docs: int = 5, seed: int = 11) -> list[Request]:
    rng = random.Random(seed)
    docs = [Segment(f"doc:{i}", rng.randint(800, 1200), True) for i in range(n_docs)]
    reqs = []
    for r in range(n_requests):
        perm = docs[:]
        rng.shuffle(perm)
        segs = [SYSTEM] + perm + [Segment(f"query:{r}", 40, False)]
        reqs.append(Request(f"shuffle-{r}", segs))
    return reqs


def growing_chat(n_turns: int = 60, seed: int = 13) -> list[Request]:
    rng = random.Random(seed)
    history: list[Segment] = []
    reqs = []
    for t in range(n_turns):
        user = Segment(f"turn:{t}:u", rng.randint(20, 120), True)
        assistant = Segment(f"turn:{t}:a", rng.randint(60, 300), True)
        segs = [SYSTEM] + history + [user,
                Segment(f"query:{t}", 1, False)]  # generation marker
        reqs.append(Request(f"chat-{t}", segs))
        history += [user, assistant]
    return reqs


WORKLOADS = {
    "multi-doc RAG": multi_doc_rag,
    "shuffled doc order": shuffled_order,
    "growing chat history": growing_chat,
}
