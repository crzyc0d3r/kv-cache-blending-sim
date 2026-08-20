# kv-cache-blending-sim

A dependency-free simulator that quantifies where exact-prefix KV caching breaks down in LLM serving, and how much CacheBlend-style selective recomputation recovers.

## Why

Prompt caching is the highest-leverage inference optimization when your system prompt and tool definitions are stable — but it has one rigid rule: the cached portion must be an exact, byte-for-byte **prefix** of the new request. Change one character in that region and everything after it is a cache miss. That rule breaks constantly in practice:

- **Multi-document RAG** — document B was cached behind document A; a new query needs B behind C, so B's cache is invalid.
- **Document order changes** — the same three documents in a different order are a full miss for every permutation.
- **Growing chat history** — each turn changes everything after the stable prefix.

[CacheBlend](https://github.com/LMCache/LMCache) (EuroSys 2025 best paper, shipped in LMCache) attacks exactly this: since tokens overwhelmingly attend to local context, it reuses every document's KV cache as-is — regardless of position — and selectively recomputes only the small fraction of boundary tokens with high KV deviation (~10–18%), restoring cross-document attention with no quality loss.

This simulator makes the trade-offs concrete: it replays three synthetic workloads against three policies (full recompute, exact-prefix caching, CacheBlend-style blending) and reports cache reuse rates and a time-to-first-token proxy.

## Code map

| File | Responsibility |
|---|---|
| `workload.py` | Builds the three synthetic request streams (multi-doc RAG, shuffled order, growing chat). A request is an ordered list of `Segment`s with stable identities and token counts. |
| `policies.py` | The three cache policies. `PrefixCache` reuses the longest previously-seen exact prefix; `CacheBlend` reuses any previously-seen segment and pays a configurable `recompute_fraction` on it. |
| `simulate.py` | Runs every policy over every workload, prints a comparison table (or `--json`). |

## Data flow

```mermaid
flowchart LR
    W[workload.py<br/>synthetic request streams] --> S[simulate.py]
    P[policies.py<br/>full recompute / prefix cache / cacheblend] --> S
    S --> R[reuse rate + TTFT proxy<br/>per workload x policy]
```

## Run

```bash
python simulate.py          # human-readable table
python simulate.py --json   # machine-readable
```

Python 3.10+, standard library only.

## What to expect

Prefix caching excels on append-only chat history (the prompt only grows, so the whole previous turn is a valid prefix) but collapses on multi-document RAG and shuffled document order, where every permutation or new neighbor is a miss. CacheBlend keeps reuse high on exactly those workloads, because a document cached once is reusable in any position — the shift is from caching *prefixes* to caching *knowledge*. The `recompute_fraction` parameter in `policies.py` lets you explore the cost of restoring cross-attention (CacheBlend reports 2–4× faster multi-document processing at ~15%).
