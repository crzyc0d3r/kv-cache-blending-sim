"""KV-cache reuse policies.

Each policy answers one question per request: how many prompt tokens
must be recomputed (prefilled) versus served from cache? Token counts
are a good proxy for prefill cost because prefill FLOPs and latency
scale with the number of tokens whose KV entries must be built.

Policies:

- FullRecompute   — no cache at all; the lower bound every serving
                    stack starts from.
- PrefixCache     — provider-style exact-prefix caching. The cached
                    region must be a byte-for-byte prefix of the new
                    request; one changed character upstream invalidates
                    everything after it.
- CacheBlend      — per-segment caching with selective recomputation,
                    modeled on the CacheBlend technique that ships in
                    LMCache (https://github.com/LMCache/LMCache).
                    Every previously seen document's KV is reused
                    regardless of position or neighbors; only a small
                    fraction of boundary/high-deviation tokens is
                    recomputed to restore cross-attention, plus any
                    genuinely new segments.
"""

from __future__ import annotations

from workload import Request


class Policy:
    name: str = "base"

    def prefill_tokens(self, request: Request) -> int:
        raise NotImplementedError


class FullRecompute(Policy):
    name = "full recompute"

    def prefill_tokens(self, request: Request) -> int:
        return request.total_tokens


class PrefixCache(Policy):
    """Exact-prefix cache: longest previously-seen prefix is reused."""

    name = "prefix caching"

    def __init__(self) -> None:
        self._prefixes: set[tuple[str, ...]] = set()

    def prefill_tokens(self, request: Request) -> int:
        ids = tuple(s.seg_id for s in request.segments)
        # Longest cached prefix of this request.
        reused = 0
        for cut in range(len(ids), 0, -1):
            if ids[:cut] in self._prefixes:
                reused = sum(s.tokens for s in request.segments[:cut])
                break
        # Every prefix of this request is now cached.
        for cut in range(1, len(ids) + 1):
            self._prefixes.add(ids[:cut])
        return request.total_tokens - reused


class CacheBlend(Policy):
    """Per-segment reuse + selective recomputation of boundary tokens.

    recompute_fraction models the ~10-18% of tokens CacheBlend picks as
    "high KV deviation" tokens to recompute so cross-segment attention
    is restored with no quality loss.
    """

    name = "cacheblend"

    def __init__(self, recompute_fraction: float = 0.15) -> None:
        self.recompute_fraction = recompute_fraction
        self._seen: set[str] = set()

    def prefill_tokens(self, request: Request) -> int:
        cost = 0.0
        for seg in request.segments:
            if not seg.reusable:
                cost += seg.tokens                # fresh query text
            elif seg.seg_id in self._seen:
                cost += seg.tokens * self.recompute_fraction
            else:
                cost += seg.tokens                # first sighting: full prefill
                self._seen.add(seg.seg_id)
        return round(cost)


def make_policies() -> list[Policy]:
    return [FullRecompute(), PrefixCache(), CacheBlend()]
