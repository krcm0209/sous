"""The rules that decide prompt-cache reuse, exercised without mlx.

The engine tests are model-marked and never run in CI, so every decision that
affects correctness is made here, against fakes.
"""

from __future__ import annotations

import gc
import threading
import types
import weakref
from pathlib import Path
from typing import cast

import pytest

from sous.engine.base import Delta
from sous.engine.forkstore import Header
from sous.engine.promptcache import (
    FORK_MIN_TOKENS,
    KERNEL_PRESSURE_WARN,
    PrefixCache,
    PromptCacheStats,
    PromptMemo,
    Speculation,
    all_trimmable,
    auto_cache_budget,
    common_prefix_length,
    fork_copy,
    fork_file_bytes,
    fork_point,
    held_bytes,
    metal_headroom,
    restore,
    reuse_length,
    slot_bytes,
    snapshot,
    trim_to,
)
from sous.engine.window import DECODE_KV_STEP


class FakeArray:
    """Stands in for an mx.array: only identity and nbytes matter here."""

    def __init__(self, value: int, nbytes: int = 8):
        self.value = value
        self.nbytes = nbytes

    def __eq__(self, other):
        return isinstance(other, FakeArray) and other.value == self.value


def copy_array(a: FakeArray) -> FakeArray:
    return FakeArray(a.value, a.nbytes)


class FakeTrimmable:
    """A KVCache stand-in: O(n) state, rewound by moving an integer offset.
    `state` carries the offset as one FakeArray so fork_copy can rebuild it
    the way KVCache's setter derives offset from the copied shape; nbytes
    grows with the offset like a real KV buffer."""

    offset: int

    def __init__(self, offset: int = 0):
        self.offset = offset

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    @property
    def state(self):
        return [FakeArray(self.offset, nbytes=self.offset * 8)]

    @state.setter
    def state(self, v):
        self.offset = v[0].value

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        assert not v

    @property
    def nbytes(self) -> int:
        return self.offset * 8


class FakeRecurrent:
    """An ArraysCache stand-in: O(1) state, no trim at all."""

    cache: list

    def __init__(self, state=None):
        self.cache = list(state) if state else [None, None]

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, v):
        self.cache = list(v)

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        assert not v

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.cache if a is not None)


class FakeMeta:
    """A cache that keeps real bookkeeping in `meta_state`, the way
    RotatingKVCache keeps its window size and ring index there: a fork has to
    carry that over, or the copy would rebuild with the wrong geometry."""

    def __init__(self, state=None, meta: tuple[str, ...] = ()):
        self.cache = list(state) if state else [None]
        self.meta = meta

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, v):
        self.cache = list(v)

    @property
    def meta_state(self) -> tuple[str, ...]:
        return self.meta

    @meta_state.setter
    def meta_state(self, v):
        self.meta = v

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.cache if a is not None)


class FakeLmKV:
    """mlx-lm >= 0.32's KVCache: no `meta_state`; `state` is the whole padded
    (keys, values, offset) tuple, the offset a plain int the setter unpacks."""

    def __init__(self, keys=None, values=None, offset: int = 0):
        self.keys, self.values, self.offset = keys, values, offset

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    @property
    def state(self):
        return self.keys, self.values, self.offset

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset = v


class FakeLmArrays:
    """mlx-lm >= 0.32's ArraysCache: no `meta_state`; `state` nests the layer's
    own list of arrays beside two optional batch arrays."""

    def __init__(self, cache=None, left_padding=None, lengths=None):
        self.cache = list(cache) if cache else [None, None]
        self.left_padding, self.lengths = left_padding, lengths

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.cache if a is not None)


# mlx-vlm's KVCache step: what a prefill grows the padded fake by.
PREFILL_STEP = 256


class FakePadded:
    """A KVCache stand-in that keeps mlx's padded buffers: `keys.shape[2]` is
    the capacity, grown by whole steps past the rows when an append passes it
    and kept by a trim. `nbytes` prices the whole capacity while `state` holds
    only the offset's rows, so a fork copy comes out with no padding and the
    original keeps its own."""

    ROW = 8  # K and V bytes per row

    def __init__(self, offset: int = 0, step: int = PREFILL_STEP):
        self.offset = offset
        self.step = step
        self.capacity = -(-offset // step) * step
        self.growths = 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    def append(self, n: int) -> None:
        if self.offset + n > self.capacity:
            self.capacity = self.offset + -(-n // self.step) * self.step
            self.growths += 1
        self.offset += n

    @property
    def keys(self) -> types.SimpleNamespace | None:
        return types.SimpleNamespace(shape=(1, 1, self.capacity, 1)) if self.capacity else None

    @property
    def state(self):
        return [FakeArray(self.offset, nbytes=self.offset * self.ROW)]

    @state.setter
    def state(self, v):
        self.offset = self.capacity = v[0].value

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, v):
        assert not v

    @property
    def nbytes(self) -> int:
        return self.capacity * self.ROW


def _empty_stats() -> dict:
    from sous.engine.promptcache import DISK_OFF

    return {**PromptCacheStats().as_dict(), "slots": 0, "resident_bytes": 0, "disk": dict(DISK_OFF)}


# Roomy enough that nothing is ever evicted for size in tests that want to see
# several slots coexist; the default of 0 keeps a single slot, as before.
ROOMY = 1 << 40


# ---- reuse_length ----------------------------------------------------------


def test_reuse_length_empty_cache_is_a_miss():
    assert reuse_length([], [1, 2, 3]) == 0


def test_reuse_length_strict_extension_reuses_whole_cache():
    assert reuse_length([1, 2, 3], [1, 2, 3, 4]) == 3


def test_reuse_length_exact_match_is_a_miss():
    # mlx rejects an empty prompt, so a full match must leave nothing to feed.
    assert reuse_length([1, 2, 3], [1, 2, 3]) == 0


def test_reuse_length_divergence_at_position_zero():
    assert reuse_length([1, 2, 3], [9, 2, 3, 4]) == 0


def test_reuse_length_divergence_in_the_middle():
    # A partial common prefix is still a miss: sous never rewinds a cache.
    assert reuse_length([1, 2, 3], [1, 9, 3, 4]) == 0


def test_reuse_length_cache_longer_than_new_prompt():
    assert reuse_length([1, 2, 3, 4], [1, 2]) == 0


# ---- all_trimmable ---------------------------------------------------------


def test_all_trimmable_true_for_pure_attention():
    assert all_trimmable([FakeTrimmable(), FakeTrimmable()]) is True


def test_all_trimmable_false_when_any_layer_is_recurrent():
    assert all_trimmable([FakeTrimmable(), FakeRecurrent()]) is False


def test_all_trimmable_false_for_empty_cache():
    assert all_trimmable([]) is False


# ---- snapshot / restore ----------------------------------------------------


def test_snapshot_records_offsets_and_copies_only_recurrent_state():
    cache = [FakeTrimmable(offset=100), FakeRecurrent([FakeArray(1), FakeArray(2)])]
    snap, nbytes = snapshot(cache, copy_array)
    assert snap[0] == ("trim", 100)
    assert snap[1][0] == "state"
    assert nbytes == 16  # only the recurrent layer's two arrays


def test_snapshot_of_pure_attention_costs_nothing():
    _, nbytes = snapshot([FakeTrimmable(offset=5)] * 3, copy_array)
    assert nbytes == 0


def test_snapshot_detaches_the_recurrent_state():
    arr = FakeArray(1)
    cache = [FakeRecurrent([arr, None])]
    snap, _ = snapshot(cache, copy_array)
    assert snap[0][1][0] is not arr  # a copy, not the live reference


def test_restore_rewinds_offsets_and_writes_state_back():
    cache = [FakeTrimmable(offset=100), FakeRecurrent([FakeArray(1), None])]
    snap, _ = snapshot(cache, copy_array)
    cast(FakeTrimmable, cache[0]).offset = 163  # contaminate
    cast(FakeRecurrent, cache[1]).state = [FakeArray(99), FakeArray(98)]
    restore(cache, snap, copy_array)
    assert cast(FakeTrimmable, cache[0]).offset == 100
    assert cast(FakeRecurrent, cache[1]).state == [FakeArray(1), None]


def test_restore_never_grows_a_trimmable_layer():
    cache = [FakeTrimmable(offset=100)]
    snap, _ = snapshot(cache, copy_array)
    cache[0].offset = 50  # already below the snapshot
    restore(cache, snap, copy_array)
    assert cache[0].offset == 50


# ---- trim_to ---------------------------------------------------------------


def test_trim_to_rewinds_every_layer_to_the_same_length():
    cache = [FakeTrimmable(offset=163), FakeTrimmable(offset=163)]
    trim_to(cache, 100)
    assert [c.offset for c in cache] == [100, 100]


def test_trim_to_is_a_no_op_when_already_short_enough():
    cache = [FakeTrimmable(offset=80)]
    trim_to(cache, 100)
    assert cache[0].offset == 80


# ---- memo -----------------------------------------------------------------


def test_memo_returns_ids_for_the_same_text():
    m = PromptMemo()
    m.put("stable", "abc", [1, 2, 3])
    assert m.get("stable", "abc") == [1, 2, 3]


def test_memo_misses_on_different_text():
    m = PromptMemo()
    m.put("stable", "abc", [1, 2, 3])
    assert m.get("stable", "abd") is None


def test_memo_keeps_both_slots_independently():
    m = PromptMemo()
    m.put("stable", "abc", [1])
    m.put("full", "abcd", [1, 2])
    assert m.get("stable", "abc") == [1]
    assert m.get("full", "abcd") == [1, 2]


def test_memo_clear_drops_everything():
    m = PromptMemo()
    m.put("stable", "abc", [1])
    m.clear()
    assert m.get("stable", "abc") is None


def test_memo_rejects_an_unknown_slot():
    with pytest.raises(KeyError):
        PromptMemo().put("bogus", "abc", [1])


class FakeHooks:
    """A whole engine, minus mlx. Records what the orchestrator asked for."""

    def __init__(
        self,
        trimmable: bool,
        layers: int = 2,
        fail_once: bool = False,
        decode_impl=None,
    ):
        self.trimmable = trimmable
        self.layers = layers
        self.fail_once = fail_once
        # When a failure is scripted, whether one delta escapes first — the
        # streaming no-retry rule is decided on exactly that difference.
        self.stream_before_fail = False
        self.on_deltas: list = []
        # Injected rather than monkeypatched: assigning over a bound method makes
        # ty report invalid-assignment, and ty checks the tests too.
        self.decode_impl = decode_impl
        # Same seam for array copies, so a test can fail the one allocation a
        # fork is made of without failing anything else.
        self.copy_impl = None
        # Fires on every allocation, so a test can see the map at that instant
        # — the fork copy is charged before it is allocated, not after.
        self.on_new_cache = None
        self.caches: list[list] = []
        self.prefilled: list[list[int]] = []
        self.decoded: list[list[int]] = []
        # Which prefills were asked to capture the drafter's context, the
        # token each such prefill handed back, and the context each decode
        # was given — pins that the last stable segment's capture, and only
        # it, reaches the decode that follows.
        self.captured: list[bool] = []
        self.contexts_given: list[object] = []
        self.contexts_seen: list[object] = []
        # What speculation() answers after a decode; a test sets it to pin
        # the gauges the orchestrator assigns from it.
        self.speculation_value = Speculation()
        self.generated = [7, 8, 9]
        self.headroom_value: int | None = None
        self.pressure_value: int | None = None  # the kernel's level: 1 normal, 2 warn, 4 critical
        # The order of the calls a turn makes, so a test can pin that the
        # persist runs at the boundary before the resident copy is taken.
        self.log: list[str] = []
        self.persist_calls: list[tuple[list[int], list[int]]] = []  # (ids, offsets seen)
        self.restore_calls: list[list[int]] = []
        self.evaluated: list[list] = []
        self.persist_impl = None

    def new_cache(self) -> list:
        self.log.append("new_cache")
        if self.on_new_cache is not None:
            self.on_new_cache()
        if self.trimmable:
            cache = [FakeTrimmable() for _ in range(self.layers)]
        else:
            cache = [FakeTrimmable(), FakeRecurrent([FakeArray(0), None])]
        self.caches.append(cache)
        return cache

    def _advance(self, cache, n):
        for c in cache:
            if isinstance(c, FakeTrimmable):
                c.offset += n

    def prefill(self, cache, token_ids, capture=None):
        self.log.append("prefill")
        self.prefilled.append(list(token_ids))
        self.captured.append(capture is not None)
        self._advance(cache, len(token_ids))
        if capture is None:
            return None
        # A capture names every segment it saw, in order: `True` starts one,
        # an earlier segment's capture continues it.
        context = (
            f"context:{list(token_ids)}" if capture is True else f"{capture}+{list(token_ids)}"
        )
        self.contexts_given.append(context)
        return context

    def speculation(self):
        return self.speculation_value

    def decode(self, cache, token_ids, max_tokens, on_delta=None, context=None):
        self.log.append("decode")
        self.on_deltas.append(on_delta)
        self.contexts_seen.append(context)
        if self.fail_once:
            self.fail_once = False
            if self.stream_before_fail and on_delta is not None:
                on_delta(Delta("partial", 1, None))
            raise RuntimeError("boom")
        if self.decode_impl is not None:
            return self.decode_impl(self, cache, token_ids, max_tokens)
        self.decoded.append(list(token_ids))
        self._advance(cache, len(token_ids) + len(self.generated))
        if on_delta is not None:
            on_delta(Delta("text", 1, "stop"))
        return "text"

    def copy_array(self, a):
        if self.copy_impl is not None:
            return self.copy_impl(self, a)
        return copy_array(a)

    def headroom(self):
        return self.headroom_value

    def pressure(self):
        return self.pressure_value

    def eval_cache(self, cache):
        self.evaluated.append(cache)

    def persist(self, cache, path, ids, metadata):
        self.log.append("persist")
        if self.persist_impl is not None:
            return self.persist_impl(self, cache, path, ids, metadata)
        offsets = [c.offset for c in cache if isinstance(c, FakeTrimmable)]
        self.persist_calls.append((list(ids), offsets))

    def restore(self, path, header, cache, ids):
        self.log.append("restore")
        self.restore_calls.append(list(ids))
        self._advance(cache, len(ids))


class PaddedHooks(FakeHooks):
    """FakeHooks over FakePadded attention layers, whose decode grows the KV by
    `decode_step` rows, as the VLM engine's does, and puts the prefill step
    back after; `ran_on` is every cache a decode extended."""

    def __init__(self, trimmable: bool, decode_step: int = DECODE_KV_STEP):
        super().__init__(trimmable)
        self.decode_step = decode_step
        self.ran_on: list[list] = []

    def new_cache(self) -> list:
        self.log.append("new_cache")
        cache: list = (
            [FakePadded() for _ in range(self.layers)]
            if self.trimmable
            else [FakePadded(), FakeRecurrent([FakeArray(0), None])]
        )
        self.caches.append(cache)
        return cache

    def _advance(self, cache, n):
        for c in cache:
            if isinstance(c, FakePadded):
                c.append(n)

    def decode(self, cache, token_ids, max_tokens, on_delta=None, context=None):
        self.ran_on.append(cache)
        padded = [c for c in cache if isinstance(c, FakePadded)]
        for c in padded:
            c.step = self.decode_step
        try:
            return super().decode(cache, token_ids, max_tokens, on_delta, context)
        finally:
            for c in padded:
                c.step = PREFILL_STEP


class FakeEntry:
    """What the store hands back for a stored prefix: its length, its bytes
    and a path the fake loader is called with."""

    def __init__(self, n: int, ids: list[int], size: int):
        self.n, self.ids, self.size = n, list(ids), size
        self.path = Path(f"/fake/{n}")


class FakeStore:
    """The disk store, in memory: files keyed by their ids. Records every
    call so a test can see the order and the arguments; `state` and the
    two failure switches script the store's refusals."""

    def __init__(self, size: int = 4096):
        self.files: dict[tuple[int, ...], FakeEntry] = {}
        self.size = size
        self.state = "active"
        self.touched: list[list[int]] = []
        self.persist_calls: list[tuple[list[int], str]] = []
        self.expected_bytes_calls: list[int] = []
        self.restore_calls: list[int] = []
        self.refuse_persist = False
        self.fail_restore = False
        self.evictions = 0

    def has(self, ids) -> bool:
        return tuple(ids) in self.files

    def longest_prefix(self, stable_ids):
        if self.state != "active":
            return None
        best = None
        for entry in self.files.values():
            if (
                0 < entry.n < len(stable_ids)
                and list(stable_ids[: entry.n]) == entry.ids
                and (best is None or entry.n > best.n)
            ):
                best = entry
        return best

    def persist(self, ids, boundary, write, *, expected_bytes: int) -> bool:
        self.persist_calls.append((list(ids), boundary))
        self.expected_bytes_calls.append(expected_bytes)
        if self.state != "active" or self.refuse_persist or self.has(ids):
            return False
        write(Path(f"/fake/{len(ids)}.tmp"), {"n_tokens": str(len(ids)), "boundary": boundary})
        self.files[tuple(ids)] = FakeEntry(len(ids), list(ids), self.size)
        return True

    def restore(self, entry, load) -> bool:
        self.restore_calls.append(entry.n)
        if self.fail_restore:
            return False
        load(entry.path, Header({"n_tokens": str(entry.n)}, {}, 0))
        return True

    def touch(self, ids) -> bool:
        if tuple(ids) not in self.files:
            return False
        self.touched.append(list(ids))
        return True

    def status(self) -> dict:
        return {
            "state": self.state,
            "reason": None,
            "forks": len(self.files),
            "bytes": sum(e.size for e in self.files.values()),
            "budget_bytes": 1 << 34,
            "evictions": self.evictions,
        }


def stored(*prefixes: list[int], size: int = 4096) -> FakeStore:
    """A store already holding files for `prefixes`."""
    s = FakeStore(size=size)
    for ids in prefixes:
        s.files[tuple(ids)] = FakeEntry(len(ids), list(ids), size)
    return s


STABLE_1, FULL_1 = [1, 2, 3, 4], [1, 2, 3, 4, 90, 91]
STABLE_2, FULL_2 = [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 90, 91]
DIVERGED, DIVERGED_FULL = [1, 2, 99, 4, 5, 6], [1, 2, 99, 4, 5, 6, 90, 91]


def test_trimmable_first_turn_is_a_miss_and_decodes_the_whole_prompt():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    assert pc.generate(STABLE_1, FULL_1, 16) == "text"
    assert h.decoded == [FULL_1]
    assert h.prefilled == []  # the trimmable path never prefills separately
    assert pc.stats()["misses"] == 1


def test_trimmable_leaves_the_cache_at_the_stable_boundary():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    assert [c.offset for c in h.caches[0]] == [len(STABLE_1)] * 2


def test_trimmable_second_turn_reuses_and_decodes_only_the_new_tokens():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    assert h.decoded[1] == FULL_2[len(STABLE_1) :]
    assert len(h.caches) == 1  # the same cache object, not a rebuild
    assert pc.stats()["hits"] == 1
    assert pc.stats()["reused_tokens"] == len(STABLE_1)


def test_non_trimmable_second_turn_prefills_the_delta_then_the_suffix():
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    assert h.prefilled[1] == STABLE_2[len(STABLE_1) :]
    assert h.decoded[1] == FULL_2[len(STABLE_2) :]
    assert pc.stats()["hits"] == 1


def test_non_trimmable_hands_its_capture_to_the_decode_that_follows():
    """The decode call prefills only the generation suffix, so the drafter
    would see nothing of the conversation: what the turn prefills before it
    is captured, and that capture — the same object — reaches the decode."""
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    assert h.captured == [True, True]
    assert h.contexts_given == ["context:[1, 2, 3, 4]", "context:[5, 6]"]
    assert h.contexts_seen == h.contexts_given


def test_the_trimmable_path_captures_nothing_without_fork_stops():
    # The decode call prefills the delta itself, so the drafter already sees it.
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    assert h.captured == [] and h.contexts_seen == [None, None]


def test_every_segment_a_turn_prefills_feeds_one_capture():
    """A turn that stops at two fork boundaries prefills three segments; the
    drafter's context is the newest window of all of them, so one capture
    runs through every prefill and the decode gets it whole."""
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert h.captured == [True, True, True]
    assert h.contexts_seen == [f"context:{T}+{HA[len(T) :]}+{AX1[len(HA) :]}"]


def test_a_trimmable_turn_with_fork_stops_seeds_its_decode_with_them():
    """The decode call prefills the last segment itself, so the capture
    carries only the fork stops' segments — everything prefilled before it."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert h.captured == [True, True]
    assert h.decoded == [AX1_FULL[len(HA) :]]
    assert h.contexts_seen == [f"context:{T}+{HA[len(T) :]}"]


def test_an_engine_that_captures_nothing_is_asked_once_and_left_alone():
    """The engine answers None to a capture it cannot serve (no drafter):
    the later segments of the turn are not asked again."""

    asked: list[object] = []

    class Plain(FakeHooks):
        def prefill(self, cache, token_ids, capture=None):
            self.log.append("prefill")
            asked.append(capture)
            self._advance(cache, len(token_ids))
            return None

    h = Plain(trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert asked == [True, None, None] and h.contexts_seen == [None]


def test_a_cold_retry_captures_again_and_the_decode_gets_the_retrys_context():
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    with pytest.warns(UserWarning, match="retrying cold"):
        pc.generate(STABLE_2, FULL_2, 16)
    # the warm attempt's capture (the delta), then the cold one's (everything)
    assert h.contexts_given == ["context:[1, 2, 3, 4]", "context:[5, 6]", f"context:{STABLE_2}"]
    assert h.contexts_seen[-1] == f"context:{STABLE_2}"


def test_the_drafters_gauges_are_assigned_per_turn_from_the_last_decode():
    """Rounds, drafted, accepted and the context the drafter saw are per-turn
    gauges like the phase timings: assigned after each decode, zeroed with
    the next turn, and the daemon-wide view drops them."""
    from sous.engine.promptcache import without_turn_gauges

    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    h.speculation_value = Speculation(rounds=12, accepted=17, drafted=24, context=2054)
    pc.generate(STABLE_1, FULL_1, 16)
    st = pc.stats()
    assert (st["draft_rounds"], st["drafted_tokens"], st["accepted_tokens"]) == (12, 24, 17)
    assert st["draft_context"] == 2054
    assert not {"draft_rounds", "drafted_tokens", "accepted_tokens", "draft_context"} & set(
        without_turn_gauges(st)
    )
    h.speculation_value = Speculation()
    pc.generate(STABLE_2, FULL_2, 16)
    st = pc.stats()
    assert (st["draft_rounds"], st["drafted_tokens"], st["accepted_tokens"]) == (0, 0, 0)
    assert st["draft_context"] == 0


@pytest.mark.parametrize("trimmable", [True, False])
def test_the_drafters_gauges_follow_every_decode_path(trimmable):
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h)
    h.speculation_value = Speculation(rounds=3, accepted=4, drafted=6, context=9)
    pc.generate(STABLE_1, FULL_1, 16)
    assert pc.stats()["draft_context"] == 9
    # The render that is not a strict prefix of the full prompt decodes cold
    # outside the cache's own run, and still reports its decode's drafter.
    h.speculation_value = Speculation(rounds=1, accepted=0, drafted=2, context=3)
    with pytest.warns(UserWarning, match="not the stable render"):
        pc.generate([7, 8], [9, 9, 9], 16)
    st = pc.stats()
    assert (st["draft_rounds"], st["drafted_tokens"], st["draft_context"]) == (1, 2, 3)


def test_the_kv8_gauges_are_assigned_per_turn_from_the_last_decode():
    """The mirror's state and rows ride on the same Speculation as the
    drafter's counts: assigned after each decode, back to off and 0 with the
    next turn, and dropped from the daemon-wide view, where a max over the
    owners' states would mean nothing. Read per owner, as the turn runner
    reads them."""
    from sous.engine.promptcache import TURN_GAUGES, without_turn_gauges

    assert {"kv8", "kv8_rows"} <= TURN_GAUGES
    me = threading.current_thread()
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    h.speculation_value = Speculation(kv8="capped", kv8_rows=84481)
    pc.generate(STABLE_1, FULL_1, 16)
    st = pc.stats(owner=me)
    assert (st["kv8"], st["kv8_rows"]) == ("capped", 84481)
    assert not {"kv8", "kv8_rows"} & set(without_turn_gauges(pc.stats()))
    h.speculation_value = Speculation()
    pc.generate(STABLE_2, FULL_2, 16)
    st = pc.stats(owner=me)
    assert (st["kv8"], st["kv8_rows"]) == ("off", 0)


def test_the_kv8_gauges_follow_the_decode_with_the_cache_off():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, enabled=False)
    h.speculation_value = Speculation(kv8="served", kv8_rows=40)
    pc.generate(STABLE_1, FULL_1, 16)
    st = pc.stats(owner=threading.current_thread())
    assert (st["kv8"], st["kv8_rows"]) == ("served", 40)


def test_non_trimmable_restores_the_cache_to_the_stable_boundary():
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    assert h.caches[0][0].offset == len(STABLE_1)


def test_non_trimmable_reports_snapshot_bytes():
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    assert pc.stats()["snapshot_bytes"] == 8


def test_divergence_rebuilds_the_cache():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(DIVERGED, DIVERGED_FULL, 16)
    assert len(h.caches) == 2  # an elision rewrote history; start over
    assert pc.stats()["misses"] == 2
    assert pc.stats()["hits"] == 0


# ---- same-turn stable/full mismatch (finding 1) ----------------------------

# A template that rewrites rather than appends for add_generation_prompt=True:
# full_ids shares no prefix relation with stable_ids at all, unlike every
# other fixture in this file where full = stable + a generation suffix.
REWRITTEN_STABLE, REWRITTEN_FULL = [1, 2, 3, 4], [9, 9, 9, 9, 90, 91]


@pytest.mark.parametrize("trimmable", [True, False])
def test_same_turn_mismatch_decodes_whole_prompt_cold_and_warns(trimmable):
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h)
    with pytest.warns(UserWarning, match="prompt cache"):
        assert pc.generate(REWRITTEN_STABLE, REWRITTEN_FULL, 16) == "text"
    assert h.decoded == [REWRITTEN_FULL]  # the whole prompt, not a reuse-sliced suffix
    assert h.prefilled == []  # the guard sits above the trim/state-copy split
    assert pc.stats() == {**_empty_stats(), "misses": 1}


@pytest.mark.parametrize("trimmable", [True, False])
def test_same_turn_mismatch_retains_nothing_so_the_next_turn_is_also_cold(trimmable):
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h)
    with pytest.warns(UserWarning, match="prompt cache"):
        pc.generate(REWRITTEN_STABLE, REWRITTEN_FULL, 16)
    # A well-formed turn follows; nothing from the bad turn was carried into it.
    pc.generate(STABLE_1, FULL_1, 16)
    assert len(h.caches) == 2  # a fresh cache was built, not a reuse of anything
    assert h.prefilled == ([] if trimmable else [STABLE_1])  # the ordinary miss path
    assert pc.stats()["hits"] == 0
    assert pc.stats()["misses"] == 2


def test_disabled_never_reuses_and_never_counts():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, enabled=False)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    assert len(h.caches) == 2
    assert pc.stats() == _empty_stats()
    assert pc.stats()["prefill_seconds"] == 0.0 and pc.stats()["took_len"] == 0


def test_disabled_still_reports_the_drafters_gauges():
    """The drafter runs over the whole prompt when nothing is cached, and
    the turn line reads its rounds off the same gauges as on a cached turn."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, enabled=False)
    h.speculation_value = Speculation(rounds=9, drafted=18, accepted=11, context=40)
    pc.generate(STABLE_1, FULL_1, 16)
    st = pc.stats()
    assert (st["draft_rounds"], st["drafted_tokens"], st["accepted_tokens"]) == (9, 18, 11)
    assert st["draft_context"] == 40 and st["hits"] == 0 and st["misses"] == 0
    h.speculation_value = Speculation()
    pc.generate(STABLE_2, FULL_2, 16)
    assert pc.stats()["draft_rounds"] == 0


def test_disabled_never_reads_stable_ids():
    """LMEngine/VLMEngine.generate skip computing the stable render whenever
    the cache is disabled, and pass `[]` in its place — safe only because the
    disabled branch never looks at `stable_ids` at all. Plant a slot whose
    held prefix `stable_ids` genuinely extends; if the disabled branch ever
    consulted the slots for a reuse decision, this plant would register as a
    bona fide hit. It must instead build a brand new cache and decode the
    whole prompt."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, enabled=False, max_bytes=ROOMY)
    planted = h.new_cache()
    pc._plant(planted, STABLE_1)  # test seam: a turn slot owned by this thread
    pc.generate(STABLE_2, FULL_2, 16)
    assert h.decoded == [FULL_2]
    assert len(h.caches) == 2
    assert pc.stats() == {**_empty_stats(), "slots": 1, "resident_bytes": slot_bytes(planted)}


def test_reset_drops_the_cache_so_the_next_turn_is_cold():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.reset()
    pc.generate(STABLE_2, FULL_2, 16)
    assert len(h.caches) == 2


def test_reset_clears_the_counters():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.reset()
    assert pc.stats() == _empty_stats()


def test_a_warm_failure_retries_cold_once_and_counts_it():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    with pytest.warns(UserWarning, match="prompt cache"):
        assert pc.generate(STABLE_2, FULL_2, 16) == "text"
    assert pc.stats()["cold_retries"] == 1
    assert h.decoded[-1] == FULL_2  # the retry fed the whole prompt


def test_a_cold_failure_is_not_retried():
    h = FakeHooks(trimmable=True, fail_once=True)
    pc = PrefixCache(h)
    with pytest.raises(RuntimeError, match="boom"):
        pc.generate(STABLE_1, FULL_1, 16)
    assert pc.stats()["cold_retries"] == 0


def test_the_cold_retrys_cache_is_adopted_for_the_next_turn():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    with pytest.warns(UserWarning):
        pc.generate(STABLE_2, FULL_2, 16)
    built = len(h.caches)
    # full = stable + the fixed generation suffix, same shape as every other
    # fixture here (finding 1 now rejects a full_ids that isn't that).
    stable_3 = STABLE_2 + [7]
    pc.generate(stable_3, stable_3 + [90, 91], 16)
    assert len(h.caches) == built  # the retry's cache carried forward


def test_a_propagating_failure_leaves_no_cache_behind():
    """A raise mid-stream leaves the cache holding tokens the token record does
    not describe, so the carrier must already be invalid when it propagates."""

    def always_fail(hooks, cache, token_ids, max_tokens):
        raise RuntimeError("boom")

    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)  # a warm cache is now held
    h.decode_impl = always_fail
    with pytest.warns(UserWarning), pytest.raises(RuntimeError):
        pc.generate(STABLE_2, FULL_2, 16)  # warm fails, then the cold retry does
    h.decode_impl = None
    built = len(h.caches)
    pc.generate(STABLE_2, FULL_2, 16)
    assert len(h.caches) == built + 1  # cold again: nothing was carried


def test_a_late_write_back_from_an_abandoned_generation_is_dropped():
    """reset() bumps an epoch, so a stalled thread landing afterwards drops
    itself instead of resurrecting a finished task's cache under the next one."""
    seen = {}

    def resets_midway(hooks, cache, token_ids, max_tokens):
        pc.reset()  # the task ends while this "thread" runs
        seen["reset"] = True
        hooks.decoded.append(list(token_ids))
        return "text"

    h = FakeHooks(trimmable=True, decode_impl=resets_midway)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    assert seen["reset"]
    pc.generate(STABLE_2, FULL_2, 16)
    assert len(h.caches) == 2  # nothing was carried across the reset


def test_a_miss_releases_the_previous_cache_before_the_replacement_is_prefilled():
    """A miss can only happen mid-task once elision has already fired, which
    means the prompt has already exceeded the window — so the previous cache
    is at its largest exactly when this happens (finding 1). If PrefixCache
    kept it referenced while the replacement is prefilled to full size, both
    would be pinned in memory at once, which is exactly the doubling the spec
    promises never happens.

    Proven with a weakref, not gc internals: these fakes have no reference
    cycle, so CPython's refcounting collects an object the instant its last
    reference is dropped — `weak() is None` is a direct, deterministic read
    of "PrefixCache itself holds nothing more", not a hint that needs
    `gc.collect()` to come true.
    """
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)

    # Every other test wants h.caches to keep a full history; this one must
    # not, or that history alone would keep the old cache reachable forever
    # and the weakref would never go dead regardless of the fix under test.
    old_cache = h.caches.pop(0)
    weak = weakref.ref(old_cache[0])
    del old_cache

    seen: dict[str, bool] = {}

    def checks_the_old_cache_is_already_gone(hooks, cache, token_ids, max_tokens):
        seen["released"] = weak() is None
        return "text"

    h.decode_impl = checks_the_old_cache_is_already_gone
    pc.generate(DIVERGED, DIVERGED_FULL, 16)  # no shared prefix with held: a miss
    assert seen["released"] is True


def test_a_late_cold_retry_write_after_reset_does_not_land_on_fresh_counters():
    """The same trick as the cache case above, but for stats (finding 4): a
    stalled "thread" that resets mid-decode and only afterwards raises still
    gets its retry counted somewhere — but `generate` binds `stats =
    self._stats` once at the top and writes through that local for the rest
    of the call, so the write lands on the object this call started with.
    reset()'s fresh replacement, the one the next task's counters actually
    read via pc.stats(), is left untouched."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)  # an ordinary warm-up turn first

    calls = {"n": 0}

    def resets_then_fails_once(hooks, cache, token_ids, max_tokens):
        calls["n"] += 1
        if calls["n"] == 1:
            pc.reset()  # the task ends while this "thread" is still decoding
            raise RuntimeError("stalled")
        hooks.decoded.append(list(token_ids))
        return "text"

    h.decode_impl = resets_then_fails_once
    with pytest.warns(UserWarning, match="prompt cache"):
        pc.generate(STABLE_2, FULL_2, 16)

    assert calls["n"] == 2  # the failure and its retry both really ran
    assert pc.stats() == _empty_stats()  # fresh counters, untouched


# ---- streaming deltas ----------------------------------------------------------


def test_on_delta_reaches_decode_on_every_path():
    from sous.engine.base import Delta

    seen: list[Delta] = []
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16, seen.append)  # cold
    pc.generate(STABLE_2, FULL_2, 16, seen.append)  # warm
    pc.generate(STABLE_2 + [7], FULL_2[:-2] + [7, 90, 91], 16)  # no consumer
    assert seen == [Delta("text", 1, "stop"), Delta("text", 1, "stop")]
    # The cache wraps the callback to count emissions, so decode sees a
    # callable (not the very object) when one was given, and None otherwise.
    assert [cb is not None for cb in h.on_deltas] == [True, True, False]
    disabled = PrefixCache(FakeHooks(trimmable=True), enabled=False)
    disabled.generate(STABLE_1, FULL_1, 16, seen.append)
    assert len(seen) == 3


def test_a_warm_failure_after_streamed_deltas_is_not_retried():
    """A cold retry would replay text the consumer already forwarded; the
    failure is surfaced instead, and the counters say no retry happened."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    h.stream_before_fail = True
    with pytest.raises(RuntimeError, match="not retrying cold"):
        pc.generate(STABLE_2, FULL_2, 16, lambda d: None)
    assert pc.stats()["cold_retries"] == 0
    # The warm attempt raised before FakeHooks recorded it and no cold retry
    # ran: the only decode on record is the first turn's, decode was entered
    # exactly twice, and no replacement cache was ever built.
    assert h.decoded == [FULL_1]
    assert len(h.on_deltas) == 2
    assert len(h.caches) == 1


def test_a_replay_safe_warm_failure_after_streamed_deltas_still_retries_cold():
    """A ReplaySafe on_delta's output never left the process (it is a
    non-streaming turn's accounting-only callback), so — unlike a bare
    callback — its emitted deltas do not forbid the cold retry."""
    from sous.engine.base import ReplaySafe

    seen: list[Delta] = []
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    h.stream_before_fail = True
    with pytest.warns(UserWarning, match="retrying cold"):
        result = pc.generate(STABLE_2, FULL_2, 16, ReplaySafe(seen.append))
    assert result == "text"
    assert pc.stats()["cold_retries"] == 1
    # Both the failed warm attempt's partial delta and the retry's final one
    # reached the callback: nothing about ReplaySafe suppresses delivery, it
    # only tells the cache the deliveries were never forwarded to a client.
    assert seen == [Delta("partial", 1, None), Delta("text", 1, "stop")]


def test_a_warm_failure_before_any_delta_still_retries_cold():
    from sous.engine.base import Delta

    seen: list[Delta] = []
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True  # raises before emitting anything (stream_before_fail stays False)
    with pytest.warns(UserWarning, match="retrying cold"):
        assert pc.generate(STABLE_2, FULL_2, 16, seen.append) == "text"
    assert pc.stats()["cold_retries"] == 1
    assert seen == [Delta("text", 1, "stop")]  # only the retry's delta got out


# ---- thread ownership (issue #34) ------------------------------------------


def test_a_cache_built_on_another_thread_is_a_cold_miss():
    """mlx KV-cache arrays are usable only from the thread whose streams
    created them (issue #34). A cache slot built on thread A must refuse a
    consumer on any other thread rather than let it touch those arrays."""
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h)

    def on_thread_a() -> None:
        pc.generate(STABLE_1, FULL_1, 16)
        pc.generate(STABLE_2, FULL_2, 16)  # strictly extends STABLE_1: reuses

    thread_a = threading.Thread(target=on_thread_a)
    thread_a.start()
    thread_a.join()

    # The slot is populated and owned by thread A: the second call above,
    # still running on thread A, reused the first call's cache.
    assert pc.stats()["hits"] == 1
    assert pc.stats()["reused_tokens"] == len(STABLE_1)

    # From the test's own thread — a different thread than the one that built
    # the cache — call with stable ids that strictly extend the held prefix:
    # the shape that WOULD reuse if thread ownership weren't checked.
    stable_3 = [*STABLE_2, 7, 8]
    full_3 = [*stable_3, 90, 91]
    pc.generate(stable_3, full_3, 16)

    assert pc.stats()["misses"] == 2  # counted as a miss, not a cross-thread hit
    assert pc.stats()["reused_tokens"] == len(STABLE_1)  # unchanged
    assert pc.stats()["cold_retries"] == 0  # cold directly, not via a failed warm attempt
    assert h.prefilled[-1] == stable_3  # the full stable ids, no reuse offset

    # The slot is now owned by the main thread: a further call from here with
    # an extending prefix reuses normally.
    stable_4 = [*stable_3, 9, 10]
    full_4 = [*stable_4, 90, 91]
    pc.generate(stable_4, full_4, 16)
    assert pc.stats()["hits"] == 2


# ---- fork_point ------------------------------------------------------------

HEADER = list(range(FORK_MIN_TOKENS))
BODY = [90_000, 90_001, 90_002]


def test_fork_point_accepts_a_long_header_that_is_a_strict_prefix():
    assert fork_point(HEADER, HEADER + BODY) == len(HEADER)


def test_fork_point_rejects_a_header_that_is_not_a_prefix():
    assert fork_point(HEADER, [1, *HEADER[1:], *BODY]) == 0


def test_fork_point_rejects_a_header_equal_to_the_whole_render():
    # Nothing would be left to prefill after the fork; also an exact match is
    # a miss under reuse_length, so the two rules agree.
    assert fork_point(HEADER, HEADER) == 0


def test_fork_point_rejects_a_short_header():
    short = HEADER[: FORK_MIN_TOKENS - 1]
    assert fork_point(short, short + BODY) == 0


# ---- fork_copy / slot_bytes --------------------------------------------------


def test_fork_copy_gives_the_destination_the_same_offsets_and_state():
    src = [FakeTrimmable(offset=100), FakeRecurrent([FakeArray(1), FakeArray(2)])]
    dst = [FakeTrimmable(), FakeRecurrent()]
    fork_copy(src, dst, copy_array)
    assert cast(FakeTrimmable, dst[0]).offset == 100
    assert cast(FakeRecurrent, dst[1]).state == [FakeArray(1), FakeArray(2)]


def test_fork_copy_detaches_the_recurrent_state():
    arr = FakeArray(1)
    src = [FakeRecurrent([arr, None])]
    dst = [FakeRecurrent()]
    fork_copy(src, dst, copy_array)
    assert dst[0].state[0] is not arr
    assert dst[0].state[1] is None


def test_fork_copy_leaves_the_source_untouched():
    src = [FakeTrimmable(offset=100)]
    fork_copy(src, [FakeTrimmable()], copy_array)
    src[0].offset += 1  # the copy must not alias the source
    assert src[0].offset == 101


def test_fork_copy_carries_a_layers_meta_state_over():
    # mlx rebuilds a layer from the (state, meta_state) pair; a copy that
    # carried only the arrays would come back with the wrong geometry.
    src = [FakeMeta([FakeArray(1)], meta=("4096", "3"))]
    dst = [FakeMeta()]
    fork_copy(src, dst, copy_array)
    assert dst[0].meta_state == ("4096", "3")
    assert dst[0].state == [FakeArray(1)]
    assert dst[0].state[0] is not src[0].state[0]
    # And the source keeps its own: the next conversation forks from it again.
    assert src[0].meta_state == ("4096", "3")
    assert src[0].state == [FakeArray(1)]


def test_fork_copy_handles_a_cache_with_no_meta_state():
    # mlx-lm >= 0.32 dropped `meta_state` and folded the bookkeeping into
    # `state` as plain ints: the copy must carry them as ints, not hand them
    # to copy_array, and must not demand an attribute the class lacks.
    keys, values = FakeArray(1), FakeArray(2)
    src = [FakeLmKV(keys, values, offset=300)]
    dst = [FakeLmKV()]
    fork_copy(src, dst, copy_array)
    assert dst[0].offset == 300
    assert type(dst[0].offset) is int
    assert dst[0].keys == keys and dst[0].keys is not keys
    assert dst[0].values == values and dst[0].values is not values
    assert src[0].keys is keys and src[0].offset == 300


def test_fork_copy_copies_a_nested_state_array_by_array():
    a, b = FakeArray(1), FakeArray(2)
    src = [FakeLmArrays([a, None], left_padding=None, lengths=b)]
    dst = [FakeLmArrays()]
    fork_copy(src, dst, copy_array)
    assert dst[0].cache[0] == a and dst[0].cache[0] is not a
    assert dst[0].cache[1] is None
    assert dst[0].lengths == b and dst[0].lengths is not b
    assert dst[0].left_padding is None
    assert dst[0].cache is not src[0].cache


def test_snapshot_and_restore_handle_a_nested_state():
    a = FakeArray(1)
    layer = FakeLmArrays([a, None])
    snap, nbytes = snapshot([layer], copy_array)
    assert nbytes == a.nbytes
    layer.cache = [FakeArray(9), FakeArray(9)]
    restore([layer], snap, copy_array)
    assert layer.cache[0] == a and layer.cache[0] is not a
    assert layer.cache[1] is None


def test_slot_bytes_sums_every_layer():
    cache = [FakeTrimmable(offset=10), FakeRecurrent([FakeArray(1, nbytes=8), None])]
    assert slot_bytes(cache) == 80 + 8


def test_slot_bytes_tolerates_a_layer_without_nbytes():
    class Bare:
        pass

    assert slot_bytes([Bare(), FakeTrimmable(offset=1)]) == 8


def test_held_bytes_counts_a_padded_layers_share_of_its_buffers():
    # K and V are padded alike, so the offset's share of the capacity is the
    # share of the bytes the tokens hold.
    layer = FakePadded(offset=10)
    assert layer.nbytes == PREFILL_STEP * FakePadded.ROW
    assert held_bytes([layer]) == 10 * FakePadded.ROW
    odd = types.SimpleNamespace(
        offset=3, keys=types.SimpleNamespace(shape=(1, 1, 7, 1)), nbytes=100
    )
    assert held_bytes([odd]) == 100 * 3 // 7


def test_held_bytes_counts_a_layer_the_rule_cannot_read_whole():
    # A recurrent state does not grow with the tokens; an offset beside no
    # padded buffer, or one that is not an int (a batched cache's array),
    # gives nothing to scale, and resident is the conservative side.
    recurrent = FakeRecurrent([FakeArray(1, nbytes=24), None])
    batched = types.SimpleNamespace(
        offset=FakeArray(3), keys=types.SimpleNamespace(shape=(1, 1, 256, 1)), nbytes=100
    )
    assert held_bytes([recurrent]) == 24
    assert held_bytes([FakeTrimmable(offset=10)]) == 80
    assert held_bytes([batched]) == 100


def test_held_bytes_never_counts_more_than_a_layer_holds():
    # A rotating window that wrapped keeps counting tokens past its capacity;
    # every row of it is held.
    wrapped = types.SimpleNamespace(
        offset=5000, keys=types.SimpleNamespace(shape=(1, 1, 256, 1)), nbytes=2048
    )
    assert held_bytes([wrapped]) == 2048


def test_held_bytes_of_an_empty_kv_cache_is_zero():
    layer = FakePadded()
    assert layer.keys is None
    assert held_bytes([layer]) == 0


def test_held_bytes_sums_a_mixed_cache():
    cache = [FakePadded(offset=10), FakeRecurrent([FakeArray(1, nbytes=24), None]), FakePadded()]
    assert held_bytes(cache) == 10 * FakePadded.ROW + 24


# ---- auto_cache_budget -------------------------------------------------------


def test_auto_cache_budget_is_working_set_minus_weights_reserve_and_slack():
    gib = 1 << 30
    got = auto_cache_budget(working_set=52 * gib, active=18 * gib, reserve_bytes=8 * gib)
    assert got == (52 - 18 - 8 - 2) * gib


def test_auto_cache_budget_never_goes_negative():
    gib = 1 << 30
    assert auto_cache_budget(working_set=24 * gib, active=18 * gib, reserve_bytes=8 * gib) == 0


# ---- stats -----------------------------------------------------------------


def test_stats_as_dict_reports_every_counter():
    s = PromptCacheStats(
        hits=2,
        misses=1,
        reused_tokens=900,
        snapshot_bytes=16,
        cold_retries=1,
        fork_hits=1,
        forks=1,
        evictions=3,
        miss_lcp=40,
        pressure_evictions=2,
        retained=2,
        moved=1,
        persists=1,
        restores=2,
        disk_hits=2,
        restore_skips=1,
    )
    assert s.as_dict() == {
        "hits": 2,
        "misses": 1,
        "reused_tokens": 900,
        "snapshot_bytes": 16,
        "cold_retries": 1,
        "fork_hits": 1,
        "forks": 1,
        "evictions": 3,
        "miss_lcp": 40,
        "pressure_evictions": 2,
        "retained": 2,
        "moved": 1,
        "persists": 1,
        "restores": 2,
        "disk_hits": 2,
        "restore_skips": 1,
        "prefilled_tokens": 0,
        "took_len": 0,
        "took_kind": "",
        "bound_lo": 0,
        "bound_hi": 0,
        "probe_seconds": 0.0,
        "prefill_seconds": 0.0,
        "decode_seconds": 0.0,
        "persist_seconds": 0.0,
        "restore_seconds": 0.0,
        "draft_rounds": 0,
        "drafted_tokens": 0,
        "accepted_tokens": 0,
        "draft_context": 0,
        "kv8": "off",
        "kv8_rows": 0,
    }


def test_stats_add_sums_pressure_evictions():
    a = PromptCacheStats(evictions=3, pressure_evictions=1)
    a.add(PromptCacheStats(evictions=2, pressure_evictions=2))
    assert (a.evictions, a.pressure_evictions) == (5, 3)


def test_stats_add_sums_retained_and_moved():
    a = PromptCacheStats(retained=1, moved=2)
    a.add(PromptCacheStats(retained=3, moved=1))
    assert (a.retained, a.moved) == (4, 3)


def test_stats_add_sums_the_counters_and_maxes_the_snapshot_gauge():
    a = PromptCacheStats(hits=1, forks=1, snapshot_bytes=64)
    a.add(PromptCacheStats(hits=2, evictions=4, snapshot_bytes=16))
    assert (a.hits, a.forks, a.evictions) == (3, 1, 4)
    # snapshot_bytes is assigned per turn, not accumulated: folding owners
    # together must report the largest one's copy cost, not 80.
    assert a.snapshot_bytes == 64
    a.add(PromptCacheStats(snapshot_bytes=100))
    assert a.snapshot_bytes == 100


def test_stats_add_maxes_the_miss_lcp_gauge_too():
    # Like snapshot_bytes, miss_lcp is assigned per miss, not accumulated.
    a = PromptCacheStats(miss_lcp=500)
    a.add(PromptCacheStats(miss_lcp=200))
    assert a.miss_lcp == 500
    a.add(PromptCacheStats(miss_lcp=900))
    assert a.miss_lcp == 900


# ---- common_prefix_length ---------------------------------------------------


def test_common_prefix_length_of_identical_lists_is_their_length():
    assert common_prefix_length([1, 2, 3], [1, 2, 3]) == 3


def test_common_prefix_length_stops_at_the_first_difference():
    assert common_prefix_length([1, 2, 3, 4], [1, 2, 9, 4]) == 2


def test_common_prefix_length_is_bounded_by_the_shorter_list():
    assert common_prefix_length([1, 2], [1, 2, 3, 4]) == 2
    assert common_prefix_length([1, 2, 3, 4], [1, 2]) == 2


def test_common_prefix_length_with_an_empty_list_is_zero():
    assert common_prefix_length([], [1, 2]) == 0
    assert common_prefix_length([1, 2], []) == 0


def test_common_prefix_length_differing_at_position_zero_is_zero():
    assert common_prefix_length([5, 2, 3], [1, 2, 3]) == 0


def test_memo_accepts_the_header_slot():
    m = PromptMemo()
    m.put("header", "sys", [1, 2])
    assert m.get("header", "sys") == [1, 2]


def test_memo_accepts_the_tools_slot_independently_of_the_header():
    # Two texts, two slots: in a shared slot the tools text and the header
    # text would evict each other on every cold turn.
    m = PromptMemo()
    m.put("tools", "tools", [1])
    m.put("header", "tools + sys", [1, 2])
    assert m.get("tools", "tools") == [1]
    assert m.get("header", "tools + sys") == [1, 2]


# ---- keyed slots -------------------------------------------------------------

A1, A1_FULL = [1, 2, 3, 4], [1, 2, 3, 4, 90, 91]
A2, A2_FULL = [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 90, 91]
B1, B1_FULL = [7, 8, 9, 10], [7, 8, 9, 10, 90, 91]
B2, B2_FULL = [7, 8, 9, 10, 11], [7, 8, 9, 10, 11, 90, 91]


def test_two_interleaved_conversations_both_reuse():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)  # A's slot survived B's turn
    pc.generate(B2, B2_FULL, 16)
    assert pc.stats()["hits"] == 2
    assert pc.stats()["misses"] == 2
    assert h.decoded[2] == A2_FULL[len(A1) :]
    assert h.decoded[3] == B2_FULL[len(B1) :]
    # each warm turn leaves a copy of its slot for a branch to find and
    # extends the slot's own arrays
    assert len(h.caches) == 4


def test_the_longest_matching_slot_wins():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    short = h.new_cache()
    long = h.new_cache()
    pc._plant(short, A1)
    pc._plant(long, A2)
    a3 = [*A2, 7]
    pc.generate(a3, [*a3, 90, 91], 16)
    assert pc.stats()["reused_tokens"] == len(A2)
    assert h.decoded[-1] == [7, 90, 91]


def test_default_budget_keeps_exactly_one_slot():
    """max_bytes=0 is the constructor default and today's behaviour: at most
    one slot is ever resident, so a second conversation replaces the first."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    assert [s.held for s in pc.slots()] == [B1]
    assert pc.stats()["evictions"] == 1
    pc.generate(A2, A2_FULL, 16)
    assert pc.stats()["misses"] == 3  # A's slot was evicted by B's publish


def test_a_fork_the_turn_selected_survives_the_pre_turn_eviction_pass():
    """The pre-turn cap pass runs after `_take`, and a fork slot stays in the
    map when it is taken — so the pass must protect it. Otherwise the turn
    that decided to reuse the shared slot is the very turn that drops it, and
    no later conversation finds it."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=1)  # tighter than any populated slot
    planted = h.new_cache()
    h._advance(planted, len(A1))  # a fork with real bytes, so it is chargeable
    pc._plant(planted, A1, kind="fork")
    seen: dict = {}

    def look_while_the_turn_runs(hooks, cache, token_ids, max_tokens):
        seen["kinds"] = [s.kind for s in pc.slots()]
        hooks.decoded.append(list(token_ids))
        return "text"

    h.decode_impl = look_while_the_turn_runs
    pc.generate(A2, A2_FULL, 16)
    assert seen["kinds"] == ["fork"]
    assert pc.stats()["fork_hits"] == 1
    # Charged like any slot: the publish pass, which protects only the new
    # turn slot, is what finally evicts it — once, not once before and once
    # after.
    assert pc.stats()["evictions"] == 1
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_a_turn_slot_is_retained_when_the_budget_holds_the_copy():
    """Claude Code branches a running subagent's conversation with progress
    summary calls: the same prefix, a different last turn. A slot the
    extending turn consumed would leave the next real turn nothing to start
    from; with a copy left in its place, both branches start warm."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    s = pc.stats()
    assert (s["hits"], s["retained"], s["moved"], s["reused_tokens"]) == (1, 1, 0, len(A1))
    assert h.decoded[-1] == A2_FULL[len(A1) :]
    original, copy = [c for c in h.caches]
    # The turn extends the original and the copy stays in its place.
    assert cast(FakeTrimmable, original[0]).offset == len(A2)
    assert cast(FakeTrimmable, copy[0]).offset == len(A1)


def test_a_retained_slot_serves_a_branch_and_then_the_real_conversation():
    """real → summary → real → real: the summary call takes A1's slot and
    publishes its own; the real conversation still finds A1's, then its own."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    summary = [*A1, 500]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(summary, [*summary, 90, 91], 16)
    pc.generate(A2, A2_FULL, 16)
    a3 = [*A2, 7]
    pc.generate(a3, [*a3, 90, 91], 16)
    s = pc.stats()
    assert (s["hits"], s["misses"], s["retained"]) == (3, 1, 3)
    assert h.decoded[1] == [500, 90, 91]
    assert h.decoded[2] == A2_FULL[len(A1) :]
    assert h.decoded[3] == [7, 90, 91]


def test_a_turn_slot_is_moved_when_the_budget_cannot_hold_the_copy():
    """The copy is charged before it is allocated, like a fork's: when the
    budget cannot hold it beside the original, the slot is removed and its
    arrays adopted — today's behaviour, and the only path at a budget of 0."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    pc.max_bytes = slot.nbytes  # room for the original, not for a copy beside it
    pc.generate(A2, A2_FULL, 16)
    assert [s.held for s in pc.slots()] == [A2]
    s = pc.stats()
    assert (s["hits"], s["retained"], s["moved"], s["evictions"]) == (1, 0, 1, 0)
    assert len(h.caches) == 1  # no copy: the arrays were adopted
    assert h.decoded[-1] == A2_FULL[len(A1) :]


def test_at_a_budget_of_zero_a_turn_slot_is_always_moved():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)  # max_bytes=0: exactly one slot
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    a3 = [*A2, 7]
    pc.generate(a3, [*a3, 90, 91], 16)
    assert [s.held for s in pc.slots()] == [a3]
    s = pc.stats()
    assert (s["hits"], s["moved"], s["retained"]) == (2, 2, 0)
    assert len(h.caches) == 1


def test_a_failed_turn_slot_copy_falls_back_to_moving_it():
    """A copy failure is an optimization failure: the turn still runs warm,
    on the original arrays, and the slot is moved rather than retained."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="turn-slot copy failed"):
        pc.generate(A2, A2_FULL, 16)
    assert [s.held for s in pc.slots()] == [A2]
    s = pc.stats()
    assert (s["hits"], s["retained"], s["moved"], s["cold_retries"]) == (1, 0, 1, 0)
    assert h.decoded[-1] == A2_FULL[len(A1) :]


def test_the_taken_turn_slot_survives_the_pre_turn_cap_pass():
    """Between the take and the retain-or-move decision the slot is still in
    the map, and a map can be over budget when a turn starts (a slot is never
    evicted by its own publish). The cap pass in that window must not drop
    the very slot the turn chose: its arrays live on in the turn either way,
    so dropping it would count an eviction the conversation never had."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    pc.max_bytes = slot.nbytes - 1  # over budget before the next turn starts
    pc.generate(A2, A2_FULL, 16)
    s = pc.stats()
    assert (s["hits"], s["moved"], s["evictions"]) == (1, 1, 0)
    assert [x.held for x in pc.slots()] == [A2]


def test_the_pressure_valve_can_still_take_a_retained_slot():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    h.pressure_value = KERNEL_PRESSURE_WARN  # one drop per publish, the new slot protected
    pc.generate(A2, A2_FULL, 16)
    assert [s.held for s in pc.slots()] == [A2]
    s = pc.stats()
    assert (s["retained"], s["pressure_evictions"]) == (1, 1)


def test_a_take_that_ends_in_a_move_does_not_charge_the_moved_bytes_against_other_slots():
    """A moved slot's bytes leave the map, so the cap pass for a turn take
    runs after the retain-or-move decision: a budget that holds exactly one
    slot must not evict another conversation's slot to make room for bytes
    that were about to leave anyway."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    (a_slot,) = [s for s in pc.slots() if s.held == A1]
    pc.max_bytes = a_slot.nbytes  # one slot's worth: the copy is refused, so A1's slot is moved
    seen: dict = {}

    def look_while_the_turn_runs(hooks, cache, token_ids, max_tokens):
        seen["held"] = [s.held for s in pc.slots()]
        hooks.decoded.append(list(token_ids))
        return "text"

    h.decode_impl = look_while_the_turn_runs
    pc.generate(A2, A2_FULL, 16)
    assert seen["held"] == [B1]  # A1's slot moved out; B1's was not evicted to make room for it
    assert pc.stats()["moved"] == 1


def test_a_slot_reset_out_of_the_map_after_the_take_is_not_copied():
    """The lock is released between the take and the copy decision, and the
    gateway can retire the owner in that window (`reset(owner)` for a
    generation it abandoned as stalled), emptying its slots. The decision
    re-checks residency under its own lock and refuses the copy: a full copy
    for a publish that will be refused is the wrong answer."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    with pc._lock:
        pc._slots = []  # what reset(owner) does to the map
    assert pc._make_room(slot.nbytes, protect=(slot,), require=slot) is False
    assert pc._make_room(slot.nbytes, protect=(slot,)) is True  # only the residency rule refused


def test_a_take_retires_the_lengths_below_the_slot_it_takes():
    """The lengths below the taken slot are this turn's grandparents: its
    publish would retire them anyway, so they go at the take, and their bytes
    fund the copy — not another conversation's slot, which is what LRU would
    otherwise reach for."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    a3 = [*A2, 7]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)  # retains A1's slot, now the LRU is B1's
    a1, b1, a2 = (next(s for s in pc.slots() if s.held == held) for held in (A1, B1, A2))
    # Room for B1's, A2's and a3's slots — but not with A1's still resident.
    pc.max_bytes = b1.nbytes + a2.nbytes + a2.nbytes * len(a3) // len(A2)
    pc.generate(a3, [*a3, 90, 91], 16)
    assert sorted(s.held for s in pc.slots()) == sorted([B1, A2, a3])
    s = pc.stats()
    assert (s["retained"], s["evictions"]) == (2, 1)  # A1's slot, at a3's take
    assert a1.nbytes > 0  # the object this test holds; the map let go of it


def test_a_miss_beside_another_conversation_drops_nothing():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)  # a miss, with A1's slot in the map
    assert sorted(s.held for s in pc.slots()) == sorted([A1, B1])
    assert pc.stats()["evictions"] == 0


def test_a_copy_the_publish_could_not_keep_beside_the_original_is_not_taken():
    """The slot this turn publishes is the copy plus this turn's tokens, so
    the room the copy needs is forecast at that size: a budget of exactly
    twice the original would fund the copy and then evict the original at
    publish — a full copy paid for nothing. Refused, the turn moves the
    slot, as it would at a budget of 0."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    pc.max_bytes = 2 * slot.nbytes
    pc.generate(A2, A2_FULL, 16)
    assert [s.held for s in pc.slots()] == [A2]
    s = pc.stats()
    assert (s["retained"], s["moved"], s["evictions"]) == (0, 1, 0)
    assert len(h.caches) == 1  # no copy: the arrays were adopted
    # The original beside the slot this turn publishes: that is the copy's price.
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    pc.max_bytes = slot.nbytes + slot.nbytes * len(A2) // len(A1)
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    s = pc.stats()
    assert (s["retained"], s["moved"], s["evictions"]) == (1, 0, 0)


def _asked(pc: PrefixCache, monkeypatch) -> list[int]:
    """The bytes every `_make_room` call of `pc` is asked for, in order."""
    asked: list[int] = []
    real = pc._make_room

    def recording(nbytes, protect=(), *, require=None):
        asked.append(nbytes)
        return real(nbytes, protect, require=require)

    monkeypatch.setattr(pc, "_make_room", recording)
    return asked


def test_the_retained_take_forecasts_the_held_rows_plus_one_decode_step(monkeypatch):
    """The parent's buffers carry the step its decode grew them by, which the
    publish may or may not carry on; the forecast prices only the rows it
    holds, per id, at the ids this turn will hold plus one decode step. The
    room asked of _make_room is that forecast less the padding the swap
    releases (the parent's buffers past its held rows): with the parent at one
    step of buffers, the held ids plus this turn's; a cache that prices no
    padding asks for a step less, floored at nothing."""
    asked: dict[int, list[int]] = {}
    for step in (0, DECODE_KV_STEP):
        h = PaddedHooks(trimmable=True)
        pc = (
            PrefixCache(h, max_bytes=ROOMY, decode_step=step)
            if step
            else PrefixCache(h, max_bytes=ROOMY)
        )
        pc.generate(A1, A1_FULL, 16)
        (slot,) = pc.slots()
        assert slot.nbytes == h.layers * DECODE_KV_STEP * FakePadded.ROW
        assert held_bytes(slot.cache) == h.layers * len(A1) * FakePadded.ROW
        asked[step] = _asked(pc, monkeypatch)
        pc.generate(A2, A2_FULL, 16)
    per_id = h.layers * FakePadded.ROW
    padding = per_id * (DECODE_KV_STEP - len(A1))
    assert asked[DECODE_KV_STEP] == [per_id * (len(A2) + DECODE_KV_STEP) - padding]
    assert asked[DECODE_KV_STEP] == [per_id * (len(A1) + len(A2))]
    assert asked[0] == [max(0, per_id * len(A2) - padding)]


def test_a_padded_parent_is_retained_where_its_scaled_padding_would_force_a_move():
    """Scaled by stable/held, the parent's padding asks for half as much again
    as the parent holds; a budget with room for the parent beside its held
    rows plus a step retains it."""
    h = PaddedHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, decode_step=DECODE_KV_STEP)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    forecast = held_bytes(slot.cache) * (len(A2) + DECODE_KV_STEP) // len(A1)
    assert slot.nbytes * len(A2) // len(A1) > forecast
    pc.max_bytes = slot.nbytes + forecast
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    s = pc.stats()
    assert (s["retained"], s["moved"], s["evictions"]) == (1, 0, 0)


def test_a_budget_that_holds_the_compact_copy_beside_the_publish_retains():
    """After the swap the map keeps the parent's held rows, so the room the
    take needs is the publish beside those rows, not beside the padded
    buffers: a budget exactly that large retains without evicting, where one
    charged for the padded parent would have moved the slot."""
    h = PaddedHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, decode_step=DECODE_KV_STEP)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    held = held_bytes(slot.cache)
    assert held < slot.nbytes
    forecast = -(-held * (len(A2) + DECODE_KV_STEP) // len(A1))
    pc.max_bytes = held + forecast
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    assert next(s for s in pc.slots() if s.held == A1).nbytes == held
    s = pc.stats()
    assert (s["retained"], s["moved"], s["evictions"]) == (1, 0, 0)


def test_a_padded_parents_forecast_evicts_nothing_that_would_have_fit():
    """An over-forecast cannot be undone: what it evicts at the take is gone
    though the publish would have kept it. B1's slot fits beside A1's copy
    and A2's slot, so the take must leave it."""
    h = PaddedHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, decode_step=DECODE_KV_STEP)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    a1, b1 = (next(s for s in pc.slots() if s.held == held) for held in (A1, B1))
    forecast = held_bytes(a1.cache) * (len(A2) + DECODE_KV_STEP) // len(A1)
    pc.max_bytes = a1.nbytes + b1.nbytes + forecast
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, B1, A2])
    s = pc.stats()
    assert (s["retained"], s["evictions"]) == (1, 0)


@pytest.mark.parametrize("trimmable", [True, False])
def test_a_retained_take_leaves_the_compact_copy_and_extends_the_original(trimmable):
    """A fork copy holds exactly its offset's rows while the original carries
    its padding, rows only the conversation that extends it can write into.
    The map keeps the copy, priced at its own size, and the turn extends the
    original, whose spare rows take this turn's tokens without a growth."""
    h = PaddedHooks(trimmable=trimmable)
    pc = PrefixCache(h, max_bytes=ROOMY, decode_step=DECODE_KV_STEP)
    pc.generate(A1, A1_FULL, 16)
    (slot,) = pc.slots()
    original, padded = slot.cache, slot.nbytes
    pc.generate(A2, A2_FULL, 16)
    copy = h.caches[1]
    a1, a2 = (next(s for s in pc.slots() if s.held == held) for held in (A1, A2))
    assert a1 is slot and a1.cache is copy and a1.cache is not original
    assert a1.nbytes == slot_bytes(copy) < padded
    assert [(c.offset, c.capacity) for c in copy if isinstance(c, FakePadded)] == [
        (len(A1), len(A1))
    ] * (h.layers if trimmable else 1)
    assert h.ran_on[-1] is original and a2.cache is original
    layers = [c for c in original if isinstance(c, FakePadded)]
    assert [(c.offset, c.growths) for c in layers] == [(len(A2), 1)] * len(layers)
    assert pc.stats()["resident_bytes"] == a1.nbytes + a2.nbytes


def test_a_branch_after_a_retained_take_copies_the_copy_the_map_kept():
    h = PaddedHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, decode_step=DECODE_KV_STEP)
    summary = [*A1, 500]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    kept = next(s for s in pc.slots() if s.held == A1).cache
    pc.generate(summary, [*summary, 90, 91], 16)
    assert h.decoded[-1] == [500, 90, 91]
    assert h.ran_on[-1] is kept
    a1 = next(s for s in pc.slots() if s.held == A1)
    assert a1.cache is h.caches[-1] and a1.cache is not kept
    assert sorted(x.held for x in pc.slots()) == sorted([A1, A2, summary])
    s = pc.stats()
    assert (s["hits"], s["retained"], s["moved"]) == (2, 2, 0)


def test_a_cold_retry_keeps_the_conversation_at_two_lengths():
    """The warm attempt that took the slot was abandoned and the published
    cache built from nothing — but it is still the next length of the slot
    it took, which is what the two-length rule is about: the slot's copy
    stays for a branch, and the next turn retires it like any predecessor."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    h.fail_once = True
    with pytest.warns(UserWarning, match="retrying cold"):
        pc.generate(A2, A2_FULL, 16)
    assert pc.stats()["cold_retries"] == 1
    assert h.decoded[-1] == A2_FULL  # the retry fed the whole prompt
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    a3 = [*A2, 7]
    a4 = [*a3, 8]
    pc.generate(a3, [*a3, 90, 91], 16)
    pc.generate(a4, [*a4, 90, 91], 16)
    assert sorted(s.held for s in pc.slots()) == sorted([a3, a4])


def test_a_linear_conversation_keeps_only_its_current_and_previous_lengths():
    """Each retained take leaves the predecessor in place; without a bound a
    ten-turn subagent would hold ten copies of itself. Taking a turn slot
    retires the lengths below it, charged to evictions (the budget did not
    ask for it, and neither did pressure)."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    a3 = [*A2, 7]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A1, A2])
    pc.generate(a3, [*a3, 90, 91], 16)
    assert sorted(s.held for s in pc.slots()) == sorted([A2, a3])
    s = pc.stats()
    assert (s["evictions"], s["pressure_evictions"], s["retained"]) == (1, 0, 2)
    assert s["resident_bytes"] == sum(x.nbytes for x in pc.slots())


def test_extending_a_slot_whose_predecessor_already_left_the_map_drops_nothing():
    """a3's take retires A1 and its publish loses A2 to the valve, so by the
    time a4 extends a3 there is nothing below a3 in the map: the ancestor
    lookup must find nothing to drop rather than raising or charging a
    second eviction for a slot that is already gone."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    a3 = [*A2, 7]
    a4 = [*a3, 8]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    h.pressure_value = KERNEL_PRESSURE_WARN  # one unprotected drop per publish
    pc.generate(a3, [*a3, 90, 91], 16)
    # A1 goes at a3's take (the length below the slot it took) and A2 to the
    # valve, as the only slot left once A1 is gone: nothing keeps A2's Slot
    # alive after this call.
    assert [s.held for s in pc.slots()] == [a3]
    gc.collect()
    h.pressure_value = 1  # normal again: a4 must not trigger another drop
    pc.generate(a4, [*a4, 90, 91], 16)
    assert sorted(s.held for s in pc.slots()) == sorted([a3, a4])
    s = pc.stats()
    # `evictions` counts every drop regardless of cause (A1 as a retired
    # length, A2 by the valve); `pressure_evictions` is the subset the valve
    # took. Both are charged once, during a3, and a4 must not add to either:
    # that is what "no double charge" for the already-gone A2 means here.
    assert (s["evictions"], s["pressure_evictions"]) == (2, 1)


def test_a_retired_length_is_freed_not_pinned():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    a3 = [*A2, 7]
    pc.generate(A1, A1_FULL, 16)
    (first,) = pc.slots()
    gone = weakref.ref(first)
    del first
    pc.generate(A2, A2_FULL, 16)
    pc.generate(a3, [*a3, 90, 91], 16)
    gc.collect()
    assert gone() is None


def test_retiring_a_conversations_lengths_never_drops_a_fork():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    pc.generate(C1_NEXT, C1_NEXT_FULL, 16, fork_at=[FORK])
    c1_third = [*C1_NEXT, 702]
    pc.generate(c1_third, [*c1_third, 90, 91], 16, fork_at=[FORK])
    assert [s.held for s in pc.slots() if s.kind == "fork"] == [H]
    assert sorted(s.held for s in pc.slots() if s.kind == "turn") == sorted([C1_NEXT, c1_third])


def test_a_branch_keeps_its_own_slot_until_lru_takes_it():
    """The summary call's slot and the real conversation's next turn both
    extend A1's; neither extends the other, so nothing drops the branch but
    LRU."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    summary = [*A1, 500]
    a3 = [*A2, 7]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(summary, [*summary, 90, 91], 16)
    pc.generate(A2, A2_FULL, 16)
    pc.generate(a3, [*a3, 90, 91], 16)  # its take retires A1's slot, the length below A2's
    assert sorted(s.held for s in pc.slots()) == sorted([summary, A2, a3])


def test_at_a_budget_of_zero_there_is_never_a_length_to_retire():
    """At a budget of 0 nothing is retained, so a take never finds a length
    below its slot and the evictions counter stays what the cap pass makes
    it."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)
    a3 = [*A2, 7]
    pc.generate(A1, A1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)
    pc.generate(a3, [*a3, 90, 91], 16)
    assert pc.stats()["evictions"] == 0


def test_pressure_eviction_never_holds_the_lock_across_a_headroom_call():
    """`headroom()` is an engine call (an mlx memory query on a real engine).
    reset() must never queue behind one: its caller can be the worker's
    `finally` while a stalled generation still runs, and blocking there wedges
    the next task."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, reserve_bytes=1000)
    reading = threading.Event()
    release = threading.Event()

    def blocking_headroom() -> int | None:
        reading.set()
        release.wait(10)
        return 5000  # above the reserve, so nothing is evicted either way

    h.headroom = blocking_headroom  # ty: ignore[invalid-assignment]
    turn = threading.Thread(target=lambda: pc.generate(A1, A1_FULL, 16))
    turn.start()
    assert reading.wait(5)

    done = threading.Event()

    def reset_and_report():
        pc.reset()
        done.set()

    threading.Thread(target=reset_and_report).start()
    assert done.wait(2), "reset() blocked behind the engine's headroom() call"
    release.set()
    turn.join(5)
    assert not turn.is_alive()


def test_slot_count_is_capped():
    from sous.engine.promptcache import MAX_SLOTS

    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    for i in range(MAX_SLOTS + 3):
        stable = [1000 + i, 1]
        pc.generate(stable, [*stable, 90, 91], 16)
    assert len(pc.slots()) == MAX_SLOTS
    assert pc.stats()["evictions"] == 3
    # LRU: the three oldest are the ones gone.
    assert [1000, 1] not in [s.held for s in pc.slots()]
    assert [1000 + MAX_SLOTS + 2, 1] in [s.held for s in pc.slots()]


def test_resident_bytes_track_the_slots():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    expected = sum(slot_bytes(c) for c in h.caches)
    assert pc.stats()["resident_bytes"] == expected
    assert pc.stats()["slots"] == 2


# ---- owners ------------------------------------------------------------------


def _run_on_thread(fn) -> threading.Thread:
    t = threading.Thread(target=fn)
    t.start()
    t.join()
    return t


def test_stats_are_scoped_to_the_owner_thread():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)  # main thread: one miss

    def other():
        pc.generate(B1, B1_FULL, 16)
        pc.generate(B2, B2_FULL, 16)

    t = _run_on_thread(other)
    mine = pc.stats(owner=threading.current_thread())
    assert (mine["hits"], mine["misses"]) == (0, 1)
    # The other thread is dead: its slots are swept and its counters folded
    # into the daemon-wide history rather than lost.
    theirs = pc.stats(owner=t)
    assert (theirs["hits"], theirs["misses"], theirs["slots"]) == (0, 0, 0)
    total = pc.stats()
    assert (total["hits"], total["misses"], total["slots"]) == (1, 2, 1)


def test_reset_with_an_owner_drops_only_that_owners_slots():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    stop = threading.Event()
    started = threading.Event()

    def other():
        pc.generate(B1, B1_FULL, 16)
        started.set()
        stop.wait(5)

    t = threading.Thread(target=other)
    t.start()
    started.wait(5)
    assert pc.stats()["slots"] == 2
    pc.reset(owner=t)
    assert [s.held for s in pc.slots()] == [A1]
    assert pc.stats(owner=t)["misses"] == 0  # folded into history...
    assert pc.stats()["misses"] == 2  # ...not lost
    stop.set()
    t.join(5)
    pc.generate(A2, A2_FULL, 16)  # the surviving owner's slot still reuses
    assert pc.stats(owner=threading.current_thread())["hits"] == 1


def test_a_retired_owners_late_publish_is_refused():
    """The worker retires its session's thread when the task ends; a stalled
    generation on that thread that finishes later must not resurrect a slot."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    me = threading.current_thread()

    def retires_midway(hooks, cache, token_ids, max_tokens):
        pc.reset(owner=me)  # the task ends while this generation runs
        hooks.decoded.append(list(token_ids))
        return "text"

    h.decode_impl = retires_midway
    pc.generate(A1, A1_FULL, 16)
    assert pc.slots() == []
    h.decode_impl = None
    pc.generate(A2, A2_FULL, 16)  # the retired thread is us: still refused
    assert pc.slots() == []
    assert pc.stats()["misses"] == 2


def test_a_dead_owners_slots_are_swept_on_the_next_call():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    _run_on_thread(lambda: pc.generate(B1, B1_FULL, 16))
    # No retire happened; the thread simply exited. Anything it left is
    # unusable (its mlx streams are gone) and must not stay resident.
    assert pc.stats()["slots"] == 0
    assert pc.stats()["misses"] == 1  # history keeps the count


def test_reset_without_an_owner_still_drops_everything_and_bumps_the_epoch():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    _run_on_thread(lambda: pc.generate(B1, B1_FULL, 16))
    pc.reset()
    assert pc.slots() == []
    assert pc.stats() == _empty_stats()


# ---- forks -------------------------------------------------------------------

# Two conversations that share a header long enough to fork, then diverge.
H = list(range(1, FORK_MIN_TOKENS + 1))
FORK = len(H)
C1 = [*H, 501, 502]
C1_FULL = [*C1, 90, 91]
C1_NEXT = [*C1, 503]
C1_NEXT_FULL = [*C1_NEXT, 90, 91]
C2 = [*H, 601, 602, 603]
C2_FULL = [*C2, 90, 91]
C3 = [*H, 701]
C3_FULL = [*C3, 90, 91]


@pytest.mark.parametrize("trimmable", [True, False])
def test_a_cold_turn_forks_at_the_header(trimmable):
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    kinds = sorted((s.kind, s.held) for s in pc.slots())
    assert kinds == [("fork", H), ("turn", C1)]
    assert pc.stats()["forks"] == 1
    # The header was prefilled as its own segment, whatever the layer kinds,
    # because the copy has to be taken exactly at the boundary.
    assert h.prefilled[0] == H
    if trimmable:
        assert h.decoded[0] == C1_FULL[FORK:]  # the rest still fuses into decode
    else:
        assert h.prefilled[1] == C1[FORK:]


def test_the_fork_is_an_independent_copy():
    h = FakeHooks(trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    fork = next(s for s in pc.slots() if s.kind == "fork")
    turn = next(s for s in pc.slots() if s.kind == "turn")
    assert fork.cache is not turn.cache
    assert cast(FakeTrimmable, fork.cache[0]).offset == FORK
    assert cast(FakeTrimmable, turn.cache[0]).offset == len(C1)


def test_a_new_conversation_sharing_the_header_starts_from_the_fork():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    s = pc.stats()
    assert (s["hits"], s["fork_hits"], s["reused_tokens"]) == (1, 1, FORK)
    assert h.decoded[-1] == C2_FULL[FORK:]  # only the tail was fed
    # The fork stayed (copied, not consumed), so a third conversation hits too.
    assert [x.held for x in pc.slots() if x.kind == "fork"] == [H]
    pc.generate(C3, C3_FULL, 16, fork_at=[FORK])
    assert pc.stats()["fork_hits"] == 2
    assert sorted(x.held for x in pc.slots() if x.kind == "turn") == sorted([C1, C2, C3])


def test_a_fork_hit_does_not_fork_again_and_neither_does_a_turn_hit():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])  # fork hit: reuse == fork_at
    pc.generate(C1_NEXT, C1_NEXT_FULL, 16, fork_at=[FORK])  # turn hit: reuse > fork_at
    assert pc.stats()["forks"] == 1
    assert sum(1 for s in pc.slots() if s.kind == "fork") == 1


def test_a_second_conversations_turn_slot_does_not_disturb_the_firsts():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    pc.generate(C1_NEXT, C1_NEXT_FULL, 16, fork_at=[FORK])
    assert pc.stats()["hits"] == 2
    assert h.decoded[-1] == C1_NEXT_FULL[len(C1) :]  # C1's own slot, not the fork


def test_fork_at_zero_never_forks():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16)  # the default
    assert [s.kind for s in pc.slots()] == ["turn"]
    assert h.prefilled == []  # the trimmable path fused as before


def test_fork_at_past_the_render_is_ignored():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[len(C1) + 5])
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_a_cold_retry_still_forks():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    # Consume the fork so the next turn's warm attempt has reuse == fork_at
    # (no fork wanted), then fail it: the cold retry prefills from 0 and the
    # header is on its way past the boundary again — but a fork with those
    # ids already exists, so none is added.
    h.fail_once = True
    with pytest.warns(UserWarning, match="retrying cold"):
        pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    assert pc.stats()["forks"] == 1
    assert pc.stats()["cold_retries"] == 1


def _fail_next_copy(h: FakeHooks) -> None:
    """Make the very next array copy raise, once. The first copy any turn
    takes is the one a test aims at — a taken slot's on a warm turn, a
    fork's on a cold one; snapshot's, on the non-trimmable path, comes after
    both."""

    def impl(hooks, a):
        hooks.copy_impl = None
        raise RuntimeError("out of memory")

    h.copy_impl = impl


@pytest.mark.parametrize("trimmable", [True, False])
def test_a_failed_fork_copy_degrades_to_a_turn_without_one(trimmable):
    """The fork is an optimization on a turn that is already prefilled to the
    boundary: losing it must cost the fork, not the generation. `reuse` is 0
    on the forking path, and generate re-raises rather than retrying there."""
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h, max_bytes=ROOMY)
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="fork copy failed"):
        assert pc.generate(C1, C1_FULL, 16, fork_at=[FORK]) == "text"
    assert pc.stats()["forks"] == 0
    # The turn slot still lands, and the decode continued from the boundary
    # exactly as it would have if the fork had been refused for budget.
    assert [(s.kind, s.held) for s in pc.slots()] == [("turn", C1)]
    assert h.prefilled[0] == H
    if trimmable:
        assert h.decoded[-1] == C1_FULL[FORK:]
    else:
        assert h.prefilled[1] == C1[FORK:]


def test_a_failed_fork_clone_prefills_cold_and_leaves_the_fork_resident():
    """Cloning a resident fork on a hit is the warm optimization, and nothing
    has been emitted when it runs — so a failure is a miss, not a failed
    turn, and the slot the next conversation wants is untouched."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    before = pc.stats()
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="fork clone failed"):
        assert pc.generate(C2, C2_FULL, 16, fork_at=[FORK]) == "text"
    after = pc.stats()
    assert after["hits"] == before["hits"]
    assert after["fork_hits"] == before["fork_hits"]
    assert after["misses"] == before["misses"] + 1
    assert h.decoded[-1] == C2_FULL  # the whole prompt, cold
    assert [s.held for s in pc.slots() if s.kind == "fork"] == [H]
    # And the fork is still usable: a third conversation clones it.
    pc.generate(C3, C3_FULL, 16, fork_at=[FORK])
    assert pc.stats()["fork_hits"] == before["fork_hits"] + 1


def test_a_failed_fork_clone_measures_its_own_miss():
    """The lcp scan used to run only when the lookup found nothing, so a fork
    whose copy then failed kept an earlier miss's reading — and the turn line
    placed the divergence wherever that stale number fell."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    other = [*H[:100], 99999, *H[101:], 801]
    pc.generate(other, [*other, 90, 91], 16)
    assert pc.stats()["miss_lcp"] == 100
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="fork clone failed"):
        pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    assert pc.stats()["miss_lcp"] == FORK  # the render matched the whole fork


def test_a_fork_is_not_taken_when_the_fork_exists_but_this_turn_missed_it():
    """Owner filter: a fork owned by another thread is invisible, so this
    thread forks its own. The two coexist under different owners."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    _run_on_thread(lambda: pc.generate(C1, C1_FULL, 16, fork_at=[FORK]))
    # that thread is dead: swept. Plant instead, on a live helper thread.
    stop = threading.Event()
    ready = threading.Event()

    def holder():
        pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
        ready.set()
        stop.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    ready.wait(5)
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])  # main thread: a miss, forks its own
    assert pc.stats(owner=threading.current_thread())["forks"] == 1
    assert pc.stats(owner=t)["forks"] == 1
    stop.set()
    t.join(5)


def _probe(value: int, calls: list[int]):
    """A fork probe like the engines': it costs renders and a tokenize, so the
    count of calls is what these tests are about."""

    def probe() -> list[int]:
        calls.append(value)
        return [value]

    return probe


def test_a_callable_fork_at_is_resolved_once_on_a_cold_miss():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    calls: list[int] = []
    pc.generate(C1, C1_FULL, 16, fork_at=_probe(FORK, calls))
    assert calls == [FORK]
    assert sorted((s.kind, s.held) for s in pc.slots()) == [("fork", H), ("turn", C1)]


def test_a_callable_fork_at_is_resolved_on_a_turn_hit_and_forks_nothing():
    """Warm turns resolve the probe now (see _fork_boundaries): with two
    boundaries, a turn that started at another session's tools fork has to
    learn its own header. A turn-slot hit is past every boundary, so the
    answer is dropped whole."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    calls: list[int] = []
    pc.generate(C1_NEXT, C1_NEXT_FULL, 16, fork_at=_probe(FORK, calls))
    assert calls == [FORK]
    assert pc.stats()["forks"] == 1
    assert h.prefilled == [H]  # only the cold turn ever stopped at the boundary


def test_a_callable_fork_at_is_resolved_on_a_fork_hit_and_forks_nothing_new():
    # The header is already inside this turn's cache and no layer rewinds to
    # it: the one boundary the probe answers is `reuse` itself, and is dropped.
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    calls: list[int] = []
    pc.generate(C2, C2_FULL, 16, fork_at=_probe(FORK, calls))
    assert pc.stats()["fork_hits"] == 1
    assert calls == [FORK]
    assert pc.stats()["forks"] == 1


def test_a_callable_fork_at_is_not_resolved_without_a_budget():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)  # max_bytes=0: the single-slot default forks nothing
    calls: list[int] = []
    pc.generate(C1, C1_FULL, 16, fork_at=_probe(FORK, calls))
    assert calls == []
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_a_failing_fork_probe_warns_and_leaves_the_turn_alone():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)

    def probe() -> list[int]:
        # What the default model's chat template does to a render it refuses.
        raise ValueError("No user query found in messages.")

    with pytest.warns(UserWarning, match="fork probe"):
        assert pc.generate(C1, C1_FULL, 16, fork_at=probe) == "text"
    assert pc.stats()["forks"] == 0
    assert [s.kind for s in pc.slots()] == ["turn"]
    assert h.prefilled == []  # no stop at a boundary: the trimmable path fused


# ---- forks at more than one boundary ----------------------------------------
#
# What Claude Code sessions look like to the gateway once the template renders
# the tool block before the client's system text: every session presenting one
# tool set shares the tool block T; each session adds its own system text (HA,
# HB — they differ at a per-session path); each subagent adds its brief.
T = list(range(1, FORK_MIN_TOKENS + 1))  # the tool block: one tool set
TOOLS_AT = len(T)
HA = [*T, 8001, 8002]  # session A's header: the tools, then its system text
HB = [*T, 8101, 8102, 8103]  # session B's header: a different system text
BOUNDS_A = [TOOLS_AT, len(HA)]
BOUNDS_B = [TOOLS_AT, len(HB)]
AX1, AX1_FULL = [*HA, 501, 502], [*HA, 501, 502, 90, 91]  # session A, subagent 1, turn 1
AX1_NEXT, AX1_NEXT_FULL = [*AX1, 503], [*AX1, 503, 90, 91]  # ... its turn 2
AX2, AX2_FULL = [*HA, 601], [*HA, 601, 90, 91]  # session A, subagent 2
BX1, BX1_FULL = [*HB, 701, 702], [*HB, 701, 702, 90, 91]  # session B, subagent 1
BX2, BX2_FULL = [*HB, 801], [*HB, 801, 90, 91]  # session B, subagent 2


@pytest.mark.parametrize("trimmable", [True, False])
def test_a_cold_turn_forks_at_every_boundary_ascending(trimmable):
    h = FakeHooks(trimmable=trimmable)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    kinds = sorted((s.kind, s.held) for s in pc.slots())
    assert kinds == [("fork", T), ("fork", HA), ("turn", AX1)]
    assert pc.stats()["forks"] == 2
    # One prefill segment per boundary, in order, whatever the layer kinds:
    # each copy has to be taken exactly at its boundary.
    assert h.prefilled[:2] == [T, HA[TOOLS_AT:]]
    if trimmable:
        assert h.decoded[0] == AX1_FULL[len(HA) :]  # the rest still fuses into decode
    else:
        assert h.prefilled[2] == AX1[len(HA) :]


def test_a_turn_warm_at_the_tools_fork_still_forks_at_its_own_header():
    """Session B's first turn starts from session A's tools fork. Under the
    one-boundary rule ("a warm turn never forks") it would publish nothing and
    B's second subagent would reuse the tool block instead of B's whole
    header. It must publish B's header fork."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    s = pc.stats()
    assert (s["fork_hits"], s["forks"]) == (1, 3)
    assert sorted(x.held for x in pc.slots() if x.kind == "fork") == sorted([T, HA, HB])
    # B prefilled only its own system text before the copy, then decoded its brief.
    assert h.prefilled[-1] == HB[TOOLS_AT:]
    assert h.decoded[-1] == BX1_FULL[len(HB) :]


def test_a_turn_warm_at_the_header_fork_forks_nothing():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    pc.generate(AX2, AX2_FULL, 16, fork_at=BOUNDS_A)  # same session: header-fork hit
    pc.generate(AX1_NEXT, AX1_NEXT_FULL, 16, fork_at=BOUNDS_A)  # turn-slot hit
    s = pc.stats()
    assert (s["hits"], s["fork_hits"], s["forks"]) == (2, 1, 2)
    assert h.decoded[-2] == AX2_FULL[len(HA) :]
    assert h.decoded[-1] == AX1_NEXT_FULL[len(AX1) :]


def test_a_second_session_starts_from_the_tools_fork_and_its_next_subagent_from_its_header():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    before = pc.stats()["reused_tokens"]
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert pc.stats()["reused_tokens"] - before == TOOLS_AT
    before = pc.stats()["reused_tokens"]
    pc.generate(BX2, BX2_FULL, 16, fork_at=BOUNDS_B)
    assert pc.stats()["reused_tokens"] - before == len(HB)
    assert pc.stats()["fork_hits"] == 2


# ---- forks on disk: the write ----------------------------------------------


def test_a_cold_turn_persists_the_lowest_boundary_from_the_live_cache_before_the_copy():
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert list(s.files) == [tuple(T)]  # the tools boundary only, never the header
    assert s.persist_calls == [(T, "tools")]
    ids, offsets = h.persist_calls[0]
    assert ids == T and offsets == [TOOLS_AT] * 2  # the live cache, at the boundary
    # the working cache, the prefill to the boundary, the write, THEN the
    # resident copy's allocation
    assert h.log[:4] == ["new_cache", "prefill", "persist", "new_cache"]
    st = pc.stats()
    assert (st["persists"], st["forks"]) == (1, 2)  # both resident forks still made
    # The store is handed the estimate of the live cache at the boundary.
    assert s.expected_bytes_calls == [fork_file_bytes([FakeTrimmable(TOOLS_AT)] * h.layers, len(T))]


def test_a_second_turn_skips_the_write_and_touches_the_file():
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    # A different session, same tools: warm from the resident fork, and the
    # boundary loop no longer enters for the tools boundary at all.
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert len(s.persist_calls) == 1
    assert s.touched == [T]
    assert pc.stats()["persists"] == 1


def test_a_turn_warm_at_its_header_fork_still_touches_the_tools_file():
    """The tools file belongs to a fork that is resident and never restored,
    so nothing else refreshes it; without the touch it is the oldest file in
    the store and the first the LRU takes."""
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    pc.generate(AX2, AX2_FULL, 16, fork_at=BOUNDS_A)  # warm at HA, above the tools boundary
    assert s.touched == [T]


def test_a_single_header_boundary_is_persisted_as_the_header():
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    assert s.persist_calls == [(H, "header")]


@pytest.mark.parametrize("trimmable", [True, False])
def test_at_budget_zero_the_file_is_written_and_no_fork_is_resident(trimmable):
    """A machine that cannot hold a resident fork still gets the disk copy:
    the probe resolves, the turn stops at the boundary, the live cache is
    written, and no copy is charged."""
    h = FakeHooks(trimmable=trimmable)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=0, store=s)
    resolved = []

    def probe():
        resolved.append(True)
        return BOUNDS_A

    pc.generate(AX1, AX1_FULL, 16, fork_at=probe)
    assert resolved == [True]
    assert list(s.files) == [tuple(T)]
    assert [x.kind for x in pc.slots()] == ["turn"]
    st = pc.stats()
    assert (st["persists"], st["forks"], st["bound_lo"], st["bound_hi"]) == (
        1,
        0,
        TOOLS_AT,
        len(HA),
    )
    assert h.prefilled[0] == T  # stopped at the boundary to write


def test_without_a_store_budget_zero_still_resolves_no_probe():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=0)
    resolved = []

    def probe():
        resolved.append(True)
        return BOUNDS_A

    pc.generate(AX1, AX1_FULL, 16, fork_at=probe)
    assert resolved == []


def test_a_raising_persist_hook_does_not_fail_a_cold_turn():
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)

    def boom(hooks, cache, path, ids, metadata):
        raise OSError("disk")

    h.persist_impl = boom
    with pytest.warns(UserWarning, match="fork persist failed"):
        assert pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A) == "text"
    assert pc.stats()["persists"] == 0
    assert pc.stats()["forks"] == 2  # the resident forks were still taken


def test_a_store_that_refuses_counts_nothing():
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    s.refuse_persist = True
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert pc.stats()["persists"] == 0 and h.persist_calls == []
    assert s.persist_calls == [(T, "tools")]  # asked, and refused


def test_persist_time_is_its_own_gauge_not_prefill_time(clock):
    class WritingHooks(TimedHooks):
        def persist(self, cache, path, ids, metadata):
            self.clock.advance(3.0)
            super().persist(cache, path, ids, metadata)

    h = WritingHooks(clock, trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY, store=FakeStore())
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    st = pc.stats()
    assert st["persist_seconds"] == pytest.approx(3.0)
    # three prefill segments (to T, to HA, the rest) at 2 s each; the write is not in it
    assert st["prefill_seconds"] == pytest.approx(6.0)
    assert st["decode_seconds"] == pytest.approx(5.0)


def test_a_retired_owner_still_persists_though_its_fork_is_refused():
    """Retirement exists because the arrays live on a dead thread's streams;
    a file has no thread. The stall path's reset must not lose the write."""
    h = FakeHooks(trimmable=True)
    s = FakeStore()
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    original = h.prefill

    def prefill(cache, token_ids, capture=None):
        context = original(cache, token_ids, capture)
        pc.reset(threading.current_thread())  # the endpoint retiring this session
        return context

    h.prefill = prefill  # ty: ignore[invalid-assignment]
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert list(s.files) == [tuple(T)]
    assert pc.slots() == []  # every publish refused


def test_a_turn_starting_exactly_at_a_boundary_republishes_a_missing_fork():
    """A fork lost to a pressure eviction, or one a disk restore started at,
    is rebuilt through the existing charged path: the prefill to the
    boundary is empty and the copy is taken from the live cache."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    at_header = h.new_cache()
    h._advance(at_header, len(HA))
    pc._plant(at_header, HA)  # a turn slot standing exactly at the header boundary
    pc.generate(AX2, AX2_FULL, 16, fork_at=BOUNDS_A)  # takes it: reuse == len(HA)
    assert [x.held for x in pc.slots() if x.kind == "fork"] == [HA]
    assert h.prefilled[0] == []  # an empty stop at the boundary
    st = pc.stats()
    assert (st["forks"], st["retained"]) == (1, 1)


def test_equal_out_of_range_and_short_boundaries_are_dropped():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    given = [len(HA), TOOLS_AT, TOOLS_AT, 0, 10, len(AX1), len(AX1) + 5, -1]
    pc.generate(AX1, AX1_FULL, 16, fork_at=given)
    kinds = sorted((s.kind, s.held) for s in pc.slots())
    assert kinds == [("fork", T), ("fork", HA), ("turn", AX1)]
    assert h.prefilled[:2] == [T, HA[TOOLS_AT:]]  # ascending, whatever order was given


def test_the_probe_is_resolved_on_warm_turns_too():
    """Two boundaries make the warm-turn probe worth its renders: it is how a
    session whose first turn started at another session's tools fork gets a
    header fork of its own."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    calls: list[list[int]] = []

    def probe(bounds: list[int]):
        def run() -> list[int]:
            calls.append(bounds)
            return bounds

        return run

    pc.generate(AX1, AX1_FULL, 16, fork_at=probe(BOUNDS_A))  # cold
    pc.generate(BX1, BX1_FULL, 16, fork_at=probe(BOUNDS_B))  # warm at the tools fork
    pc.generate(AX1_NEXT, AX1_NEXT_FULL, 16, fork_at=probe(BOUNDS_A))  # warm at a turn slot
    assert calls == [BOUNDS_A, BOUNDS_B, BOUNDS_A]
    assert pc.stats()["forks"] == 3


def test_a_budget_for_one_copy_skips_the_second_boundary_rather_than_evicting_into_it():
    """The second copy of a cold turn is charged with the first protected: a
    budget with room for exactly one fork copy publishes the tools copy (the
    one every later session can use) and never allocates the header copy at
    all. Without the protection LRU would pick the tools fork — the only
    evictable slot — evict it, and publish the header fork instead. The turn
    slot's own publish then takes the budget for itself and evicts the tools
    copy in turn, exactly as in 3a — not what this test is about, but the
    trailing assertion below says so."""
    seen: list[list[list[int]]] = []
    h = FakeHooks(trimmable=True)
    h.on_new_cache = lambda: seen.append([s.held for s in pc.slots() if s.kind == "fork"])
    pc = PrefixCache(h, max_bytes=len(HA) * 8 * 2)  # exactly the header copy, two layers
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert pc.stats()["forks"] == 1
    # Two allocations only — the turn's own cache and the tools copy. No
    # header copy was allocated, let alone evicted into.
    assert len(h.caches) == 2
    assert seen == [[], []]
    assert h.prefilled[:2] == [T, HA[TOOLS_AT:]]  # the turn still stopped at both
    # The turn slot's own publish then takes the budget for itself, exactly as
    # in 3a: a turn slot that alone exceeds the budget lands protected and
    # evicts what it can. Not this test's subject, but say what happens.
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_a_copy_that_cannot_fit_beside_this_turns_forks_evicts_nothing():
    """_make_room's up-front check, not its eviction loop, is what refuses
    the header copy here. P1 and Q1 are two ordinary turn slots — 4 tokens
    (64 bytes) and 2 tokens (32 bytes) — and neither is a prefix of AX1, so
    this really is the cold miss the name implies, not a warm hit on either
    of them. Funding the tools copy (TOOLS_AT * 16 bytes) against a budget of
    len(HA) * 16 needs exactly one eviction: P1, the LRU slot. That leaves Q1
    resident (32 bytes: 32 + TOOLS_AT * 16 is exactly the budget), and the
    header copy's own price then puts it over budget beside the protected
    tools copy no matter what else is evicted — so the fix means Q1 survives
    the header attempt too. It does not survive the turn, though: AX1's own
    turn slot (2 tokens past HA) alone exceeds the budget, and *its* publish
    evicts everything else regardless of what happened at the header
    boundary — so a total eviction count read only once the whole turn is
    done would be the same either way (3, either order). `decode_impl` reads
    the map after the boundary loop but before that publish, which is the
    one point the two codepaths actually differ."""
    P1, P1_FULL = [901, 902, 903, 904], [901, 902, 903, 904, 90, 91]
    Q1, Q1_FULL = [911, 912], [911, 912, 90, 91]
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(P1, P1_FULL, 16)  # a turn slot: 4 tokens * 8 bytes * 2 layers = 64 bytes
    pc.generate(Q1, Q1_FULL, 16)  # another: 2 tokens * 8 bytes * 2 layers = 32 bytes
    pc.max_bytes = (
        len(HA) * 8 * 2
    )  # exactly the header copy; the tools copy (TOOLS_AT * 16) is smaller

    checkpoint: dict = {}

    def snapshot_before_the_turn_slot_publishes(hooks, cache, token_ids, max_tokens):
        checkpoint["evictions"] = pc.stats()["evictions"]
        checkpoint["forks"] = sorted(s.held for s in pc.slots() if s.kind == "fork")
        checkpoint["turns"] = sorted(s.held for s in pc.slots() if s.kind == "turn")
        hooks.decoded.append(list(token_ids))
        return "text"

    h.decode_impl = snapshot_before_the_turn_slot_publishes
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)

    assert pc.stats()["forks"] == 1
    # With the pre-check: one eviction (P1, funding the tools copy), and Q1
    # is still resident when the header boundary's own _make_room refuses up
    # front. Without it — verified by temporarily deleting the pre-check's
    # two lines (the `protected_bytes` computation and its early `return
    # False`) — the header attempt's eviction loop finds Q1 still evictable
    # and drops it too, for a copy that could never have fit regardless: two
    # evictions at this checkpoint, not one, even though the header copy is
    # refused either way.
    assert checkpoint["evictions"] == 1
    assert checkpoint["forks"] == [T]
    assert checkpoint["turns"] == [Q1]
    # By the end of the turn, AX1's own oversized turn slot has evicted both
    # of the above (see the docstring) — not a fix-discriminating count, but
    # the final state is still worth pinning.
    assert pc.stats()["evictions"] == 3
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_three_tool_sets_forks_coexist_under_a_budget_that_holds_them():
    U = list(range(20001, 20001 + FORK_MIN_TOKENS))  # a second tool set (general-purpose)
    HU = [*U, 8201]
    UX1, UX1_FULL = [*HU, 901, 902], [*HU, 901, 902, 90, 91]
    V = list(range(30001, 30001 + FORK_MIN_TOKENS))  # a third (general-purpose, deferred tools)
    HV = [*V, 8301, 8302]
    VX1, VX1_FULL = [*HV, 911], [*HV, 911, 90, 91]
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    pc.generate(UX1, UX1_FULL, 16, fork_at=[len(U), len(HU)])
    pc.generate(VX1, VX1_FULL, 16, fork_at=[len(V), len(HV)])
    forks = sorted(s.held for s in pc.slots() if s.kind == "fork")
    assert forks == sorted([T, HA, HB, U, HU, V, HV])
    assert pc.stats()["forks"] == 7
    assert pc.stats()["evictions"] == 0


def test_across_turns_the_least_recently_used_fork_goes_first():
    """Protection is within a turn only. Across turns LRU decides as in 3a: an
    earlier session's header fork, untouched since, goes before the tools
    fork the current turn just started from."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)  # touches T, adds HB
    # One byte short of everything resident: the next turn evicts, LRU first.
    pc.max_bytes = pc.stats()["resident_bytes"] - 1
    pc.generate(BX2, BX2_FULL, 16, fork_at=BOUNDS_B)  # hits HB (touched), adds a turn slot
    held = [s.held for s in pc.slots()]
    assert HA not in held  # session A's header fork: the oldest untouched slot
    assert AX1 not in held  # then session A's finished conversation
    assert T in held and HB in held
    assert pc.stats()["evictions"] == 2


def test_a_failed_copy_at_one_boundary_still_forks_at_the_next():
    """A copy failure at one boundary must not block the next: each boundary
    is charged and published independently, so a lost tools copy still lets
    the header copy land."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="fork copy failed"):
        pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert pc.stats()["forks"] == 1
    forks = [s for s in pc.slots() if s.kind == "fork"]
    assert [s.held for s in forks] == [HA]
    assert h.prefilled[:2] == [T, HA[TOOLS_AT:]]


def test_a_failed_copy_at_the_second_boundary_leaves_the_first_fork_resident():
    """The companion to the test above, but for what a failed copy leaves
    behind rather than for per-boundary isolation. With max_bytes=ROOMY
    nothing is ever evicted for budget here, protected or not, so this
    proves something narrower: a failed second copy leaves the map
    untouched — the first fork (the tools copy) stays resident, nothing is
    evicted, and the turn just continues. Two trimmable layers means a fork
    copy is exactly two copy_array calls (one array per layer), so the third
    call overall is the header copy's first array — fail it there, after
    the tools copy already landed."""
    calls = 0

    def impl(hooks, a):
        nonlocal calls
        calls += 1
        if calls == 3:
            hooks.copy_impl = None
            raise RuntimeError("out of memory")
        return copy_array(a)

    h = FakeHooks(trimmable=True)
    h.copy_impl = impl
    pc = PrefixCache(h, max_bytes=ROOMY)
    with pytest.warns(UserWarning, match="fork copy failed"):
        pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert pc.stats()["forks"] == 1
    # The first fork (the tools copy) is still resident and nothing was
    # evicted: _run's `finally` clears only its own `copy`/`slot` locals when
    # the second copy fails, never anything the map already holds.
    assert [s.held for s in pc.slots() if s.kind == "fork"] == [T]
    assert pc.stats()["evictions"] == 0
    assert h.prefilled[:2] == [T, HA[TOOLS_AT:]]


# ---- budget ------------------------------------------------------------------


def _bytes_of(pc: PrefixCache, held) -> int:
    return next(s.nbytes for s in pc.slots() if s.held == held)


def test_the_byte_budget_evicts_least_recently_used_first():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    one = _bytes_of(pc, A1)
    # Room for exactly two turn slots of this size, then a third arrives.
    pc.max_bytes = 2 * one + 1
    pc.generate([20, 21, 22, 23], [20, 21, 22, 23, 90, 91], 16)
    assert [s.held for s in pc.slots()] == [B1, [20, 21, 22, 23]]
    assert pc.stats()["evictions"] == 1


def test_a_hit_refreshes_the_slots_recency():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    pc.generate(A2, A2_FULL, 16)  # A is now the most recent
    pc.max_bytes = _bytes_of(pc, A2) + _bytes_of(pc, B1) - 1  # room for one
    pc.generate([20, 21], [20, 21, 90, 91], 16)
    assert B1 not in [s.held for s in pc.slots()]
    assert A2 in [s.held for s in pc.slots()]


def test_the_slot_just_published_is_never_evicted_by_its_own_publish():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=1)  # nothing fits
    pc.generate(A1, A1_FULL, 16)
    assert [s.held for s in pc.slots()] == [A1]
    pc.generate(A2, A2_FULL, 16)
    assert pc.stats()["hits"] == 1  # the protected slot was there to be reused


def test_a_fork_is_charged_and_can_be_evicted_like_any_slot():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    fork_bytes = _bytes_of(pc, H)
    assert fork_bytes == FORK * 8 * 2  # two trimmable layers at the boundary
    assert pc.stats()["resident_bytes"] == fork_bytes + _bytes_of(pc, C1)
    pc.max_bytes = 0
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])  # hits the fork, then evicts it
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_the_default_budget_refuses_the_fork_before_it_splits_the_prefill():
    """max_bytes 0 is the pre-3a single-slot behaviour, and a fork is a second
    copy of the header's KV: with no budget to charge it to, the turn must not
    even stop at the boundary."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h)  # the constructor default
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    assert len(h.caches) == 1  # the turn's own, and nothing else
    assert pc.stats()["forks"] == 0
    assert h.prefilled == []  # no boundary split: the trimmable path fused as before
    assert [s.kind for s in pc.slots()] == ["turn"]


def test_a_fork_larger_than_the_whole_budget_is_never_copied():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=FORK * 8 * 2 - 1)  # a byte short of the copy
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    assert len(h.caches) == 1
    assert pc.stats()["forks"] == 0
    # The turn slot is protected by its own publish, so it lands even though it
    # too is over budget.
    assert [s.held for s in pc.slots()] == [C1]


def test_the_fork_copy_makes_room_before_it_is_allocated():
    """The copy is charged first, not after: allocating it and then evicting
    would put both on the machine at once."""
    x1, x1_full = [901, 902, 903, 904], [901, 902, 903, 904, 90, 91]
    y1, y1_full = [911, 912, 913, 914], [911, 912, 913, 914, 90, 91]
    seen: list[list[list[int]]] = []
    h = FakeHooks(trimmable=True)
    h.on_new_cache = lambda: seen.append([s.held for s in pc.slots()])
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(x1, x1_full, 16)
    pc.generate(y1, y1_full, 16)
    # Room for the fork copy plus exactly one of the two resident slots.
    pc.max_bytes = _bytes_of(pc, x1) + FORK * 8 * 2
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    assert pc.stats()["forks"] == 1
    # The last allocation is the copy, and by then the LRU slot was already gone.
    assert seen == [[], [x1], [x1, y1], [y1]]


def test_pressure_evicts_until_headroom_covers_the_reserve():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, reserve_bytes=1000)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    readings = iter([100, 100, 5000])  # below reserve until two slots go

    h.headroom = lambda: next(readings)  # ty: ignore[invalid-assignment]
    pc.generate([20, 21], [20, 21, 90, 91], 16)
    assert [s.held for s in pc.slots()] == [[20, 21]]  # both older slots gone
    assert pc.stats()["evictions"] == 2
    assert pc.stats()["pressure_evictions"] == 2  # the valve, not the cap


def test_pressure_never_evicts_the_slot_just_published():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, reserve_bytes=1000)
    h.headroom_value = 0  # permanently short
    pc.generate(A1, A1_FULL, 16)
    assert [s.held for s in pc.slots()] == [A1]


def test_unknown_headroom_skips_the_pressure_check():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY, reserve_bytes=1 << 60)
    h.headroom_value = None
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    assert pc.stats()["slots"] == 2


# ---- miss diagnostics: lcp ---------------------------------------------------
#
# On a miss, how far the new render agreed with the closest slot this owner
# holds — the number that says WHERE two Claude Code renders diverged (inside
# the tool block: the tool array differs; after it: the system text differs
# and no tools fork was resident) without logging a single token id.


def test_a_miss_records_the_longest_common_prefix_with_this_owners_slots():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)  # forks at T and HA, turn slot AX1
    # A render whose tool block differs at position 1000: every resident slot
    # shares exactly the first 1000 tokens with it.
    other = [*T[:1000], 99999, *T[1001:], 8001, 8002, 501]
    pc.generate(other, [*other, 90, 91], 16, fork_at=BOUNDS_A)
    s = pc.stats()
    assert s["misses"] == 2
    assert s["miss_lcp"] == 1000


def test_a_miss_that_diverges_in_the_system_text_records_the_tool_block_length():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=[len(HA)])  # header fork only: no tools fork resident
    # Same tool block, different system text: the closest slot shares the
    # whole tool block plus nothing of the text.
    pc.generate(BX1, BX1_FULL, 16, fork_at=[len(HB)])
    assert pc.stats()["misses"] == 2
    assert pc.stats()["miss_lcp"] == TOOLS_AT


def test_a_miss_with_nothing_resident_records_zero():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    assert pc.stats()["miss_lcp"] == 0


def test_a_hit_leaves_the_last_miss_lcp_alone():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    other = [*T[:1000], 99999, *T[1001:], 8001, 8002, 501]
    pc.generate(other, [*other, 90, 91], 16, fork_at=BOUNDS_A)  # miss: 1000
    pc.generate(AX1_NEXT, AX1_NEXT_FULL, 16, fork_at=BOUNDS_A)  # turn-slot hit
    assert pc.stats()["hits"] == 1
    assert pc.stats()["miss_lcp"] == 1000


def test_a_miss_that_never_reaches_lookup_resets_the_gauge():
    """The 'full prompt is not the stable render plus a suffix' miss returns
    before any slot is examined. It must not leave the previous miss's
    reading in place for the gateway to log as this turn's."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    other = [*T[:1000], 99999, *T[1001:], 8001, 8002, 501]
    pc.generate(other, [*other, 90, 91], 16, fork_at=BOUNDS_A)  # miss: 1000
    with pytest.warns(UserWarning, match="not the stable render"):
        pc.generate(AX1, [7, 7, 7], 16, fork_at=BOUNDS_A)  # a miss that looks nothing up
    assert pc.stats()["misses"] == 3
    assert pc.stats()["miss_lcp"] == 0


def test_another_owners_slots_do_not_count_toward_the_miss_lcp():
    """The same owner filter as lookup: a slot this thread could never reuse
    would only make the diagnostic lie about what was available."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    stop = threading.Event()
    ready = threading.Event()

    def holder():
        pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
        ready.set()
        stop.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    ready.wait(5)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)  # main thread: nothing of its own
    assert pc.stats(owner=threading.current_thread())["miss_lcp"] == 0
    stop.set()
    t.join(5)


# ---- the kernel's memory-pressure level ------------------------------------
#
# The second half of the pressure valve. Metal's headroom says whether THIS
# process can hold one more window; the kernel's level says whether the rest of
# the machine is being squeezed. psutil's `available` used to stand in for the
# latter and read low right after a model load (the weight files' pages sit in
# the page cache as "active"), evicting the forks a cold turn had just made.


def test_metal_headroom_is_the_working_set_minus_what_mlx_holds():
    assert metal_headroom(working_set=100, active=60) == 40
    assert metal_headroom(working_set=100, active=130) == 0  # never negative


def test_a_normal_or_unknown_kernel_level_evicts_nothing():
    for level in (1, None):
        h = FakeHooks(trimmable=True)
        pc = PrefixCache(h, max_bytes=ROOMY)
        h.pressure_value = level
        pc.generate(A1, A1_FULL, 16)
        pc.generate(B1, B1_FULL, 16)
        assert [s.held for s in pc.slots()] == [A1, B1], level
        assert pc.stats()["pressure_evictions"] == 0


def test_kernel_warn_drops_one_lru_slot_per_publish():
    """At warn the map stops growing: each publish pays for itself by dropping
    the least recently used slot. One per publish, not until the level clears
    — the kernel re-evaluates on its own cadence, so a loop on it would empty
    the map before the level could respond."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    h.pressure_value = 2
    pc.generate([20, 21], [20, 21, 90, 91], 16)
    assert [s.held for s in pc.slots()] == [B1, [20, 21]]  # A1 was the LRU
    assert pc.stats()["pressure_evictions"] == 1
    assert pc.stats()["evictions"] == 1  # the subset relation: every drop counts here too


def test_kernel_critical_drops_every_unprotected_slot():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    pc.generate(B1, B1_FULL, 16)
    h.pressure_value = 4
    pc.generate([20, 21], [20, 21, 90, 91], 16)
    assert [s.held for s in pc.slots()] == [[20, 21]]  # only the turn that just ran
    assert pc.stats()["pressure_evictions"] == 2


def test_kernel_pressure_never_evicts_the_slot_just_published():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    h.pressure_value = 4
    pc.generate(A1, A1_FULL, 16)
    assert [s.held for s in pc.slots()] == [A1]
    assert pc.stats()["pressure_evictions"] == 0


def test_kernel_warn_reaches_a_cold_turns_own_tools_fork_only_when_nothing_older_is_left():
    """A cold turn publishes three slots. The two fork publishes protect each
    other, so the valve reaches for older slots first; the turn-slot publish
    protects only itself (the byte cap's rule), so once the older slots are
    gone the third drop takes the turn's own tools fork. Under genuine
    pressure that is the right slot to give back — a 3.4 GiB copy the next
    cold session recreates."""
    # Older conversations that share nothing with the cold turn's render (A1
    # would not do: it is a prefix of T, so the turn would consume it as a hit).
    p1, p1_full = [901, 902, 903, 904], [901, 902, 903, 904, 90, 91]
    q1, q1_full = [911, 912, 913, 914], [911, 912, 913, 914, 90, 91]
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(p1, p1_full, 16)
    pc.generate(q1, q1_full, 16)
    h.pressure_value = 2
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)  # two fork publishes and a turn publish
    held = [s.held for s in pc.slots()]
    assert p1 not in held and q1 not in held  # the older slots went first
    assert HA in held and AX1 in held
    assert T not in held  # the third drop, with nothing older left
    assert pc.stats()["pressure_evictions"] == 3


# ---- per-turn gauges -------------------------------------------------------


class FakeClock:
    """A monotonic clock the fakes advance by hand, so phase timings are exact."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TimedHooks(FakeHooks):
    """Every prefill takes 2 s, every decode 5 s, on the fake clock."""

    def __init__(self, clock: FakeClock, **kw):
        super().__init__(**kw)
        self.clock = clock

    def prefill(self, cache, token_ids, capture=None):
        self.clock.advance(2.0)
        return super().prefill(cache, token_ids, capture)

    def decode(self, cache, token_ids, max_tokens, on_delta=None, context=None):
        self.clock.advance(5.0)
        return super().decode(cache, token_ids, max_tokens, on_delta, context)


@pytest.fixture()
def clock(monkeypatch) -> FakeClock:
    import sous.engine.promptcache as promptcache

    c = FakeClock()
    monkeypatch.setattr(promptcache, "_clock", c)
    return c


def test_a_cold_non_trimmable_turn_splits_prefill_and_decode(clock):
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    s = pc.stats()
    assert s["prefilled_tokens"] == len(STABLE_1)
    assert s["prefill_seconds"] == pytest.approx(2.0)  # one prefill to the anchor
    assert s["decode_seconds"] == pytest.approx(5.0)
    assert s["took_len"] == 0


def test_a_warm_turn_reports_the_slot_it_took_and_only_the_new_tokens(clock):
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    pc.generate(STABLE_2, FULL_2, 16)
    s = pc.stats()
    assert s["took_len"] == len(STABLE_1)
    assert s["prefilled_tokens"] == len(STABLE_2) - len(STABLE_1)


def test_gauges_are_zeroed_when_a_turn_bypasses_the_cache(clock):
    """A render that is not a strict prefix of its own full prompt decodes
    cold without touching _run; the gauges must not keep the previous turn's."""
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    assert pc.stats()["prefill_seconds"] > 0
    with pytest.warns(UserWarning, match="not the stable render"):
        pc.generate([1, 2, 3], [9, 9, 9], 16)
    s = pc.stats()
    assert (s["prefill_seconds"], s["decode_seconds"], s["prefilled_tokens"], s["took_len"]) == (
        0.0,
        0.0,
        0,
        0,
    )


def test_a_cold_retry_reports_only_the_attempt_that_produced_the_text(clock):
    """The failed warm attempt must neither add its planned prefill to the
    retry's nor leave took_len naming the slot it abandoned."""
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    h.fail_once = True
    with pytest.warns(UserWarning, match="retrying cold"):
        pc.generate(STABLE_2, FULL_2, 16)
    s = pc.stats()
    assert s["cold_retries"] == 1
    assert (s["took_len"], s["took_kind"], s["prefilled_tokens"]) == (0, "", len(STABLE_2))
    assert s["prefill_seconds"] == pytest.approx(2.0)  # the cold attempt's one prefill
    assert s["decode_seconds"] == pytest.approx(5.0)


def test_begin_turn_resets_exactly_the_turn_gauges():
    from sous.engine.promptcache import TURN_GAUGES, without_turn_gauges

    stats = PromptCacheStats(hits=3, miss_lcp=9)
    for name in TURN_GAUGES:  # every gauge off its default, whatever its type
        setattr(stats, name, "x" if isinstance(getattr(stats, name), str) else 7)
    stats.begin_turn()
    after = stats.as_dict()
    fresh = PromptCacheStats().as_dict()
    assert all(after[name] == fresh[name] for name in TURN_GAUGES)
    assert (after["hits"], after["miss_lcp"]) == (3, 9)
    assert TURN_GAUGES.isdisjoint(without_turn_gauges({**after, "slots": 1}))
    assert without_turn_gauges({**after, "slots": 1})["slots"] == 1


def test_persist_and_restore_seconds_are_turn_gauges_and_the_counts_are_not():
    from sous.engine.promptcache import TURN_GAUGES

    assert {"persist_seconds", "restore_seconds"} <= TURN_GAUGES
    assert TURN_GAUGES.isdisjoint({"persists", "restores", "disk_hits", "restore_skips"})
    a = PromptCacheStats(persists=1, restores=2, persist_seconds=3.0)
    b = PromptCacheStats(persists=1, restores=1, persist_seconds=1.0)
    a.add(b)
    assert (a.persists, a.restores, a.persist_seconds) == (2, 3, 3.0)


def test_stats_report_the_store_status_or_off():
    from sous.engine.promptcache import DISK_OFF

    assert PrefixCache(FakeHooks(trimmable=True)).stats()["disk"] == DISK_OFF
    s = stored(HEADER)
    pc = PrefixCache(FakeHooks(trimmable=True), store=s)
    assert pc.stats()["disk"] == s.status()
    assert pc.stats()["disk"]["forks"] == 1


def test_a_fork_copy_is_evaluated_before_it_is_charged():
    """A copy is lazy until something evaluates it, and the pressure valve
    reads active memory: an unevaluated fork would hand it headroom that
    does not exist."""
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    assert len(h.evaluated) == 1  # the fork copy
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    assert len(h.evaluated) == 2  # the copy the fork hit took


def test_trimmable_reports_the_fused_pass_as_decode(clock):
    h = TimedHooks(clock, trimmable=True)
    pc = PrefixCache(h)
    pc.generate(STABLE_1, FULL_1, 16)
    s = pc.stats()
    assert s["prefill_seconds"] == 0.0 and s["decode_seconds"] == pytest.approx(5.0)
    assert s["prefilled_tokens"] == len(STABLE_1)


def test_the_probe_is_timed_and_the_bounds_recorded(clock):
    long = list(range(1, FORK_MIN_TOKENS * 3))
    tools_at, header_at = FORK_MIN_TOKENS + 10, FORK_MIN_TOKENS * 2

    def probe():
        clock.advance(0.5)
        return [header_at, tools_at]  # any order; the cache sorts

    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(long, long + [90, 91], 16, fork_at=probe)
    s = pc.stats()
    assert s["probe_seconds"] == pytest.approx(0.5)
    assert (s["bound_lo"], s["bound_hi"]) == (tools_at, header_at)
    assert s["forks"] == 2


def test_one_boundary_is_reported_as_the_upper_bound(clock):
    long = list(range(1, FORK_MIN_TOKENS * 2))
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(long, long + [90, 91], 16, fork_at=[FORK_MIN_TOKENS + 5])
    s = pc.stats()
    assert (s["bound_lo"], s["bound_hi"]) == (0, FORK_MIN_TOKENS + 5)


def test_no_budget_means_no_bounds(clock):
    long = list(range(1, FORK_MIN_TOKENS * 2))
    h = TimedHooks(clock, trimmable=False)
    pc = PrefixCache(h)  # max_bytes=0: the probe is never resolved
    pc.generate(long, long + [90, 91], 16, fork_at=lambda: [FORK_MIN_TOKENS + 5])
    s = pc.stats()
    assert (s["bound_lo"], s["bound_hi"], s["probe_seconds"]) == (0, 0, 0.0)


def test_fork_copies_and_the_snapshot_count_as_prefill(clock):
    """The copy at a boundary and the pre-decode snapshot are prefill-side
    costs of building the cache, not decode."""
    long = list(range(1, FORK_MIN_TOKENS * 2))
    h = TimedHooks(clock, trimmable=False)

    def slow_copy(hooks, a):
        clock.advance(0.1)
        # The module-level fake, never h.copy_array: that method dispatches
        # back into copy_impl and would recurse forever.
        return copy_array(a)

    h.copy_impl = slow_copy
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(long, long + [90, 91], 16, fork_at=[FORK_MIN_TOKENS + 5])
    s = pc.stats()
    assert s["prefill_seconds"] > 4.0  # two prefills (2 s each) plus copies
    assert s["decode_seconds"] == pytest.approx(5.0, abs=0.5)  # decode plus restore copies


def test_the_copies_a_warm_turn_takes_count_as_prefill(clock):
    """A retained turn slot's copy and a fork's clone are the one allocation
    a warm turn makes before it prefills: without them on the prefill side
    the turn line's phases would leave the copy unaccounted for."""
    h = TimedHooks(clock, trimmable=True)

    def slow_copy(hooks, a):
        clock.advance(0.1)
        return copy_array(a)

    h.copy_impl = slow_copy
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(STABLE_1, FULL_1, 16)
    assert pc.stats()["prefill_seconds"] == 0.0  # trimmable: one fused pass, all decode
    pc.generate(STABLE_2, FULL_2, 16)
    s = pc.stats()
    assert s["took_kind"] == "turn"
    assert s["prefill_seconds"] == pytest.approx(0.1 * h.layers)  # the copy, one array per layer
    assert s["decode_seconds"] == pytest.approx(5.0)
    pc.generate(C1, C1_FULL, 16, fork_at=[FORK])
    pc.generate(C2, C2_FULL, 16, fork_at=[FORK])
    s = pc.stats()
    assert s["took_kind"] == "fork"
    assert s["prefill_seconds"] == pytest.approx(0.1 * h.layers)


def test_took_kind_names_the_slot_the_turn_took():
    h = FakeHooks(trimmable=True)
    pc = PrefixCache(h, max_bytes=ROOMY)
    pc.generate(A1, A1_FULL, 16)
    assert pc.stats()["took_kind"] == ""
    pc.generate(A2, A2_FULL, 16)
    assert pc.stats()["took_kind"] == "turn"
    (slot,) = [s for s in pc.slots() if s.held == A2]
    pc.max_bytes = slot.nbytes  # room for the original, not for a copy beside it
    a3 = [*A2, 7]
    pc.generate(a3, [*a3, 90, 91], 16)
    assert pc.stats()["took_kind"] == "turn-moved"
    b2 = [*B1, 11]
    pc.max_bytes = ROOMY
    pc.generate(B1, B1_FULL, 16)
    assert pc.stats()["took_kind"] == ""  # a miss beside another conversation
    h.fail_once = True
    with pytest.warns(UserWarning, match="retrying cold"):
        pc.generate(b2, [*b2, 90, 91], 16)
    assert pc.stats()["took_kind"] == ""  # the retry took no slot in the end


def test_gauges_fold_by_max_like_the_existing_ones():
    a = PromptCacheStats(prefill_seconds=3.0, took_len=10, bound_hi=500)
    a.add(PromptCacheStats(prefill_seconds=1.0, took_len=40, bound_hi=200))
    assert (a.prefill_seconds, a.took_len, a.bound_hi) == (3.0, 40, 500)


# ---- forks on disk: the read ------------------------------------------------


def test_a_miss_restores_the_stored_tools_fork_into_the_turns_own_cache():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert s.restore_calls == [TOOLS_AT] and h.restore_calls == [T]
    st = pc.stats()
    assert (st["hits"], st["disk_hits"], st["misses"], st["fork_hits"]) == (1, 1, 0, 0)
    assert (st["reused_tokens"], st["took_len"], st["took_kind"]) == (TOOLS_AT, TOOLS_AT, "disk")
    assert st["restores"] == 1
    # an empty stop at T (to republish it), then only what lies past the prefix
    assert h.prefilled[:2] == [[], HB[TOOLS_AT:]]
    assert s.touched == [T]
    assert h.decoded[-1] == BX1_FULL[len(HB) :]
    # Residency came back through the boundary loop: the tools fork is
    # resident again and B's own header fork was published as always.
    assert sorted(x.held for x in pc.slots() if x.kind == "fork") == sorted([T, HB])
    assert st["forks"] == 2
    assert len(s.persist_calls) == 0  # the file already existed: no rewrite


def test_the_restored_cache_is_the_working_cache_not_a_planted_slot():
    """The restored arrays are the turn's own — never charged, never in the
    map — and the resident copy is made room for through _make_room like
    every fork: the machine never holds restored + planted + copy."""
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    seen: list[int] = []
    h.on_new_cache = lambda: seen.append(len(pc.slots()))
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    # new_cache for the restore (map empty), then for the resident copy of
    # T (map still empty: nothing was planted), then for HB's copy.
    assert seen[:2] == [0, 0]


def test_a_restore_at_budget_zero_plants_nothing_and_serves_the_turn():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=0, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert (st["disk_hits"], st["took_kind"], st["forks"]) == (1, "disk", 0)
    assert [x.kind for x in pc.slots()] == ["turn"]


def test_the_longest_stored_prefix_wins():
    h = FakeHooks(trimmable=True)
    s = stored(T, HB)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert s.restore_calls == [len(HB)]
    assert pc.stats()["took_len"] == len(HB)


def test_a_resident_fork_is_preferred_over_the_file():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)  # cold: restores T, republishes it
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)  # warm from the resident T
    assert s.restore_calls == [TOOLS_AT]  # once
    st = pc.stats()
    assert (st["disk_hits"], st["fork_hits"]) == (1, 1)


def test_a_restore_is_skipped_at_critical_pressure_and_the_file_kept():
    h = FakeHooks(trimmable=True)
    h.pressure_value = 4
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert (st["misses"], st["restore_skips"], st["disk_hits"]) == (1, 1, 0)
    assert s.restore_calls == [] and tuple(T) in s.files


def test_a_restore_makes_metal_room_by_dropping_resident_slots():
    class RoomHooks(FakeHooks):
        pc: PrefixCache

        def headroom(self):
            # Headroom is short by one slot until the map is empty.
            return 10 if self.pc.slots() else 10_000

    h = RoomHooks(trimmable=True)
    s = stored(T, size=100)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    h.pc = pc
    pc._plant(h.new_cache(), [7, 7, 7])  # someone else's resident slot
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert st["disk_hits"] == 1
    assert st["pressure_evictions"] == 1 and st["evictions"] >= 1
    assert [7, 7, 7] not in [x.held for x in pc.slots()]


def test_a_restore_is_skipped_when_headroom_is_short_and_nothing_can_be_dropped():
    h = FakeHooks(trimmable=True)
    h.headroom_value = 10
    s = stored(T, size=100)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert (st["misses"], st["restore_skips"]) == (1, 1) and s.restore_calls == []


def test_no_restore_is_attempted_after_a_failed_fork_clone():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(AX1, AX1_FULL, 16, fork_at=BOUNDS_A)
    _fail_next_copy(h)
    with pytest.warns(UserWarning, match="fork clone failed"):
        pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert s.restore_calls == [TOOLS_AT]  # the first turn's, not a second attempt
    assert pc.stats()["misses"] == 1


def test_a_failed_restore_is_a_cold_miss_with_the_counters_untouched():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    s.fail_restore = True
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert (st["misses"], st["disk_hits"], st["restores"], st["took_kind"]) == (1, 0, 0, "")
    assert h.prefilled[0] == T and st["reused_tokens"] == 0  # prefilled from zero


def test_a_raising_restore_hook_is_a_cold_miss():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)

    def boom(*a, **k):
        raise MemoryError()

    h.restore = boom  # ty: ignore[invalid-assignment]
    # The fake store lets the loader's exception through; the real one
    # catches it and returns False. Either way the turn goes cold.
    with pytest.warns(UserWarning, match="fork restore failed"):
        assert pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B) == "text"
    assert pc.stats()["misses"] == 1


def test_a_restored_turn_whose_generation_fails_retries_cold_and_keeps_the_file():
    h = FakeHooks(trimmable=True, fail_once=True)
    s = stored(T)
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    with pytest.warns(UserWarning, match="retrying cold"):
        assert pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B) == "text"
    st = pc.stats()
    assert st["cold_retries"] == 1 and st["restores"] == 1
    assert (st["took_kind"], st["restore_seconds"]) == ("", 0.0)  # the line describes the retry
    assert tuple(T) in s.files


def test_restore_time_is_its_own_gauge(clock):
    class ReadingHooks(TimedHooks):
        def restore(self, path, header, cache, ids):
            self.clock.advance(1.5)
            super().restore(path, header, cache, ids)

    h = ReadingHooks(clock, trimmable=False)
    pc = PrefixCache(h, max_bytes=ROOMY, store=stored(T))
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    st = pc.stats()
    assert st["restore_seconds"] == pytest.approx(1.5)
    # an empty stop at T (2 s on the fake clock), to HB, then the rest
    assert st["prefill_seconds"] == pytest.approx(6.0)


def test_a_disabled_store_is_never_consulted():
    h = FakeHooks(trimmable=True)
    s = stored(T)
    s.state = "unavailable"
    pc = PrefixCache(h, max_bytes=ROOMY, store=s)
    pc.generate(BX1, BX1_FULL, 16, fork_at=BOUNDS_B)
    assert pc.stats()["misses"] == 1
