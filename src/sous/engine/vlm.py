"""Multimodal backend via mlx-vlm, used text-only in v1."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
import warnings
import weakref
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

from sous.config import (
    SPECULATIVE_BLOCK_DEFAULT,
    SPECULATIVE_BLOCK_KERNEL,
    SPECULATIVE_BLOCK_TILE,
)
from sous.engine import draftctx, forkio, kv8, projkernel, projtile, tileattn
from sous.engine.base import Delta, OnDelta
from sous.engine.forkstore import ForkStore, fork_key_fields
from sous.engine.promptcache import (
    FORK_MIN_TOKENS,
    PrefixCache,
    PromptMemo,
    Speculation,
    probe_boundaries,
)
from sous.engine.window import DECODE_KV_STEP


def _load_quantized_drafter(model: object, draft_id: str) -> tuple[Any, str]:
    """Download, quantize, and validate a speculative drafter for `model`.

    Raises on any problem — the caller degrades to running without one."""
    import mlx.core as mx
    import mlx.nn as nn
    from huggingface_hub import snapshot_download
    from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility

    # lazy=True: load_drafter's default evaluates every bf16 parameter on the
    # spot (~4 GB peak). Deferring keeps the weights unevaluated through
    # validation, and on the happy path quantize consumes the lazy loads so
    # the final eval materializes only the 4-bit copy.
    drafter, kind = cast("tuple[Any, str]", load_drafter(snapshot_download(draft_id), lazy=True))
    # Validate BEFORE quantize+eval: for an incompatible target (a swapped
    # [model].id) this fails while the weights are still lazy, so the mismatch
    # costs a config check instead of materializing ~4 GB of bf16 first.
    validate_drafter_compatibility(model, drafter, kind)
    # Published DFlash checkpoints ship bf16; left unquantized the drafter
    # costs more per round than speculation saves (measured in #58: a bf16
    # drafter regresses throughput below the no-drafter baseline).
    nn.quantize(drafter, group_size=64, bits=4)
    mx.eval(drafter.parameters())
    return drafter, kind


def _pin_block_size(drafter: Any, block_size: int) -> None:
    """Make a configured block size stick. mlx-vlm's DFlash controller re-picks
    the depth from recent acceptance every round and treats the requested size
    only as a ceiling — unless the drafter says to prefer the request. With
    0 (the drafter's own policy) nothing is set, and with no drafter there is
    nothing to pin."""
    if drafter is not None and block_size > 0:
        drafter.prefer_requested_block_size = True


def _kv_layers(cache: list) -> list:
    """The layers of `cache` that are mlx-vlm's KVCache itself: its subclasses
    keep other layouts and growth rules, and a recurrent layer's state does not
    grow. Looked up in sys.modules rather than imported: a list that holds a
    KVCache has loaded its module, and the engine tests drive decode() with
    mlx_vlm stubbed."""
    kv_cache = getattr(sys.modules.get("mlx_vlm.models.cache"), "KVCache", None)
    return [c for c in cache if kv_cache is not None and type(c) is kv_cache]


def _reserve_when_short(ref: weakref.ref, min_capacity_tokens: int) -> tuple:
    """mlx-vlm's prefix_cache_reserve, skipped while the buffers already hold
    the rows it asks for. Bound to its cache through a weak reference: the shim
    is stored on that very instance, and a strong one would be a cycle that
    kept the buffers alive until a collector ran."""
    cache = ref()
    if cache is None:
        return ()
    keys = cache.keys
    if keys is None or max(cache.offset, int(min_capacity_tokens)) <= keys.shape[2]:
        return ()
    return type(cache).prefix_cache_reserve(cache, min_capacity_tokens)


# What decode() sets on a KVCache instance for its generation and takes off
# again on the way out.
_DECODE_SHADOW = ("step", "prefix_cache_reserve")


@contextlib.contextmanager
def _decode_kv_step(cache: list) -> Generator[list]:
    """For the with-block, every plain KVCache in `cache` grows by DECODE_KV_STEP
    rows and reserves only when short; on the way out, every exit path included,
    each instance carries exactly what it carried before. Yields the layers it
    covers.

    mlx-vlm's DFlash round loop reserves offset + block rows on every layer
    before its first round, rounded up to a multiple of the step, and copies
    the whole cache whenever the rounded figure passes the capacity, whether
    the rows fit or not. At 256 a cache prefilled from empty in one segment
    rarely pays it, since that leaves a multiple of 256. A copy (a fork, the
    compact copy a retained take leaves in the map) holds exactly its offset's
    rows, and a prefill that continues from an unaligned offset (after a fork
    stop, from such a copy, or from the padded buffers a retained take hands
    the turn, a step multiple only by chance) extends the cache by whole
    steps from there, so its capacity is mostly not a multiple of 256 and its
    reserve copies whenever offset + block passes that capacity rounded down
    to 256: on about half of warm turns and of cold turns with a fork stop
    before this shim. At 4096 nearly every decode
    would pay it, the cost of a growth, before its first round, a loss on
    every reply shorter than ~250 tokens. The step cannot wait until after
    the reserve: generate_step appends the decode's own prompt rows before
    the round loop starts. So this decode's reserve copies only when the rows
    do not fit, which spares warm turns the copy they paid at 256 as well,
    and then pads to the next multiple of the step, which can leave far fewer
    than 4096 rows past the block.

    The prior instance entries are put back rather than dropped, so a layer
    that arrived with a step or a reserve of its own leaves with it."""
    layers = _kv_layers(cache)
    prior = [(c, {k: vars(c)[k] for k in _DECODE_SHADOW if k in vars(c)}) for c in layers]
    try:
        for c in layers:
            c.step = DECODE_KV_STEP
            c.prefix_cache_reserve = functools.partial(_reserve_when_short, weakref.ref(c))
        yield layers
    finally:
        for c, had in prior:
            for k in _DECODE_SHADOW:
                vars(c).pop(k, None)
            vars(c).update(had)


def _capacity(layers: list) -> int:
    """Rows the covered layers' buffers hold: a decode appends the same rows to
    every one, so the first says it for all. 0 before anything was appended."""
    if not layers or layers[0].keys is None:
        return 0
    return int(layers[0].keys.shape[2])


class VLMEngine:
    def __init__(
        self,
        model_id: str,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        prompt_cache: bool = False,
        draft_id: str = "",
        draft_block_size: int = 0,
        draft_block_explicit: bool = True,
        cache_budget: int | None = None,
        reserve_bytes: int = 0,
        int8_prefill: bool = False,
        attention_tile: bool = False,
        projection_kernel: bool = False,
        projection_tile: bool | str = False,
        kv_int8: bool = False,
        kv_int8_window: int = 0,
        fork_dir: Path | None = None,
        fork_budget: int | None = None,
        weights_identity: str = "",
    ):
        from mlx_vlm import load

        from sous.engine import int8prefill, verifyattn, verifynorm
        from sous.engine.base import live_headroom, measure_cache_budget

        self.model_id = model_id
        self._model, self._processor = load(model_id)
        # Which side owns the rotary positions, decided once here — before
        # any turn, and on the loading thread — so the model-load line records
        # it and _positions never re-asks: the engine's when the text-only
        # embedding helper returns positions of its own, the model's otherwise.
        self._positional = self._helper_returns_positions()
        # Before the drafter loads (so it is never tagged) and before the cache
        # budget is measured (so warm-up temporaries are already released).
        self.int8_prefill_status = int8prefill.enable(self._model, enabled=int8_prefill)
        self._sampler = self._make_sampler(temperature=temperature, top_p=top_p, top_k=top_k)
        self._memo = PromptMemo()
        self._tokenize_lock = threading.Lock()
        self._draft = None
        self._draft_kind = ""
        self._draft_id = ""
        self._draft_block_size = draft_block_size
        if draft_id:
            try:
                self._draft, self._draft_kind = _load_quantized_drafter(self._model, draft_id)
                self._draft_id = draft_id
            except Exception as e:  # noqa: BLE001 — degrade, never block the model
                warnings.warn(
                    f"sous: speculative drafter {draft_id!r} unavailable for"
                    f" {model_id} ({e}); generating without it",
                    stacklevel=2,
                )
        # mlx-vlm's verifier and plain forward normalise a gated-delta layer's
        # q and k with different epsilons; with a drafter the verifier is given
        # the forward's, or no verify row would equal its one-row decode call.
        self.verify_norm_status = verifynorm.enable(self._model, enabled=self._draft is not None)
        # Only speculation runs the verifier, so only a drafter that loaded
        # earns the probe; before the budget is measured, so the probe's
        # transient K/V is already released.
        self.verify_attention_status = verifyattn.enable(
            self._model, enabled=self._draft is not None
        )
        # After the verifier, whose status it reads: with a drafter, decode may
        # take the tile only if verify does too, or a verify row would stop
        # equalling its one-row call, which drafter-on/off parity rests on
        # while the projection tile is not active and block invariance on the
        # drafter's path while it is. Before the budget is measured, so the
        # probe's transient K/V is already released.
        self.attention_tile_status = tileattn.enable(
            self._model,
            enabled=attention_tile,
            drafter_kind=self._draft_kind if self._draft is not None else None,
            verify_status=self.verify_attention_status,
        )
        # After the tile, whose status it reads: the kernel serves only where
        # the tile does, so it inherits the tile's GPU gate and, with a
        # drafter, exact verify attention. Before the fork-store key, which
        # reads it, and before the budget, so the probe's transient arrays are
        # already released when the budget is measured.
        self.projection_kernel_status = projkernel.enable(
            self._model,
            enabled=projection_kernel,
            drafter_kind=self._draft_kind if self._draft is not None else None,
            tile_status=self.attention_tile_status,
        )
        # After the projection kernel has settled: the tile is reached only
        # through the kernel's hooks and reads its status, and the kernel's
        # warm-up and probe read gate, up and down in mlx's layout, which the
        # conversion replaces with slab planes. Before the drafter route,
        # which reads none of the target's modules and runs once the block
        # has resolved.
        # Before kv8, which reads none of its state, so kv8's probe drives
        # the attention projections through those hooks as every call outside
        # a decode window will meet them. Before the fork store, whose key
        # reads the conversion back off the modules (a slab-only MLP sends a
        # prefill chunk of 9-127 rows to int8, so stored KV depends on it),
        # and before the budget: the headroom is read here, with the drafter
        # loaded and before the copy, so the copy is weighed against the
        # prompt-cache budget it would leave, and an automatic budget
        # measured below then finds the copy inside `active`.
        self.projection_tile_status = projtile.enable(
            self._model,
            config_value=projection_tile,
            kernel_status=self.projection_kernel_status,
            tile_status=self.attention_tile_status,
            int8_status=self.int8_prefill_status,
            drafter_kind=self._draft_kind if self._draft is not None else None,
            cache_enabled=prompt_cache,
            cache_budget=cache_budget,
            headroom_bytes=live_headroom(),
            reserve_bytes=reserve_bytes,
        )
        self._ptile = projtile.fork_key_state(int8prefill._root(self._model))
        # An unset block resolves only now that the tile and the kernel have
        # settled: with the kernel a deeper verify round's projections cost
        # about what a 4-row round's do, so SPECULATIVE_BLOCK_KERNEL pays;
        # with only the tile 4 does (M5 Pro); anywhere else mlx-vlm's exact
        # verifier collapses from T=4 (M2: 3.8x slower decode at 4 than at
        # 3), so 3. The pin follows
        # the resolution, and moving it this late changes nothing above:
        # neither the verifier's nor the tile's gates read the pin.
        if not draft_block_explicit and self._draft is not None:
            if self.projection_kernel_status["state"] == "active":
                self._draft_block_size = SPECULATIVE_BLOCK_KERNEL
            elif self.attention_tile_status["state"] == "active":
                self._draft_block_size = SPECULATIVE_BLOCK_TILE
            else:
                self._draft_block_size = SPECULATIVE_BLOCK_DEFAULT
        _pin_block_size(self._draft, self._draft_block_size)
        # The drafter's own linears ride the same kernel from six rows up (its
        # proposals only, so none of the target's contracts): decided once the
        # kernel's state has settled and the block has resolved, since a block
        # of 1-5 never feeds the drafter's calls six rows in steady state and
        # leaves the route off. Before kv8 and the budget, so the probe's
        # transient arrays are released when the budget is measured.
        self.projection_kernel_drafter_status = (
            projkernel.enable_drafter(
                self._draft,
                kernel_status=self.projection_kernel_status,
                block_size=self._draft_block_size,
            )
            if self._draft is not None and self._draft_kind == "dflash"
            else projkernel.drafter_off()
        )
        # After the projection kernel, once the tile's and the verifier's
        # states are settled: kv8 serves only where the tile does and rides
        # on its step schedule, its verify plan and, with a drafter, exact
        # verify attention. Before the fork store and the budget, so the
        # probe's mirrors and transient arrays are released when the budget
        # is measured. The window is the served one: the mirror must fit
        # beside the turn's bf16 KV inside the reserve sized from it.
        self.kv_int8_status = kv8.enable(
            self._model,
            enabled=kv_int8,
            tile_status=self.attention_tile_status,
            verify_status=self.verify_attention_status,
            window=kv_int8_window,
        )
        # The drafter's context on the prompt-cache path: armed once the
        # drafter has settled, so one that failed to load leaves it off.
        self._draft_context = draftctx.enable(self._model, self._draft, self._draft_kind)
        self._speculation = Speculation()
        # Forks on disk, when the factory handed us a directory: built after
        # the drafter, int8, the attention tile, the projection kernel and the
        # projection tile's conversion have settled, since the key reads them.
        # Tests and sous tune never pass one, so nothing they build touches
        # ~/.sous.
        self.fork_store: ForkStore | None = None
        if fork_dir is not None and prompt_cache:
            try:
                self.fork_store = ForkStore(
                    fork_dir, self._fork_key_fields(weights_identity), fork_budget
                )
            except Exception as e:  # noqa: BLE001 — a model load must never fail because of this
                warnings.warn(f"sous: fork store off ({type(e).__name__})", stacklevel=2)
                self.fork_store = None
        # Measured after load AND after the drafter, so the weights of both are
        # inside `active` and the budget is what the machine actually has left.
        if cache_budget is None:
            cache_budget = measure_cache_budget(reserve_bytes)
        self._cache = PrefixCache(
            self,
            enabled=prompt_cache,
            max_bytes=cache_budget,
            reserve_bytes=reserve_bytes,
            store=self.fork_store,
            # What a retained take forecasts for the slot this turn publishes:
            # its held rows plus the step decode() pads them by.
            decode_step=DECODE_KV_STEP,
        )

    @staticmethod
    def _make_sampler(*, temperature: float, top_p: float, top_k: int):
        """None at temperature 0: mlx-vlm's generate_step treats no sampler
        plus temperature 0 as greedy, and only then does the speculative walk
        take its exact-match verify; an argmax sampler is a callable like any
        other and gets the sampled path (#87)."""
        if temperature == 0:
            return None
        from mlx_vlm.sample_utils import make_sampler

        return make_sampler(temp=temperature, top_p=top_p, top_k=top_k)

    @property
    def positions(self) -> str:
        """Which side supplies the rotary positions behind a warm cache — the
        model-load line's and the status document's `positions` token."""
        return "engine" if self._positional else "model"

    @property
    def drafter(self) -> str:
        """The drafter id speculative decoding actually runs with — "" when
        none was asked for or the one asked for failed to load, which the
        engine survives with a warning rather than an error."""
        return self._draft_id

    @property
    def draft_block(self) -> int | None:
        """The verify block speculative decoding runs with, as resolved at
        load (0 is the drafter's own policy), or None without a drafter: the
        model-load line's and the status document's `draft_block`."""
        return self._draft_block_size if self._draft is not None else None

    @property
    def draft_context_status(self) -> dict:
        """Whether the drafter is seeded with the prompt's hidden states on
        the prompt-cache path — the model-load line's and the status
        document's `draft_context` block."""
        return dict(self._draft_context.status)

    @functools.cached_property
    def decode_kv_step_status(self) -> dict:
        """The rows a decode grows a KV cache by and how many of the model's
        cache layers that covers: the model-load line's `decode_kv_step`
        tokens. Read once, from a cache built the way every turn's is, since
        the checkpoint's cache classes decide it: one whose make_cache() builds
        a KVCache subclass for its attention layers (mlx-vlm's qwen4_exp) keeps
        mlx-vlm's 256-row growth on every decode, and nothing else would say
        so."""
        return {"step": DECODE_KV_STEP, "layers": len(_kv_layers(self.new_cache()))}

    def _fork_key_fields(self, weights: str) -> dict[str, str]:
        from importlib.metadata import version

        import mlx.core as mx

        return fork_key_fields(
            backend="vlm",
            backend_version=version("mlx-vlm"),
            weights=weights,
            gpu=str(mx.device_info().get("architecture", "")),
            positions=self.positions,
            int8_status=self.int8_prefill_status,
            tile_status=self.attention_tile_status,
            proj_status=self.projection_kernel_status,
            # An engine built around the constructor has converted nothing.
            ptile=getattr(self, "_ptile", "off"),
        )

    def _loaded(self) -> tuple:
        """The (model, processor) pair, or a clear error if already unloaded.
        Same rationale as LMEngine._loaded."""
        if self._model is None or self._processor is None:
            raise RuntimeError(f"engine for {self.model_id} has been unloaded")
        return self._model, self._processor

    @property
    def _tokenizer(self):
        # Via _loaded() so the _prompt/count_tokens paths raise the same named
        # RuntimeError after unload() — reading _processor directly would hand
        # back None and fail later with a bare AttributeError.
        _, processor = self._loaded()
        return getattr(processor, "tokenizer", processor)

    def _prompt(self, messages: list[dict], tools: list[dict], generation: bool = True) -> str:
        # enable_thinking=False: same rationale as LMEngine. Confirmed inert
        # (no-op) for templates such as Qwen2-VL's that don't define the
        # variable — verified empirically, not assumed.
        return self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=generation,
            tokenize=False,
            enable_thinking=False,
        )

    def _encode(self, text: str) -> list[int]:
        from mlx_vlm.utils import should_add_special_tokens

        model, processor = self._loaded()
        # Parity with prepare_inputs' text-only path, which is what mlx-vlm
        # itself would tokenize this prompt with. A mismatch would not fail —
        # it would silently miss on every turn.
        add_special = should_add_special_tokens(model.config.model_type, processor)
        return list(self._tokenizer.encode(text, add_special_tokens=add_special))

    def _ids(self, slot: str, messages: list[dict], tools: list[dict]) -> list[int]:
        # One lock for every tokenization: HF's fast tokenizer mutates shared
        # Rust state on each encode (set_truncation_and_padding), and there are
        # two callers — a turn on a pool thread and Claude
        # Code's count_tokens, which it sends mid-turn. Not _gen_lock: that
        # would queue a token count behind a whole generation.
        with self._tokenize_lock:
            text = self._prompt(messages, tools, generation=slot == "full")
            cached = self._memo.get(slot, text)
            if cached is not None:
                return cached
            ids = self._encode(text)
            self._memo.put(slot, text, ids)
            return ids

    # ---- CacheHooks ------------------------------------------------------

    def new_cache(self) -> list:
        from mlx_vlm.models.cache import make_prompt_cache

        model, _ = self._loaded()
        # The nested language model, never the wrapper: many wrappers expose a
        # `layers` property but no `make_cache`, so passing the wrapper builds
        # all-plain KVCache and loses the model's real cache layout.
        return make_prompt_cache(model.language_model)

    def prefill(self, cache: list, token_ids: list[int], capture: Any = None) -> Any:
        # A window left open (a decode whose close never ran) would serve
        # this prefill's 2-8-row calls on the tile, and KV with the tile's
        # bits would reach a fork under a key that cannot tell. Close it and
        # go on: a refusal would fail every prompt-cache turn and its cold
        # retry until a reload, since each prefills before the decode that
        # would replace the window. The serial makes each occurrence its own
        # warning rather than one the filters show once.
        stale = projtile._window
        if stale is not None:
            projtile.close_window()
            warnings.warn(
                f"sous: projection tile window {stale.serial} was open across a prefill; "
                "closed it, so the prefill runs off the tile",
                stacklevel=2,
            )
        import mlx.core as mx
        from mlx_vlm import generate

        model, processor = self._loaded()
        # A captured prefill keeps the newest window of its target-layer
        # hidden states in the sink it hands back, for the turn's later
        # prefills to add to and its decode to seed the drafter with. The
        # kwarg is the one mlx-vlm's own speculative prefill passes, so every
        # forward of this call returns them, and the hook that keeps them
        # reads only this model's language model while the sink is armed —
        # the prefill itself runs exactly as it does uncaptured.
        sink = self._draft_context.sink(capture)
        if not token_ids:
            return sink
        # max_tokens=0 is prefill-only: dispatch has an explicit
        # `if not generated_tokens:` branch that yields a result and returns
        # without touching any cache state. The explicit temperature keeps the
        # token generate_step samples after the last forward, and throws away,
        # an argmax: unset, it resolves to the checkpoint's own and the sample
        # is a draw from mx.random, one per prefilled segment.
        with self._draft_context.arm(model, sink):
            generate(
                model,
                processor,
                "",
                max_tokens=0,
                temperature=0,
                verbose=False,
                prompt_cache=cache,
                input_ids=mx.array(token_ids)[None],
                **self._positions(cache, len(token_ids)),
                **draftctx.DraftContext.capture_kwargs(sink),
            )
        return sink

    def _positions(self, cache: list, n_tokens: int) -> dict[str, Any]:
        """Explicit rotary positions for `n_tokens` appended behind `cache`,
        or nothing for a model whose embedding helper returns none.

        Load-bearing, not belt and braces: mlx-vlm's text-only embedding
        helper returns positions local to the ids it is given, generate_step
        merges them into the model's kwargs, and a Qwen-style language model
        slices that array at its cache offset — past its end for any
        continuation generate_step chunks — so the fused MRoPE kernel reads a
        zero-length buffer out of bounds and every continued token lands at
        position 0 (keys off by 127–170 % on the default model). The array
        is absolute from 0 because the model always slices at its own cache
        offset, whether the prompt reaches it in one call or in chunks that
        all receive the same kwargs; a suffix-only array is sliced past its
        end the same way. `rope_deltas` travels with it so the engine, not
        the helper, owns the delta the model adopts into the state a drafter
        run nulls and positions the generated tokens from — today the helper's
        own text-only delta is the same zero, so this guards the helper that
        returns positions without one, after which the model would have no
        delta at all. Both arrays are the text-only special case of the
        model's `get_rope_index`: a prompt carrying pixels needs the helper's
        grid-aware positions instead, and this override would hide them."""
        import mlx.core as mx

        if not self._positional:
            return {}
        # The attention layers share one offset; a recurrent layer has none
        # (the same read promptcache.snapshot makes). The max only sizes the
        # array — the model slices it at its own offset — so reading a layer
        # that counts more than the model's does is harmless, and none counts
        # less.
        offset = max((int(getattr(c, "offset", 0) or 0) for c in cache), default=0)
        return {
            "position_ids": mx.arange(offset + n_tokens, dtype=mx.int32)[None],
            "rope_deltas": mx.zeros((1, 1), dtype=mx.int32),
        }

    def _helper_returns_positions(self) -> bool:
        """Whether this model's text-only embedding helper returns rotary
        positions, probed with a single token; __init__ memoises the answer.
        The families that do (the Qwen lineage) are exactly the ones whose
        language model slices a caller's positions at its cache offset; the
        others derive `cache_offset + rope_deltas` themselves and consume a
        caller's array verbatim in their own rank, so handing them an absolute
        rank-2 array would be an index error, not a repair. Called once, at
        load, never from a turn: several helpers outside that lineage null the
        language model's rotary state as a side effect of running."""
        import mlx.core as mx

        model, _ = self._loaded()
        try:
            # generate_step's positional and `mask` shape for a text-only
            # prompt (the second positional is pixel_values), so a helper this
            # cannot run is one no real turn could run either. A turn also
            # splats the engine's own position_ids/rope_deltas into this call;
            # every 0.7.x helper that returns positions declares **kwargs and
            # ignores them.
            out = model.get_input_embeddings(mx.zeros((1, 1), dtype=mx.int32), None, mask=None)
        except Exception as e:  # noqa: BLE001 — degrade, never block the model
            # A helper that cannot run text-only raises on every real turn
            # too, so nothing is lost by answering "model" here. What this
            # branch really covers is a probe that failed for some other
            # reason, and for a model whose helper returns positions that
            # answer mispositions every continuation — say so.
            warnings.warn(
                f"sous: could not probe {self.model_id}'s embedding helper for rotary"
                f" positions ({e}); continuations fall back to the model's own positions,"
                " which are wrong for a model whose helper returns them",
                stacklevel=2,
            )
            return False
        return getattr(out, "position_ids", None) is not None

    def decode(
        self,
        cache: list,
        token_ids: list[int],
        max_tokens: int,
        on_delta: OnDelta | None = None,
        context: Any = None,
    ) -> str:
        import mlx.core as mx
        from mlx_vlm import stream_generate

        model, processor = self._loaded()
        # Speculative decoding rides on the decode call only: prefill has no
        # tokens to draft, and generate_step captures the hidden states the
        # drafter needs during its own prefill of these input_ids — which on
        # the hybrid prompt-cache path are the generation prompt alone, so
        # `context`, what the turn's prefills captured before it, goes in
        # front of them on the drafter's first draft. block size 0 means
        # None — let the drafter's own policy pick the depth.
        draft_kwargs = (
            {
                "draft_model": self._draft,
                "draft_kind": self._draft_kind,
                "draft_block_size": self._draft_block_size or None,
            }
            if self._draft is not None
            else {}
        )
        # generate() resets the tokenizer's shared stopping criteria before
        # every call and stream_generate does not; mirror it so a criteria
        # left mutated by another caller cannot change where this turn stops.
        tokenizer = getattr(processor, "tokenizer", processor)
        tokenizer.stopping_criteria.reset(model.config.eos_token_id)
        chunks: list[str] = []
        # No sampler means greedy to generate_step only together with an
        # explicit temperature of 0; the configured sampler needs no
        # temperature at all.
        sampling = (
            {"sampler": None, "temperature": 0}
            if self._sampler is None
            else {"sampler": self._sampler}
        )
        # prompt_cache plus input_ids, not prompt_cache_state: sous owns the
        # cache outright rather than driving mlx-vlm's reuse path, and so
        # also owns the positions the suffix is encoded at (_positions).
        before = draftctx.rounds_snapshot(self._draft)
        kv8_state, kv8_rows = "off", 0
        # This decode's KV grows by DECODE_KV_STEP rows, and only the decode's:
        # a fork is copied during a prefill and the fork store saves the padded
        # buffers, so prefill() and the load-time probes keep mlx-vlm's step,
        # and the step goes back on every way out of the block, before the
        # cache is handed back, so every prefill() call grows by the default
        # whichever cache it extends (the rows this call prefills itself grow
        # by the decode's step). A published turn slot keeps the capacity this
        # decode grew, up to about 4,100 rows past its last token (the step,
        # plus the block the reserve pads for), and slot_bytes counts it.
        with (
            self._draft_context.seed(draftctx.DraftContext.tail(context)),
            _decode_kv_step(cache) as kv_layers,
        ):
            capacity = _capacity(kv_layers)
            # The int8 K/V mirror serves only inside this window, which spans
            # the whole generation, the one-row forward that ends its own
            # prefill segment included (that KV never outlives the turn), and
            # nothing else: every prefill() runs with no window, so the bf16
            # cache that forks, slots and the fork store see never meets a
            # mirror.
            kv8_window = bool(kv8._active)
            if kv8_window:
                kv8.open_window()
            # The projection tile's window spans the same generation, its own
            # generation-prompt chunk included, under the same rule: no
            # prefill() KV ever carries the tile's bits. Opened after kv8's,
            # so an open that raised there leaves no tile window behind.
            tile_window = bool(projtile._active)
            if tile_window:
                projtile.open_window()
            try:
                for r in stream_generate(
                    model,
                    processor,
                    "",
                    max_tokens=max_tokens,
                    verbose=False,
                    prompt_cache=cache,
                    input_ids=mx.array(token_ids)[None],
                    **self._positions(cache, len(token_ids)),
                    **sampling,
                    **draft_kwargs,
                ):
                    # Draft rows are the speculator's proposals, not accepted
                    # output; generate() skips them the same way.
                    if r.is_draft:
                        continue
                    # A growth (and the reserve's copy when the rows are
                    # short) copies every full-attention layer's K and V into
                    # larger buffers and frees the old ones into mlx's buffer
                    # cache, where nothing on the DFlash path releases them
                    # before stream_generate's closing clear: the round loop
                    # never clears (mlx-vlm's MTP and Eagle3 loops do, every
                    # 256 tokens), and a growth never reuses a freed buffer,
                    # since each new one is larger. Left there, a dead copy
                    # of the whole KV (3.5 GiB at 57K keys, 12 GiB at 200K
                    # on the default model) would sit beside the live one for
                    # the rest of the decode, invisible to live_headroom,
                    # which reads active memory. One clear per growth, at
                    # most once or twice a decode, returns it.
                    if (grown := _capacity(kv_layers)) != capacity:
                        capacity = grown
                        mx.clear_cache()
                    chunks.append(r.text)
                    if on_delta is not None:
                        on_delta(Delta(r.text, r.generation_tokens, r.finish_reason))
            finally:
                # The tile's close first, in a try of its own: whatever kv8's
                # close does, the next turn's prefill finds the tile's window
                # shut.
                try:
                    if tile_window:
                        projtile.close_window()
                finally:
                    # Before PrefixCache restores or trims this cache, so no
                    # trim wrap is left on a layer when it does, and on this
                    # thread, so the mirrors' buffers leave mlx's cache before
                    # the publish that follows. An exception leaves
                    # _speculation as it was: a cold retry's decode supplies
                    # the next values.
                    if kv8_window:
                        kv8_state, kv8_rows = kv8.close_window(cache)
        rounds, accepted, drafted = draftctx.rounds_since(self._draft, before)
        self._speculation = Speculation(
            rounds=rounds,
            drafted=drafted,
            accepted=accepted,
            context=self._draft_context.fed(),
            kv8=kv8_state,
            kv8_rows=kv8_rows,
        )
        return "".join(chunks)

    def speculation(self) -> Speculation:
        return self._speculation

    def copy_array(self, a: object) -> object:
        import mlx.core as mx

        # promptcache is deliberately mlx-free and so types cache entries as
        # `object`; everything that reaches here is an mx.array.
        return mx.array(cast("mx.array", a))

    def headroom(self) -> int | None:
        # Imported inside the method so a test can monkeypatch
        # sous.engine.base.live_headroom and see it take effect here.
        from sous.engine.base import live_headroom

        return live_headroom()

    def pressure(self) -> int | None:
        from sous.engine.base import kernel_memory_pressure

        return kernel_memory_pressure()

    def eval_cache(self, cache: list) -> None:
        forkio.eval_cache(cache)

    def persist(self, cache: list, path: Path, ids: list[int], metadata: dict[str, str]) -> None:
        forkio.persist_cache(cache, path, ids, metadata)

    def restore(self, path: Path, header: Any, cache: list, ids: list[int]) -> None:
        forkio.restore_cache(path, header, cache, ids)

    # ---- Engine ----------------------------------------------------------

    def generate(
        self,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int,
        on_delta: OnDelta | None = None,
    ) -> str:
        full_ids = self._ids("full", messages, tools)
        if not self._cache.enabled:
            # The stable render is only an anchor for reuse, and PrefixCache
            # discards it when disabled — so computing it (and the header)
            # would cost extra tokenizations per turn for nothing.
            return self._cache.generate([], full_ids, max_tokens, on_delta)
        stable_ids = self._ids("stable", messages, tools)
        return self._cache.generate(
            stable_ids,
            full_ids,
            max_tokens,
            on_delta,
            fork_at=self._fork_probe(messages, tools, stable_ids),
        )

    def _fork_probe(
        self, messages: list[dict], tools: list[dict], stable_ids: list[int]
    ) -> Callable[[], list[int]] | list[int]:
        """The boundaries this turn may fork at — the end of the tool block and
        the end of the whole system block (`promptcache.probe_boundaries`) —
        as a closure PrefixCache resolves only when there is a budget to fork
        into.

        The tools fork is what one Claude Code session hands the next: the
        template renders the tool block before the client's system text, and
        a subagent type's tool array is byte-identical across sessions and
        projects, so a new `claude` process's first subagent turn starts
        ~45–56K tokens warm instead of prefilling ~57K cold. The header fork
        serves the same session's next subagent of that type, ~57K warm. A
        short system prompt never clears the floor, and a render below it
        cannot contain a boundary above it — so it never pays the probe."""
        if (
            len(messages) < 2
            or messages[0].get("role") != "system"
            or len(stable_ids) < FORK_MIN_TOKENS
        ):
            return []

        def probe() -> list[int]:
            with self._tokenize_lock:
                return probe_boundaries(
                    lambda conversation: self._prompt(conversation, tools, generation=False),
                    self._encode,
                    self._memo,
                    messages[0],
                    stable_ids,
                )

        return probe

    def count_tokens(self, messages: list[dict], tools: list[dict]) -> int:
        return len(self._ids("full", messages, tools))

    def reset_prompt_cache(self, owner: threading.Thread | None = None) -> None:
        self._cache.reset(owner)
        # The memo is text-keyed and shared by every caller, so an owner-scoped
        # reset leaves it alone; only the drop-everything form (unload) clears it.
        if owner is None:
            self._memo.clear()

    def prompt_cache_stats(self, owner: threading.Thread | None = None) -> dict:
        return self._cache.stats(owner)

    def unload(self) -> None:
        import gc

        import mlx.core as mx

        # First, before anything below can raise: until the next load decides
        # afresh, no call may reach the tile, the projection kernel, the
        # projection tile or kv8 on the strength of this model's gates. The
        # kernel's tags stay on this model's modules, inert while its flag is
        # clear; the projection tile's planes live on the modules and go with
        # them; kv8's mirrors live on caches that go with the engine.
        tileattn.clear()
        projkernel.clear()
        projtile.clear()
        kv8.clear()
        self.reset_prompt_cache()
        self._model = None
        self._processor = None
        self._draft = None
        # The context's wraps close over the drafter, and the drafter holds
        # the target's embedding and head: let go before collecting, or the
        # weights outlive the unload.
        self._draft_context.close()
        self._draft_context = draftctx.OFF
        gc.collect()
        mx.clear_cache()
