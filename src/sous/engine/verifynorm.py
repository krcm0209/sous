"""The exact verifier's gated-delta q/k normalisation, aligned with the plain forward's.

mlx-vlm's qwen3_5 language model normalises a gated-delta layer's q and k in two
places: Qwen3_5GatedDeltaNet._normalize_qk on the plain forward (prefill and one-row
decode) and Qwen3_5BatchInvariantForward._normalize_gated_delta_qk in the exact
verifier a drafter's rounds run. From mlx-vlm 0.7.9 the first divides its epsilon by
the head width and the second still passes 1e-6, so a verify row stopped equalling
its one-row decode call, which is what greedy parity with the drafter on or off and
block invariance rest on. Nothing sous serves hides it: every path that keeps a
verify row equal to decode sits around this function, never in place of it.

The fix is the verifier calling the layer's own forward function: the verifier is
handed the layer, so the two cannot differ whatever the forward's epsilon becomes.
The wrapper sits on the class for the whole process and acts only on layers tagged
by enable(), so every other model keeps mlx-vlm's verifier as it is. Prefill never
enters the verifier, so no stored KV depends on this and the fork key ignores it.
"""

from __future__ import annotations

import functools
import importlib
import logging
import warnings
from typing import Any

from sous.engine.int8prefill import _root
from sous.engine.verifyattn import _source_digest

logger = logging.getLogger("sous.engine.verifynorm")

_FORWARD = "mlx_vlm.models.qwen3_5.language"
_VERIFIER = "mlx_vlm.models.qwen3_5.speculative_verifier"
# sha256 of inspect.getsource(), as verifyattn pins its sources: the pair as read
# on mlx-vlm 0.7.10, the forward with eps = 1e-6 / k.shape[-1] and the verifier
# with 1e-6, the same op and expression otherwise. A moved hash on either side
# means the pair must be re-read: mlx-vlm aligning them itself is the day this
# module goes.
VALIDATED_NORM_SOURCES: dict[str, frozenset[str]] = {
    f"{_FORWARD}:Qwen3_5GatedDeltaNet._normalize_qk": frozenset(
        {"572a4c7f2a9220df596d616bb0c09a240eb2e2881e98a14814b1a38b9c205c4b"}
    ),
    f"{_VERIFIER}:Qwen3_5BatchInvariantForward._normalize_gated_delta_qk": frozenset(
        {"429392a7b174f7540786182028b11eabcaadd753d587c417ced5d778883af345"}
    ),
}
# Set with object.__setattr__ so it stays out of mlx's parameter tree.
_TAG = "_sous_verify_norm"
_WRAPPED: set[type] = set()


def _wrap(cls: Any) -> None:
    orig = cls._normalize_gated_delta_qk

    # functools.wraps: the source pin follows __wrapped__ back to mlx-vlm's body.
    @functools.wraps(orig)
    def _normalize_gated_delta_qk(layer, q, k):
        if getattr(layer, "__dict__", {}).get(_TAG):
            return layer._normalize_qk(q, k)
        return orig(layer, q, k)

    cls._normalize_gated_delta_qk = staticmethod(_normalize_gated_delta_qk)


def install_wrapper() -> None:
    """Wrap the verifier's normalisation once per process. Subclassed verifiers
    inherit it; only a tag routes a layer through it."""
    cls = importlib.import_module(_VERIFIER).Qwen3_5BatchInvariantForward
    if cls not in _WRAPPED:
        _wrap(cls)
        _WRAPPED.add(cls)


def _layers(model: Any) -> list[Any]:
    """The loaded target's modules whose q/k normalisation is the pinned forward
    function: a subclass that overrides it is another function, left alone."""
    forward = importlib.import_module(_FORWARD).Qwen3_5GatedDeltaNet._normalize_qk
    named = getattr(_root(model), "named_modules", None)
    if named is None:
        return []
    return [m for _, m in named() if getattr(type(m), "_normalize_qk", None) is forward]


def _pins_reason() -> str | None:
    for key, hashes in VALIDATED_NORM_SOURCES.items():
        module, qualname = key.split(":")
        if _source_digest(module, qualname) not in hashes:
            return f"mlx-vlm {qualname} changed"
    return None


def _untag(layers: list[Any]) -> None:
    for layer in layers:
        if _TAG in getattr(layer, "__dict__", {}):
            object.__setattr__(layer, _TAG, False)


def _refuse(reason: str, *, expected: bool = False) -> dict[str, Any]:
    """`expected` says the alignment does not apply to this load; anything else
    says a drafter's verify rows no longer equal decode, which a user must hear."""
    if expected:
        logger.info("verify normalisation unavailable: %s", reason)
    else:
        warnings.warn(
            f"sous: verify normalisation unavailable ({reason}); the exact verifier's "
            "gated-delta rows may differ from decode's",
            stacklevel=3,
        )
    return {"state": "unavailable", "reason": reason}


def enable(model: Any, *, enabled: bool) -> dict[str, Any]:
    """Align one loaded model's verifier. Only speculation runs the verifier, so
    `enabled` is whether a drafter loaded. Returns the status the engine exposes;
    never raises: a model load must not fail because of this."""
    if not enabled:
        return {"state": "off", "reason": None}
    layers: list[Any] = []
    try:
        layers = _layers(model)
        if not layers:
            return _refuse("no qwen3_5 gated-delta layer", expected=True)
        reason = _pins_reason()
        if reason is not None:
            return _refuse(reason)
        install_wrapper()
        for layer in layers:
            object.__setattr__(layer, _TAG, True)
    except Exception as e:  # noqa: BLE001 — degrade, never block the model
        _untag(layers)
        return _refuse(str(e) or type(e).__name__)
    logger.info("verify normalisation: %d gated-delta layers follow the forward", len(layers))
    return {"state": "active", "reason": None}
