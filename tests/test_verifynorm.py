"""The exact verifier's gated-delta q/k normalisation, aligned with the plain forward's
(sous.engine.verifynorm).

From mlx-vlm 0.7.9 the plain forward normalises q and k with an epsilon of 1e-6 over the
head width and the exact verifier's copy with 1e-6, so a stock verify row no longer equals
its one-row decode call. The first two tests are the witnesses of that on the installed
mlx-vlm: when they fail, mlx-vlm has aligned its two copies and the module can go.
"""

import importlib
import inspect
import logging
import types
import warnings

import pytest

mx = pytest.importorskip("mlx.core")

from sous.engine import verifynorm  # noqa: E402 — after the importorskip guard
from tests import tile_fixtures as tfx  # noqa: E402

PREFIX = 40
ROWS = 5


def _verifier():
    module = importlib.import_module("mlx_vlm.models.qwen3_5.speculative_verifier")
    return module.Qwen3_5BatchInvariantForward


def _stock_normalize():
    """mlx-vlm's own verifier function, whatever is wrapped on top of it."""
    return inspect.unwrap(_verifier()._normalize_gated_delta_qk)


def _gdn(lm):
    return next(layer.linear_attn for layer in lm.model.layers if layer.is_linear)


def _small_qk(layer):
    """Rows whose mean square sits near both epsilons, where the epsilon decides the bits."""
    shape = (1, 3, layer.num_k_heads, layer.head_k_dim)
    q = (1e-3 * mx.random.normal(shape, key=mx.random.key(1))).astype(mx.bfloat16)
    k = (1e-3 * mx.random.normal(shape, key=mx.random.key(2))).astype(mx.bfloat16)
    return q, k


def _equal(a, b) -> bool:
    return all(mx.array_equal(x, y).item() for x, y in zip(a, b, strict=True))


def _rows_agree(lm, ids) -> list[bool]:
    cache = tfx.prefill_cache(lm, ids[:PREFIX])
    verify = tfx.verify_forward(lm, cache, ids[PREFIX : PREFIX + ROWS])[0]
    cache = tfx.prefill_cache(lm, ids[:PREFIX])
    agree = []
    for row, tok in enumerate(ids[PREFIX : PREFIX + ROWS]):
        logits = lm(mx.array([[tok]], dtype=mx.int32), cache=cache).logits
        mx.eval(logits)
        agree.append(mx.array_equal(verify[:, row], logits[:, -1]).item())
    return agree


@pytest.fixture(scope="module")
def ids():
    return mx.random.randint(0, tfx.VOCAB, (PREFIX + ROWS,), key=mx.random.key(206)).tolist()


@pytest.fixture(scope="module")
def stock():
    return tfx.tiny_language_model(verify_norm=False)


@pytest.fixture(scope="module")
def aligned():
    return tfx.tiny_language_model()


def test_mlx_vlms_verifier_and_forward_normalise_q_and_k_differently(stock):
    layer = _gdn(stock)
    q, k = _small_qk(layer)
    assert not _equal(_stock_normalize()(layer, q, k), layer._normalize_qk(q, k))


def test_stock_verify_rows_differ_from_decode_without_the_alignment(stock, ids):
    assert not all(_rows_agree(stock, ids))


def test_verify_rows_equal_decode_with_the_alignment(aligned, ids):
    assert all(_rows_agree(aligned, ids))


def test_a_tagged_layers_verify_normalisation_is_the_forwards_own(aligned):
    layer = _gdn(aligned)
    q, k = _small_qk(layer)
    assert _equal(_verifier()._normalize_gated_delta_qk(layer, q, k), layer._normalize_qk(q, k))


def test_an_untagged_layer_keeps_mlx_vlms_normalisation(aligned, stock):
    """The wrapper is on the class for the whole process; only tags route through it."""
    layer = _gdn(stock)
    q, k = _small_qk(layer)
    assert _equal(
        _verifier()._normalize_gated_delta_qk(layer, q, k), _stock_normalize()(layer, q, k)
    )


def test_enable_tags_every_gated_delta_layer_and_wraps_the_class_once():
    lm = tfx.tiny_language_model(verify_norm=False)
    assert verifynorm.enable(lm, enabled=True) == {"state": "active", "reason": None}
    wrapped = _verifier()._normalize_gated_delta_qk
    assert verifynorm.enable(lm, enabled=True)["state"] == "active"
    assert _verifier()._normalize_gated_delta_qk is wrapped
    linear = [layer.linear_attn for layer in lm.model.layers if layer.is_linear]
    assert len(linear) == 2
    assert all(vars(layer).get(verifynorm._TAG) for layer in linear)
    assert verifynorm._TAG not in lm.parameters()["model"]["layers"][0]["linear_attn"]


def test_enable_without_a_drafter_is_off_and_tags_nothing():
    lm = tfx.tiny_language_model(verify_norm=False)
    assert verifynorm.enable(lm, enabled=False) == {"state": "off", "reason": None}
    assert not vars(_gdn(lm)).get(verifynorm._TAG)


@pytest.mark.parametrize("moved", sorted(verifynorm.VALIDATED_NORM_SOURCES))
def test_a_moved_source_refuses_with_a_warning_and_tags_nothing(monkeypatch, moved):
    lm = tfx.tiny_language_model(verify_norm=False)
    pins = dict(verifynorm.VALIDATED_NORM_SOURCES)
    pins[moved] = frozenset({"0" * 64})
    monkeypatch.setattr(verifynorm, "VALIDATED_NORM_SOURCES", pins)
    with pytest.warns(UserWarning, match="verify normalisation unavailable .*changed"):
        status = verifynorm.enable(lm, enabled=True)
    assert status == {"state": "unavailable", "reason": f"mlx-vlm {moved.split(':')[1]} changed"}
    assert not vars(_gdn(lm)).get(verifynorm._TAG)


def test_a_model_without_gated_delta_layers_is_unavailable_without_a_warning(caplog):
    model = types.SimpleNamespace(language_model=types.SimpleNamespace())
    with warnings.catch_warnings(), caplog.at_level(logging.INFO, logger="sous.engine"):
        warnings.simplefilter("error")
        status = verifynorm.enable(model, enabled=True)
    assert status == {"state": "unavailable", "reason": "no qwen3_5 gated-delta layer"}
    assert [r.getMessage() for r in caplog.records] == [
        "verify normalisation unavailable: no qwen3_5 gated-delta layer"
    ]


def test_the_validated_sources_are_the_installed_ones():
    for key, hashes in verifynorm.VALIDATED_NORM_SOURCES.items():
        assert verifynorm._source_digest(*key.split(":")) in hashes, key
