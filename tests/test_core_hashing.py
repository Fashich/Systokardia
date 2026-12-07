"""Tests for canonical serialization and hashing."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from systokardia.core import (
    Config,
    ConfigError,
    DataError,
    canonical_json,
    config_hash,
    file_hash,
    sha256_hex,
    short_hash,
)

SCALARS = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=8)
)
MAPPINGS = st.dictionaries(st.text(min_size=1, max_size=8), SCALARS, max_size=8)


def test_canonical_json_known_answer() -> None:
    assert canonical_json({"b": [1, 2], "a": 1}) == '{"a":1,"b":[1,2]}'


def test_canonical_json_escapes_non_ascii() -> None:
    assert canonical_json({"k": "é"}) == '{"k":"\\u00e9"}'


def test_integers_and_floats_stay_distinct() -> None:
    assert config_hash({"a": 1}) != config_hash({"a": 1.0})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(bad: float) -> None:
    with pytest.raises(ConfigError):
        canonical_json({"x": bad})


def test_unserializable_value_is_rejected() -> None:
    with pytest.raises(ConfigError):
        canonical_json({"x": object()})


@given(MAPPINGS, st.randoms(use_true_random=False))
def test_key_order_does_not_change_hash(mapping: dict[str, Any], rnd: random.Random) -> None:
    items = list(mapping.items())
    rnd.shuffle(items)
    assert config_hash(dict(items)) == config_hash(mapping)


@given(MAPPINGS, MAPPINGS)
def test_different_mappings_give_different_hashes(a: dict[str, Any], b: dict[str, Any]) -> None:
    if canonical_json(a) != canonical_json(b):
        assert config_hash(a) != config_hash(b)


def test_config_hash_is_sha256_of_canonical_json() -> None:
    value = {"symbol": "BTCUSDT", "window": 256}
    expected = hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()
    assert config_hash(value) == expected
    assert len(expected) == 64


def test_file_hash_matches_hashlib_across_chunk_boundary(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    payload = bytes(range(256)) * (4096 + 3)
    path.write_bytes(payload)
    assert file_hash(path) == hashlib.sha256(payload).hexdigest()
    assert file_hash(str(path)) == sha256_hex(payload)


def test_file_hash_of_missing_file_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        file_hash(tmp_path / "missing.csv")


def test_short_hash_is_a_prefix() -> None:
    digest = sha256_hex(b"x")
    assert short_hash(digest) == digest[:8]
    assert short_hash(digest, 12) == digest[:12]


class _Inner(Config):
    window: int
    ratio: float


class _Outer(Config):
    name: str
    inner: _Inner


def test_config_is_frozen_and_closed() -> None:
    cfg = _Inner(window=256, ratio=0.5)
    with pytest.raises(ValueError, match="frozen"):
        cfg.window = 1  # type: ignore[misc]
    with pytest.raises(ValueError, match="extra"):
        _Inner(window=1, ratio=0.5, unknown=1)  # type: ignore[call-arg]


def test_config_digest_is_stable_and_sensitive() -> None:
    a = _Outer(name="x", inner=_Inner(window=256, ratio=0.5))
    b = _Outer(name="x", inner=_Inner(window=256, ratio=0.5))
    c = _Outer(name="x", inner=_Inner(window=257, ratio=0.5))
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()
    assert a.canonical_json() == '{"inner":{"ratio":0.5,"window":256},"name":"x"}'


def test_model_nested_in_a_mapping_is_serialized() -> None:
    inner = _Inner(window=1, ratio=0.25)
    assert canonical_json({"cfg": inner}) == '{"cfg":{"ratio":0.25,"window":1}}'
