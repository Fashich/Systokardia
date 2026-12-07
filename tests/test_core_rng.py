"""Tests for seeded randomness and the ban on global random state."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import systokardia
from systokardia.core import ConfigError, RunRng

ALLOWED_NUMPY_RANDOM = {"BitGenerator", "Generator", "PCG64", "SeedSequence", "default_rng"}


def test_same_seed_and_name_give_identical_streams() -> None:
    a = RunRng(7).generator("bootstrap").standard_normal(16)
    b = RunRng(7).generator("bootstrap").standard_normal(16)
    assert np.array_equal(a, b)


def test_repeated_calls_restart_the_stream() -> None:
    rng = RunRng(7)
    assert rng.generator("x").integers(0, 10**9) == rng.generator("x").integers(0, 10**9)


def test_different_names_give_different_streams() -> None:
    rng = RunRng(7)
    assert not np.array_equal(
        rng.generator("a").standard_normal(8), rng.generator("b").standard_normal(8)
    )


def test_different_seeds_give_different_streams() -> None:
    assert not np.array_equal(
        RunRng(1).generator("a").standard_normal(8), RunRng(2).generator("a").standard_normal(8)
    )


def test_stream_does_not_depend_on_call_order() -> None:
    first = RunRng(3)
    first.generator("other").standard_normal(100)
    value_after = first.generator("target").standard_normal(4)
    value_alone = RunRng(3).generator("target").standard_normal(4)
    assert np.array_equal(value_after, value_alone)


def test_raw_bits_are_pinned() -> None:
    """Pins the seed-to-stream mapping. A change here breaks reproducibility of old runs."""
    bits = RunRng(1).generator("x").bit_generator.random_raw(2)
    assert [int(v) for v in bits] == PINNED_RAW


PINNED_RAW = [10018042073097413736, 3996953472367420610]


@pytest.mark.parametrize("bad", [-1, True, 1.5, "7", None])
def test_invalid_seed_is_rejected(bad: object) -> None:
    with pytest.raises(ConfigError):
        RunRng(bad)  # type: ignore[arg-type]


def test_empty_stream_name_is_rejected() -> None:
    with pytest.raises(ConfigError):
        RunRng(1).generator("")


def test_seed_property() -> None:
    assert RunRng(20261206).seed == 20261206


def _violations(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] == "random"]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] == "random":
                found.append(module)
            elif module == "numpy.random":
                found += [a.name for a in node.names if a.name not in ALLOWED_NUMPY_RANDOM]
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "random"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in {"np", "numpy"}
            and node.attr not in ALLOWED_NUMPY_RANDOM
        ):
            found.append(f"numpy.random.{node.attr}")
    return found


@pytest.mark.parametrize(
    "snippet",
    [
        "import random",
        "from random import choice",
        "import numpy as np\nnp.random.seed(1)",
        "import numpy\nx = numpy.random.rand(3)",
        "from numpy.random import normal",
    ],
)
def test_scanner_detects_global_random_state(snippet: str) -> None:
    assert _violations(snippet)


def test_scanner_allows_generator_api() -> None:
    assert not _violations(
        "import numpy as np\nrng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(1)))"
    )


def test_package_never_uses_global_random_state() -> None:
    root = Path(systokardia.__file__).parent
    offenders = {
        str(path.relative_to(root)): found
        for path in root.rglob("*.py")
        if (found := _violations(path.read_text(encoding="utf-8")))
    }
    assert not offenders
