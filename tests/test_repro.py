import os
import random

import numpy as np
import pytest
import torch

from tensor_spectra.repro import collect_environment, config_hash, set_global_seed


def _random_values() -> tuple[float, np.ndarray, torch.Tensor]:
    return random.random(), np.random.rand(1000), torch.randn(1000)


def test_set_global_seed_repeats_all_random_values() -> None:
    set_global_seed(7)
    first = _random_values()
    set_global_seed(7)
    second = _random_values()

    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)


def test_set_global_seed_enables_determinism() -> None:
    set_global_seed(7)

    assert os.environ["PYTHONHASHSEED"] == "7"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_set_global_seed_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        set_global_seed(seed)  # type: ignore[arg-type]


def test_collect_environment_contains_required_values() -> None:
    environment = collect_environment()

    required = {"torch", "transformers", "numpy", "python", "git_sha"}
    assert required <= environment.keys()
    assert all(environment[key] for key in required)


def test_config_hash_is_stable_and_order_independent() -> None:
    first = {"model": {"dtype": "float32", "layers": [1, 2]}, "seed": 7}
    reordered = {"seed": 7, "model": {"layers": (1, 2), "dtype": "float32"}}

    assert config_hash(first) == config_hash(reordered)
    assert config_hash(first) != config_hash({**first, "seed": 8})


def test_config_hash_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError):
        config_hash({"threshold": float("nan")})
