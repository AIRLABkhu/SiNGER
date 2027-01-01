"""CPU regression checks for SiNGERAdapter initialization modes."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


def load_adapter():
    source = Path(__file__).resolve().parents[1] / "mdistiller/distillers/_common.py"
    spec = spec_from_file_location("_singer_adapter_init_regression", source)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SiNGERAdapter


@pytest.mark.parametrize("method", ["random", "RANDOM"])
def test_random_initialization_draws_basis_without_svd(method):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        draw = torch.randn(3, 8, dtype=torch.float64)
        expected = draw / draw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        expected_state = torch.random.get_rng_state()
        torch.manual_seed(7)
        with patch.object(torch.linalg, "svd", side_effect=AssertionError("unused SVD")):
            adapter = load_adapter()(torch.eye(8, dtype=torch.float64), rank=3, method=method)
        assert torch.equal(adapter.W_d, expected.T)
        assert torch.equal(adapter.W_u, expected)
        assert torch.equal(torch.random.get_rng_state(), expected_state)


def test_default_singer_still_uses_svd():
    with torch.random.fork_rng(devices=[]):
        W = torch.diag(torch.tensor([2.0, 1.0, 0.01], dtype=torch.float64))
        with patch.object(torch.linalg, "svd", wraps=torch.linalg.svd) as svd:
            adapter = load_adapter()(W, rank=1, threshold=0.05)
        assert svd.call_count == 1
        assert svd.call_args.args[0] is W
        assert svd.call_args.kwargs == {"full_matrices": True}
        # The bottom left-singular vector is the third basis vector up to sign.
        assert torch.equal(adapter.W_u.abs(), W.new_tensor([[0.0, 0.0, 1.0]]))
