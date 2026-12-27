from unittest.mock import Mock

import pytest
import torch

from apps.lingbot import pipeline

TOKENS = 5  # per frame, instead of FRAME_TOKENS: the caches stay tiny
SHAPE = (3, 1, pipeline.CACHE_FRAMES * TOKENS, 2, 8)  # layers, batch, rows, heads, head dim


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_eviction_matches_a_copied_shift(device, monkeypatch):
    """Nine chunks' evictions and writes, against a reference that shifts a copy. Compares raw bits of
    random BF16 patterns (NaNs too) over the whole cache: sinks, shifted rows and the stale tail."""
    monkeypatch.setattr(pipeline, "FRAME_TOKENS", TOKENS)
    rng = torch.Generator().manual_seed(42)

    def bits(shape):
        return torch.randint(-32768, 32768, shape, dtype=torch.int16, generator=rng)

    expected = [bits(SHAPE), bits(SHAPE)]
    pipe = pipeline.FastFramesLingBot.__new__(pipeline.FastFramesLingBot)
    pipe.cache_k, pipe.cache_v = [x.clone().view(torch.bfloat16).to(device) for x in expected]
    pipe.assist = Mock()
    for chunk in range(9):
        pipe.assist.reset_mock()
        pipe._evict(chunk)
        if chunk >= 4:  # 18 cache frames, 4 a chunk: the first overflow drops two frames, later ones four
            shift = (2 if chunk == 4 else 4) * TOKENS
            for x in expected:
                x[:, :, 6 * TOKENS:14 * TOKENS] = x[:, :, 6 * TOKENS + shift:14 * TOKENS + shift].clone()
            pipe.assist.evict.assert_called_once_with(6 * TOKENS, shift, 8 * TOKENS)  # the iPad mirrors it
        else:
            pipe.assist.evict.assert_not_called()
        end = min((chunk + 1) * 4, 18) * TOKENS
        for reference, cache in zip(expected, (pipe.cache_k, pipe.cache_v)):
            assert torch.equal(reference, cache.cpu().view(torch.int16)), f"chunk {chunk}"
            fresh = bits((SHAPE[0], 1, 4 * TOKENS, *SHAPE[3:]))
            reference[:, :, end - 4 * TOKENS:end] = fresh
            cache[:, :, end - 4 * TOKENS:end].copy_(fresh.view(torch.bfloat16).to(device))
