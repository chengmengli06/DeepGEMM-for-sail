import itertools

import pytest
import torch

import deep_gemm


def require_m890():
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU")
    if "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires M890")


def reference(dy, x, counts):
    parts = zip(dy.split(counts), x.split(counts), strict=True)
    return torch.stack([(a.float().T @ b.float()).bfloat16() for a, b in parts])


@pytest.mark.parametrize("m,n", [(64, 64), (256, 256), (1152, 256), (512, 576)])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compact_wgrad(m, n, dynamic):
    require_m890()
    torch.manual_seed(244)
    counts = [0, 3, 129, 0, 63, 1, 0]
    dy = torch.randint(-4, 5, (sum(counts), m), device="cuda").bfloat16()
    x = torch.randint(-4, 5, (sum(counts), n), device="cuda").bfloat16()
    offsets = torch.tensor([0, *itertools.accumulate(counts)], device="cuda", dtype=torch.int32)
    order = torch.tensor(sorted(range(len(counts)), key=lambda e: (-counts[e], e)),
                         device="cuda", dtype=torch.int32)
    schedule = torch.zeros(2, device="cuda", dtype=torch.int32) if dynamic else None
    storage = torch.full((len(counts) * m * n + 16,), float("nan"),
                         device="cuda", dtype=torch.bfloat16)
    output = storage[8:-8].view(len(counts), m, n)
    expected = reference(dy, x, counts)
    for _ in range(2):
        output.fill_(float("nan"))
        deep_gemm.k_grouped_bf16_wgrad(dy, x, output, offsets, order if dynamic else None, schedule)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert storage[:8].isnan().all() and storage[-8:].isnan().all()
        if schedule is not None:
            assert not schedule.any()


def test_compact_wgrad_empty():
    require_m890()
    dy = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16)
    offsets = torch.zeros(4, device="cuda", dtype=torch.int32)
    out = torch.full((3, 64, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
    deep_gemm.k_grouped_bf16_wgrad(dy, dy, out, offsets)
    assert not out.any()


def test_compact_wgrad_rejects_bad_metadata():
    require_m890()
    dy = torch.ones((3, 64), device="cuda", dtype=torch.bfloat16)
    out = torch.full((1, 64, 64), 17, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 3], device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="invalid compact wgrad metadata"):
        deep_gemm.k_grouped_bf16_wgrad(dy, dy, out, offsets)
    assert (out == 17).all()
