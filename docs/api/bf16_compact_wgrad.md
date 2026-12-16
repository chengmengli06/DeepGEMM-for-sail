# Compact BF16 grouped weight gradient on M890

`deep_gemm.k_grouped_bf16_wgrad(dy, x, out, offsets, expert_order=None, schedule=None)`
computes `out[e] = (dy[begin:end].T @ x[begin:end]).bfloat16()` with FP32
accumulation. It writes zero for every empty expert. Inputs use compact,
expert-major rows with arbitrary expert lengths. The kernel bounds the input
loads to each expert and handles the last partial reduction tile.

| Tensor | Contract |
|---|---|
| `dy`, `x` | Contiguous BF16 `[T,M]`, `[T,N]` with 128-byte-aligned base addresses |
| `out` | Caller-allocated contiguous BF16 `[G,M,N]` with a 16-byte-aligned base address |
| `offsets` | Contiguous device INT32 `[G+1]`, beginning at zero, ending at `T`, and nondecreasing |
| `expert_order` | Optional device INT32 permutation of `0…G-1`, for example descending expert length |
| `schedule` | Optional two-element writable device INT32 workspace, initialized to zero |

All tensors reside on the caller's M890 device. The current stream orders
execution. `M` and `N` are positive multiples of 64. All metadata must match
the tensor layout and remain valid until the launch completes. The output and
workspace must be disjoint from each other and all inputs. A launch using
`schedule` resets both words before completion. Each concurrent stream needs
its own workspace.

The hardware path uses FP32 accumulation and a staged BF16 output epilogue.
The selector uses output dimensions to choose tile size and resident CTAs.
Numeric and scheduling tests can be run with

```bash
python -m pytest -q tests/test_bf16_compact_wgrad.py
```

The compact entry point uses explicit device row offsets and a caller-provided
BF16 overwrite destination. The padded `k_grouped_bf16_gemm_tn_contiguous`
entry point is available for FP32 accumulation. Keeping separate entry points
lets callers select the required output precision and layout explicitly.
