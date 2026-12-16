#pragma once

#include <array>
#include <limits>
#include <optional>
#include <c10/core/DeviceGuard.h>
#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/utils.hpp"

namespace deep_gemm {

struct CompactWgradTile {
    int m, n, k, stages, ctas_per_cu;
};

inline CompactWgradTile select_compact_wgrad_tile(int m, int n) {
    if (m % 512 == 0 && n % 256 != 0)
        return {512, 64, 32, 3, 2};
    if (m >= 768 && m < 2048 && m % 192 == 0 && n % 256 == 0)
        return {192, 256, 32, 3, 2};
    if (m % 256 == 0 && n % 256 == 0)
        return {256, 256, 64, 3, 1};
    return {64, 64, 32, 3, 1};
}

class CompactWgradRuntime final : public LaunchRuntime<CompactWgradRuntime> {
public:
    struct Params {
        const void* dy;
        const void* x;
        void* out;
        const int* offsets;
        int groups, m, n, rows;
        int* schedule;
        const int* order;
    };

    struct Args {
        CompactWgradTile tile;
        LaunchArgs launch_args;
        Params params;
    };

    static auto compile_key(const Args& args) {
        const auto& tile = args.tile;
        return std::array<int, 5>{tile.m, tile.n, tile.k, tile.stages, tile.ctas_per_cu};
    }

    static std::string generate_impl(const Args& args) {
        const auto& tile = args.tile;
        return fmt::format(R"(
#include <deep_gemm/impls/bf16_compact_wgrad.cuh>
using Kernel = deep_gemm::compact_wgrad::WgradKernel<{}, {}, {}, {}>;
extern "C" __launch_bounds__(Kernel::kThreads, {})
__global__ void bf16_compact_wgrad(deep_gemm::compact_wgrad::WgradParams params) {{
    extern __shared__ char shared[];
    Kernel::run(params, shared);
}}
)", tile.m, tile.n, tile.k, tile.stages, tile.ctas_per_cu);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

static void k_grouped_bf16_wgrad(const torch::Tensor& dy, const torch::Tensor& x,
                                  const torch::Tensor& out, const torch::Tensor& offsets,
                                  const std::optional<torch::Tensor>& order,
                                  const std::optional<torch::Tensor>& schedule) {
    TORCH_CHECK(dy.dim() == 2 && x.dim() == 2 && out.dim() == 3 && out.is_cuda(),
                "expected CUDA dy[T,M], x[T,N], out[G,M,N]");
    const auto [groups, m, n] = get_shape<3>(out);
    TORCH_CHECK(dy.size(0) == x.size(0) && dy.size(1) == m && x.size(1) == n &&
                groups > 0 && m > 0 && n > 0 && m % 64 == 0 && n % 64 == 0 &&
                out.numel() <= std::numeric_limits<int>::max() &&
                dy.size(0) <= std::numeric_limits<int>::max() - 64,
                "compact BF16 wgrad requires matching dimensions and positive M/N multiples of 64");
    const auto expected = [&](const torch::Tensor& tensor, at::ScalarType dtype) {
        return tensor.device() == out.device() && tensor.scalar_type() == dtype && tensor.is_contiguous();
    };
    TORCH_CHECK(expected(dy, torch::kBFloat16) && expected(x, torch::kBFloat16) &&
                expected(out, torch::kBFloat16), "operands and output must be contiguous BF16 on the same device");
    const auto int_vector = [&](const torch::Tensor& tensor, int64_t count) {
        return expected(tensor, torch::kInt32) && tensor.dim() == 1 && tensor.numel() == count;
    };
    TORCH_CHECK(int_vector(offsets, groups + 1) && (!order || int_vector(*order, groups)) &&
                (!schedule || int_vector(*schedule, 2)), "invalid compact wgrad metadata");
    const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
        const auto lhs = reinterpret_cast<uintptr_t>(a.data_ptr());
        const auto rhs = reinterpret_cast<uintptr_t>(b.data_ptr());
        return a.numel() && b.numel() && (lhs <= rhs ? rhs - lhs < a.nbytes() : lhs - rhs < b.nbytes());
    };
    for (const auto* input : {&dy, &x, &offsets, order ? &*order : nullptr}) {
        TORCH_CHECK(!input || (!overlaps(out, *input) && (!schedule || !overlaps(*schedule, *input))),
                    "compact wgrad output and schedule must be disjoint from inputs");
    }
    TORCH_CHECK(!schedule || !overlaps(out, *schedule), "compact wgrad output overlaps schedule");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dy.data_ptr()) |
                 reinterpret_cast<uintptr_t>(x.data_ptr())) % 128 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                "compact wgrad requires aligned operands and output");

    const c10::DeviceGuard guard(out.device());
    TORCH_CHECK(get_ppu_arch() == AC_PPU0015, "compact BF16 wgrad requires M890");
    const auto tile = select_compact_wgrad_tile(m, n);
    const int warps = (tile.m / 64) * (tile.n / 64);
    const int threads = 32 * warps;
    const int ring_bytes = tile.stages * (tile.m + tile.n) * tile.k * sizeof(uint16_t);
    const int scratch_bytes = warps * 8 * 72 * sizeof(float);
    const int smem = ceil_div(ring_bytes, 1024) * 1024 + 1024 + ceil_div(scratch_bytes, 1024) * 1024;
    const auto sms = get_num_sms();
    CompactWgradRuntime::Args args{
        tile, {dim3(sms * tile.ctas_per_cu), dim3(threads), smem},
        {dy.data_ptr(), x.data_ptr(), out.data_ptr(), offsets.data_ptr<int>(), int(groups), int(m), int(n),
         int(dy.size(0)), schedule ? schedule->data_ptr<int>() : nullptr,
         order ? order->data_ptr<int>() : nullptr}};
    const auto runtime = compiler->build_cached<CompactWgradRuntime>("bf16_compact_wgrad", args);
    if (is_compile_only()) return;
    CompactWgradRuntime::launch(runtime, args);
}

}  // namespace deep_gemm
