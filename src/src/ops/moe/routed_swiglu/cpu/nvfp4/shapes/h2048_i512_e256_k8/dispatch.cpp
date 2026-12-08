#include "ops/moe/routed_swiglu/cpu/dispatch.h"
#include "ops/moe/kernels/cpu/nvfp4/work.h"

// CPU registration for Qwen4-35B-A3B's MoE geometry (hidden 2048, intermediate 512, 256 experts,
// top_k 8). Without it, shape_dispatch() falls through to "routed_swiglu CPU: unsupported profile"
// and the server dies during startup whenever models/common/moe/offload/plan.cpp decides some
// experts must live on the host (findings 38.11). The kernel itself is shared with the h2560
// registration -- only the compile-time Shape differs -- so these numbers have to stay in step with
// ops/moe/routed_swiglu/cuda/nvfp4/rtx5090/shapes/h2048_i512_e256_k8.
namespace ninfer::ops::detail::moe_routed_cpu {
namespace {
namespace kernel          = moe_cpu::nvfp4;
constexpr int token_block = 256;

kernel::Plan select_plan(CpuFeatures features) {
    switch (select_isa(features)) {
    case Isa::Avx512Bf16:
        return {.run = kernel::run_avx512_bf16_h2048, .token_block = token_block, .max_columns = 8};
    case Isa::Avx512:
        return {.run = kernel::run_avx512_h2048, .token_block = token_block, .max_columns = 8};
    case Isa::Avx2:
        return {.run = kernel::run_avx2_h2048, .token_block = token_block, .max_columns = 2};
    }
    __builtin_unreachable();
}

std::size_t capacity(int tokens) { return kernel::capacity_h2048(tokens, token_block); }

void launch(const moe_cpu::Invocation& args, MemoryArena& arena, CpuExecutionView execution) {
    kernel::launch_h2048(args, select_plan(execution.features()), arena, execution);
}
} // namespace

const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static const ShapePolicy policy{.capacity = capacity, .launch = launch};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed_cpu
