#pragma once

#include "ops/moe/kernels/cpu/invocation.h"

namespace ninfer::ops::detail::moe_cpu::nvfp4 {

// Geometry is compile-time here, exactly like the CUDA kernels: the loops index straight off these
// numbers, so each registered profile gets its own instantiation instead of a branch in the inner
// loop. This used to be four namespace constants, which hard-wired the kernel to the single shape
// h2560_i640_e512_k10 and made routed_swiglu on CPU answer "unsupported profile" for every other one.
//
// h2048_i512_e256_k8 is Qwen4-35B-A3B -- hidden_size 2048, moe_intermediate_size 512, num_experts 256,
// num_experts_per_tok 8, read out of the artifact manifest, matching
// ops/moe/routed_swiglu/cuda/nvfp4/rtx5090/shapes/h2048_i512_e256_k8. The CPU path for it matters
// whenever models/common/moe/offload/plan.cpp decides not to keep every expert resident (findings 38.11).
template <int Hidden, int Intermediate, int Experts, int TopK> struct Shape {
    static constexpr int hidden       = Hidden;
    static constexpr int intermediate = Intermediate;
    static constexpr int experts      = Experts;
    static constexpr int top_k        = TopK;
};

using H2560I640E512K10 = Shape<2560, 640, 512, 10>;
using H2048I512E256K8  = Shape<2048, 512, 256, 8>;

inline constexpr int max_token_block = 256;

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float divisor;
};

struct Group {
    Matrix gate_up;
    Matrix down;
    int first_member;
    int count;
};

struct Member {
    int token;
    float coefficient;
};

struct Task {
    int group_index;
    int first_member;
    int columns;
};

struct Scratch {
    Group* groups;
    Task* tasks;
    Member* members;
    float* activation;
};

struct Plan {
    CpuWork run;
    int token_block;
    int max_columns;
};

struct Work {
    Invocation args;
    Plan plan;
    Scratch scratch;
    int group_count = 0;
    int task_count  = 0;
};

// Grouping depends on the geometry (the per-expert index array, the activation stride) but on no ISA,
// so it is defined once in launch.cpp and instantiated for both shapes there.
template <class S> void prepare_chunk(Work&, int begin, int columns) noexcept;

// Workspace sizing only depends on geometry, so the shape dispatcher can hand these to the allocator
// without knowing anything about the worker ISA.
std::size_t capacity_h2560(int tokens, int token_block);
std::size_t capacity_h2048(int tokens, int token_block);
void launch_h2560(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);
void launch_h2048(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);

// Plan::run is a plain function pointer and each of these translation units is compiled with its own
// /arch switch, so the entry points are split by shape as well as by ISA.
void run_avx2_h2560(void*, const CpuWorkerContext&) noexcept;
void run_avx2_h2048(void*, const CpuWorkerContext&) noexcept;
void run_avx512_h2560(void*, const CpuWorkerContext&) noexcept;
void run_avx512_h2048(void*, const CpuWorkerContext&) noexcept;
void run_avx512_bf16_h2560(void*, const CpuWorkerContext&) noexcept;
void run_avx512_bf16_h2048(void*, const CpuWorkerContext&) noexcept;

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
