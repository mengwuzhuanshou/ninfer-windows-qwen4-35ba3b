#include "ops/common/cpu/avx2.h"
#include "ops/moe/kernels/cpu/nvfp4/compute.h"

namespace ninfer::ops::detail::moe_cpu::nvfp4 {
namespace {
struct Simd : common::cpu::avx2::F32 {
    static constexpr int rows = 2, max_columns = 2;
    static constexpr bool bf16_gate = false;

    static Float decode(const std::uint8_t* codes, std::uint8_t scale) noexcept {
        return common::cpu::avx2::decode_nvfp4(codes, scale);
    }
};
} // namespace

void run_avx2_h2560(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<H2560I640E512K10, Simd>(argument, worker);
}

void run_avx2_h2048(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<H2048I512E256K8, Simd>(argument, worker);
}
} // namespace ninfer::ops::detail::moe_cpu::nvfp4
