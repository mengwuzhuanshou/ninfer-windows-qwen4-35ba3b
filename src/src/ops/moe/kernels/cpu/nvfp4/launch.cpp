#include "ops/moe/kernels/cpu/nvfp4/work.h"
#include "core/layout.h"
#include "core/nvtx.h"

#include <algorithm>
#include <array>

namespace ninfer::ops::detail::moe_cpu::nvfp4 {
namespace {
template <class S, class Arena>
Scratch allocate(Arena& arena, int tokens, int token_block) {
    const int assignments = S::top_k * std::min(tokens, token_block);
    return {
        static_cast<Group*>(arena.alloc_bytes(sizeof(Group) * std::min(S::experts, assignments)).data),
        static_cast<Task*>(arena.alloc_bytes(sizeof(Task) * assignments).data),
        static_cast<Member*>(arena.alloc_bytes(sizeof(Member) * assignments).data),
        static_cast<float*>(arena.alloc(DType::FP32, {S::intermediate, assignments}).data)};
}

Matrix matrix(const WeightBankView& bank, int expert) noexcept {
    const auto& layout = bank.layout;
    const auto* base   = reinterpret_cast<const std::uint8_t*>(bank.parent->data);
    return {base + layout.codes.offset + expert * layout.codes.expert_stride,
            base + layout.scales.offset + expert * layout.scales.expert_stride,
            bank.parent
                ->matrix_scales[layout.matrix_scale_begin + expert * layout.matrix_scale_stride]};
}

template <class S> std::size_t capacity_impl(int tokens, int token_block) {
    WorkspaceLayoutBuilder layout;
    (void)allocate<S>(layout, tokens, token_block);
    return layout.peak_bytes(1);
}

template <class S>
void launch_impl(const Invocation& args, const Plan& plan, MemoryArena& arena,
                 CpuExecutionView execution) {
    Work work{
        .args = args, .plan = plan, .scratch = allocate<S>(arena, args.tokens, plan.token_block)};
    prepare_chunk<S>(work, 0, std::min(args.tokens, plan.token_block));
    nvtx::ScopedRange compute(nvtx::Name::MoeCpuCompute, nvtx::Category::Moe, work.group_count);
    execution.run(plan.run, &work);
}
} // namespace

template <class S> void prepare_chunk(Work& work, int begin, int columns) noexcept {
    std::array<int, S::experts> indices;
    indices.fill(-1);
    work.group_count = work.task_count = 0;
    const auto& args                   = work.args;
    for (int t = 0; t < columns; ++t) {
        for (int j = 0; j < S::top_k; ++j) {
            const int expert = args.ids[std::size_t(begin + t) * S::top_k + j];
            if (!participates(args.subset, args.mask, expert)) { continue; }
            auto& index = indices[expert];
            if (index < 0) {
                index                      = work.group_count++;
                work.scratch.groups[index] = {matrix(args.experts.gate_up, expert),
                                              matrix(args.experts.down, expert), 0, 0};
            }
            ++work.scratch.groups[index].count;
        }
    }
    int offset = 0;
    for (int g = 0; g < work.group_count; ++g) {
        auto& group        = work.scratch.groups[g];
        group.first_member = offset;
        offset += group.count;
        group.count = 0;
    }
    for (int t = 0; t < columns; ++t) {
        for (int j = 0; j < S::top_k; ++j) {
            const auto slot  = std::size_t(begin + t) * S::top_k + j;
            const int expert = args.ids[slot];
            if (!participates(args.subset, args.mask, expert)) { continue; }
            auto& group = work.scratch.groups[indices[expert]];
            work.scratch.members[group.first_member + group.count++] = {t, args.coefficients[slot]};
        }
    }
    for (int g = 0; g < work.group_count; ++g) {
        const auto& group = work.scratch.groups[g];
        for (int first = 0; first < group.count;) {
            const int count = std::min(work.plan.max_columns, group.count - first);
            work.scratch.tasks[work.task_count++] = {
                .group_index = g, .first_member = group.first_member + first, .columns = count};
            first += count;
        }
    }
}

// Instantiated here and declared in work.h: the ISA translation units only ever call it through this
// declaration, so the grouping code stays compiled once, without /arch flags, for every shape.
template void prepare_chunk<H2560I640E512K10>(Work&, int, int) noexcept;
template void prepare_chunk<H2048I512E256K8>(Work&, int, int) noexcept;

std::size_t capacity_h2560(int tokens, int token_block) {
    return capacity_impl<H2560I640E512K10>(tokens, token_block);
}

std::size_t capacity_h2048(int tokens, int token_block) {
    return capacity_impl<H2048I512E256K8>(tokens, token_block);
}

void launch_h2560(const Invocation& args, const Plan& plan, MemoryArena& arena,
                  CpuExecutionView execution) {
    launch_impl<H2560I640E512K10>(args, plan, arena, execution);
}

void launch_h2048(const Invocation& args, const Plan& plan, MemoryArena& arena,
                  CpuExecutionView execution) {
    launch_impl<H2048I512E256K8>(args, plan, arena, execution);
}

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
