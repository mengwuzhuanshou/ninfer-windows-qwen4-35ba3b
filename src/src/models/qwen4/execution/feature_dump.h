#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::models::qwen4::execution {

// Opt-in DFlash2 training-data capture, off unless NINFER_FEATURE_DUMP names a directory.
//
// The DFlash2 draft consumes the target residual stream after the configured taps
// (profile.cpp maps target_layer_ids[i] onto text.feature_slots[i + 1]). That [taps * hidden,
// rows] BF16 block is the only training input we cannot rebuild from the artifact, so the last
// tap copy writes it out together with the prompt token IDs. One record per prefill call, which
// means one record per request when the prefill is not chunked.
//
// It exists to produce data for draft retraining; it is never on in a serving process, it is
// skipped while a CUDA graph is being captured, and it only covers the last slot because earlier
// slots are already complete at that point. Multi-rank execution would need per-rank stitching,
// so records are written only when the rank count is one.
void maybe_dump_features(const Tensor& features, const Tensor& ids, std::size_t slot,
                         std::size_t taps, std::size_t ranks, CudaExecutionView cuda) noexcept;

} // namespace ninfer::models::qwen4::execution
