#include "runtime/observability/snapshot.h"

#include "core/device.h"
#include <chrono>

namespace ninfer::runtime {

std::uint64_t observation_time_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

PhysicalMemorySample sample_physical_memory(Device device) {
    const auto sample = device_memory_snapshot(device);
    // Designators, not position: the sample carries same-typed byte counts whose
    // order has already been the quiet half of a bug.
    return PhysicalMemorySample{.cuda_total_bytes        = sample.total_bytes,
                                .cuda_free_bytes         = sample.cuda_free_bytes,
                                .system_total_bytes      = sample.system_total_bytes,
                                .system_available_bytes  = sample.system_available_bytes,
                                .system_commit_available_bytes
                                    = sample.system_commit_available_bytes,
                                .shared_physical_memory  = sample.shared_physical_memory,
                                .sampled_ns              = observation_time_ns()};
}

} // namespace ninfer::runtime
