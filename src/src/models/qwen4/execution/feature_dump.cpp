#include "models/qwen4/execution/feature_dump.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer::models::qwen4::execution {
namespace {

// NFD1: one prefill's DFlash2 target features plus the prompt token IDs they belong to.
// The payload keeps the engine's memory order, which is already [rows, cols] row-major:
// features is allocated as {cols = taps * hidden, rows} with nb[0] = 2, so element
// (column, row) sits at byte 2 * (column + cols * row).
struct Header {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t rows;
    std::uint32_t columns;
    std::uint32_t ids;
    std::uint32_t dtype;
    std::uint32_t sequence;
    std::uint32_t reserved;
};
static_assert(sizeof(Header) == 32, "feature dump header must stay 32 bytes");

struct Sink {
    std::mutex mutex;
    std::string directory;
    std::vector<std::uint8_t> staging;
    void* pinned    = nullptr;
    std::size_t capacity = 0;
    std::uint32_t sequence = 0;
    bool failed = false;
};

Sink& sink() {
    static Sink instance;
    return instance;
}

// Resolved once: an unset or empty NINFER_FEATURE_DUMP leaves every call a single branch.
const char* dump_directory() {
    static const std::string value = [] {
        const char* raw = std::getenv("NINFER_FEATURE_DUMP");
        return std::string(raw != nullptr && *raw != '\0' ? raw : "");
    }();
    return value.empty() ? nullptr : value.c_str();
}

bool ensure_pinned(Sink& state, std::size_t bytes) {
    if (state.capacity >= bytes) return true;
    if (state.pinned != nullptr) {
        cudaFreeHost(state.pinned);
        state.pinned = nullptr;
        state.capacity = 0;
    }
    const std::size_t wanted = bytes + (bytes >> 2) + (1U << 20);
    if (cudaMallocHost(&state.pinned, wanted) != cudaSuccess) {
        cudaGetLastError();
        state.failed = true;
        return false;
    }
    state.capacity = wanted;
    return true;
}

std::string padded(std::uint32_t value) {
    auto text = std::to_string(value);
    return std::string(8 - (text.size() < 8 ? text.size() : 8), '0') + text;
}

} // namespace

void maybe_dump_features(const Tensor& features, const Tensor& ids, std::size_t slot,
                         std::size_t taps, std::size_t ranks, CudaExecutionView cuda) noexcept {
    const char* directory = dump_directory();
    if (directory == nullptr || features.data == nullptr) return;
    if (slot + 1 != taps || ranks != 1) return;

    const std::size_t columns = static_cast<std::size_t>(features.ne[0]);
    const std::size_t rows    = static_cast<std::size_t>(features.ne[1]);
    if (columns == 0 || rows == 0) return;
    const std::size_t payload = columns * rows * sizeof(std::uint16_t);

    try {
        auto& state = sink();
        std::lock_guard<std::mutex> guard(state.mutex);
        if (state.failed) return;

        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda.stream(), &capturing) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        if (capturing != cudaStreamCaptureStatusNone) return;

        if (state.directory.empty()) {
            std::filesystem::create_directories(directory);
            state.directory = directory;
        }
        if (!ensure_pinned(state, payload)) return;

        const std::size_t id_count =
            static_cast<std::size_t>(ids.numel()) < rows ? static_cast<std::size_t>(ids.numel())
                                                         : rows;
        const std::size_t id_bytes = id_count * sizeof(std::int32_t);
        if (!ensure_pinned(state, payload + id_bytes)) return;

        auto* host = static_cast<std::uint8_t*>(state.pinned);
        if (id_bytes != 0 && ids.data != nullptr) {
            if (cudaMemcpyAsync(host, ids.data, id_bytes, cudaMemcpyDeviceToHost, cuda.stream()) !=
                cudaSuccess) {
                cudaGetLastError();
                return;
            }
        }
        if (cudaMemcpyAsync(host + id_bytes, features.data, payload, cudaMemcpyDeviceToHost,
                            cuda.stream()) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        if (cudaStreamSynchronize(cuda.stream()) != cudaSuccess) {
            cudaGetLastError();
            return;
        }

        Header header{};
        header.magic    = 0x3144464E; // 'NFD1' little-endian
        header.version  = 1;
        header.rows     = static_cast<std::uint32_t>(rows);
        header.columns  = static_cast<std::uint32_t>(columns);
        header.ids      = static_cast<std::uint32_t>(id_count);
        header.dtype    = 2; // BF16 payload
        header.sequence = state.sequence++;

        const auto path = std::filesystem::path(state.directory) / ("record-" + padded(header.sequence) + ".bin");
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(reinterpret_cast<const char*>(host),
                  static_cast<std::streamsize>(id_bytes + payload));
        if (!out) state.failed = true;
    } catch (...) {
        // A capture failure must never take down inference; the caller sees nothing.
        sink().failed = true;
    }
}

} // namespace ninfer::models::qwen4::execution
