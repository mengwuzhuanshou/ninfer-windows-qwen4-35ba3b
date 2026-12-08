---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - neroued/Qwen4-35B-A3B-NInfer
pipeline_tag: text-generation
library_name: ninfer
tags:
  - ninfer
  - qwen4
  - nvfp4
  - fp8
  - dflash2
  - moe
  - speculative-decoding
  - windows
  - cuda
  - rtx5090
  - blackwell
---

# NInfer Windows Qwen4-35B-A3B ｜ NInfer Windows 版 Qwen4-35B-A3B

A Windows x64 / CUDA 13.3 port of the [NInfer](https://github.com/Neroued/ninfer) engine,
built and tuned for [Qwen4-35B-A3B](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer)
on a single RTX 5090 (32 GB, `sm_120a`): DFlash2 speculative decode (`K=7`), NVFP4 routed-MoE
experts, FP8 KV, the ~10.7 GiB PLE table resident in Host RAM, 262,144-token context.

NInfer 引擎的 Windows x64 / CUDA 13.3 移植，面向单张 RTX 5090（32 GB，`sm_120a`）运行
Qwen4-35B-A3B：DFlash2 投机解码（K=7）、NVFP4 路由专家、FP8 KV、约 10.7 GiB 的 PLE 表驻留
Host RAM、262,144 token 上下文。

> **Weights are not redistributed here.** The model is a single-file NInfer v3 artifact
> published by the engine's author — download it from
> [neroued/Qwen4-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer).
> The NVFP4 conversion and calibration are upstream's work; nothing in this repository
> re-quantizes or modifies the weights.
>
> **权重不在本仓分发。** 模型是引擎作者发布的单文件 NInfer v3 artifact，请从
> [neroued/Qwen4-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer) 下载。
> NVFP4 转换与校准都是上游完成的，本仓不含任何重新量化或修改过的权重。

## Repository layout ｜ 目录

| Path | Content |
|---|---|
| `bin/ninfer.exe` | Prebuilt engine (Windows x64, MSVC 19.38, CUDA 13.3, `sm_120a`) |
| `bin/*.dll` | Runtime DLLs the exe links: FFmpeg 8 (avformat/avcodec/avutil/swscale/swresample), libjpeg-turbo, libcurl, zlib — unmodified binaries from the vcpkg build |
| `src/` | Engine source: upstream NInfer `22fefbb3` plus this Windows port |
| `launch/start-qwen4.bat` | Launcher: environment gate, VRAM budget cap, 3 boot attempts |

`ninfer.exe` SHA-256: `428e3999ed86b6e2f681f86be42a40b858348b5232f7adca3a465e92a49b2bd4`
(583,475,712 bytes). The exe is a busybox build (`serve`, `chat`, `perplexity`).

## Download the model ｜ 下载模型

```bat
hf download neroued/Qwen4-35B-A3B-NInfer qwen4_35b_a3b.ninfer --local-dir models
```

(or use any downloader and put the file at `models\qwen4_35b_a3b.ninfer`).

Tested with upstream revision `9d2d7d030a6266a15daec5eb447374420c244a95` (34,205,682,944 bytes).
Upstream's current revision `1aecb886299af09513dd714caf5c608ea836c24c` (2026-12-07,
34,205,684,228 bytes, the MTP weight update) is the same v3 artifact format and should load as
well; please report if it does not.

## Quick start ｜ 快速开始

```bat
launch\start-qwen4.bat
```

- Defaults: `127.0.0.1:8080`, model id `Qwen4-35B-A3B`. Override with `NINFER_PORT`,
  `NINFER_HOST`, `NINFER_MODEL`.
- OpenAI-compatible endpoints: `/v1/chat/completions` and `/v1/responses`.
- Agent clients (Qoder BYOK): base URL `http://127.0.0.1:8080/v1`, model `Qwen4-35B-A3B`.
  The Responses transport accepts the fields the Qoder SDK sends
  (`include: ["reasoning.encrypted_content"]`, `reasoning.summary`) and ignores them — the
  Engine has no representation for either. `reasoning.context`, `reasoning.generate_summary`
  and `reasoning.mode` change the prompt and stay refused.
- Engine output stays in the console window. Set
  `NINFER_EXTRA=--request-log-jsonl logs\qwen4-requests.jsonl` for per-request JSONL records;
  `/metrics` is on the same port.

## Requirements ｜ 运行条件

- **RTX 5090 (32 GB, `sm_120a`) only.** Pre-Blackwell GPUs are not supported by this build.
- Windows 10/11 x64; NVIDIA driver with CUDA 13.x support (tested with driver API 13.5).
- Microsoft Visual C++ 2015-2022 Redistributable (x64). `MSVCP140_ATOMIC_WAIT.dll` is not
  bundled here — install the redistributable if Windows does not already provide it.
- **One engine per GPU.** The launcher refuses to start while another `ninfer*` process is
  resident; a second instance turns decode into a 12–28× slow state.
- **Headroom at boot:** ≥ 46 GB free commit (the boot's private commit is ~46 GB),
  ≥ 28 GB free physical, ≥ 26,624 MiB free VRAM. The launcher caps the device budget at
  `gpu_free − 2048 MiB` and refuses below 24 GiB. This is measured, not conservative:
  the boot holds ~26.4 GiB of device allocations (19.96 GiB weights + ~6.0 GiB shared KV/State
  pool), the 10.7 GiB PLE table in Host RAM and a 2 GiB pinned host cache. Starting short of
  commit or VRAM makes WDDM back the engine's own allocations with system memory — a 6–25×
  decode collapse that looks exactly like a performance regression.

## What the port adds ｜ 移植内容（相对上游）

- **Win32 I/O layer**: IOCP async read queue in place of `io_uring`;
  `FILE_FLAG_NO_BUFFERING` 4 KiB-aligned direct reads.
- **Win32 CPU topology and affinity**: `GetLogicalProcessorInformationEx`,
  `SetThreadAffinityMask`.
- **MSVC 19.38 / CUDA 13.3 build**: `/Zc:preprocessor /utf-8` injected via `CL`, TMA descriptor
  device blocks for MSVC, fp8 dot and AVX-512 BF16 fallbacks, static CUDA runtime.
- **CPU `routed_swiglu` NVFP4 kernels for both expert geometries of this artifact**
  (`h2560/i640/e512/k10` and `h2048/i512/e256/k8`). A boot that the offload planner pushes to
  CPU no longer dies with `routed_swiglu CPU: unsupported profile`; both shapes are covered by
  an FP64-oracle unit test.
- **Qwen4 PLE host/disk placement** on Windows (page-aligned allocation, no `madvise`).
- **OpenAI Responses leniency for agent clients** (see Quick start), plus history ordering
  left unchanged (the client's item order already validates).
- **Commit-aware Host reservation gate** and commit metrics; per-request JSONL logging.

## Measured ｜ 实测

This build, one RTX 5090, Windows desktop co-tenants holding ~5 GB of VRAM:

| Case | Result |
|---|---|
| DFlash2 `K=7`, `C=4`, structured-JSONL 16,384-token wave (greedy) | **2,898 tok/s** aggregate, 92.7% acceptance, 2.58 ms/step |
| Upstream Linux report, same artifact and workload family, `C=4` | 2,754 tok/s (different prompts/seeds — same band, not a controlled A/B) |
| Real agent traffic (Qoder, 450 requests, `T=1.0 / top_k=20`, 80k–200k context) | **420.9 tok/s** decode aggregate; per request median 398 tok/s (p25 372, p75 431) |
| Prefill, real traffic | ~24,200 tok/s |
| TTFT | median 0.12 s, p90 0.36 s |
| Boot to `/health` 200 | ~9 s with weights warm in the OS cache |

Interactive turns are much slower than the saturation figures because speculative acceptance
collapses at `T=1.0` (28% here vs 92.7% on the greedy probe) — that is sampling, not the port.
Per-round cost is flat (~6.3 ms) from 40k to 200k context; context length is not the limiter
in that range.

## Build from source ｜ 从源码构建

MSVC 2022 (19.38), CUDA 13.3 toolkit, CMake ≥ 3.28, vcpkg manifest (`src/vcpkg.json`):

```bat
set CL=/Zc:preprocessor /utf-8 /d2FH4-
cmake --preset rtx5090-release
cmake --build build/rtx5090-release --config Release --target ninfer-unified
```

MSBuild's header tracker is broken in this tree (`warning MSB8074`): after editing a header,
touch every `.cpp/.cu` that includes it, or the change silently never reaches the binary.
The shipped exe is `ninfer-unified` (busybox: `serve`, `chat`, `perplexity`).

Note: the source tree is the engine at upstream `22fefbb3` with the Windows port applied;
`third_party/` is vendored upstream.

## License ｜ 许可

Apache License 2.0 (see `LICENSE`). Attribution for the upstream engine, the Windows port
reference, the base model and the DFlash2 draft is in `NOTICE`.