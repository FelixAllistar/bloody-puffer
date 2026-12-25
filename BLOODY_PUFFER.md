# Bloody Puffer — Blood CPU & GPU (NVPTX) RL Environments on PufferLib 5.0

Clean fork of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib) (`5.0`) adding first-class support for RL environments written in [Blood](https://github.com/anomalyco/blood) (`0.0.23`, zero `unsafe`):

- **CPU Blood (`--emit staticlib`)**: Batched OpenMP dispatch via an 8-line `PUF_CPU_STEP_BATCH` / `PUF_CPU_RESET_BATCH` hook in `src/pufferl.cu`.
- **GPU Blood (`--emit ir` -> NVPTX `.ptx`)**: Pure Blood GPU kernels compiled via `blood build --emit ir` -> `opt-19` -> `llc-19 -march=nvptx64` -> `ptxas` -> embedded `.ptx` launched directly onto PufferLib's CUDA stream & CUDA Graphs via the CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`).

## Included Blood Environments

- **`ocean/breakout_blood/`** (CPU + GPU PTX): Full 6x18 Breakout engine (swept collisions, 108-brick bitmask, direct `bf16` observations, zero `unsafe`).
- **`ocean/cartpole_blood/`** (CPU SIMD8 SoA): Portable zero-`unsafe` `std.simd.f32x8` Cartpole with zero surviving bounds checks.
- **`.agents/skills/bloody-puffer/SKILL.md`**: Agent engineering guide for writing, profiling, and optimizing Blood CPU/GPU PufferLib envs.

## Quick Start

Requires Blood `0.0.23+` (`~/.blood/bin/blood`), CUDA toolkit, and LLVM 19 (`opt-19`, `llc-19`) for `--cu` GPU PTX builds:

```sh
# GPU Blood Breakout (pure Blood -> LLVM IR -> NVPTX .ptx -> CUDA Graphs)
./build.sh breakout_blood --cu
./puffer train --train.total_timesteps=65000000

# CPU Blood Breakout (staticlib + bf16 obs)
./build.sh breakout_blood
./puffer train --train.total_timesteps=15000000

# CPU Blood Cartpole (SIMD8 SoA staticlib)
./build.sh cartpole_blood
./puffer train --train.total_timesteps=10000000
```

## Benchmarks (Ubuntu 24.04 x86-64, Clang 19, Blood 0.0.23, GTX 1060 3GB `sm_61`)

| Benchmark | Blood `0.0.23` (zero `unsafe`) | C / CUDA C++ | Notes |
|---|---:|---:|---|
| **GPU Breakout PPO (20M steps, CUDA Graphs)** | **1.4M SPS (`14.28s`)**, score `433.8` | **1.4M SPS (`14.40s`)**, score `399.0` | Ties hand-tuned CUDA C++ `breakout.cu` |
| **GPU Breakout Full Solve (65M steps)** | **1.4M SPS (`50.7s`)**, avg `855.4 / 864` | — | Eval **864 / 864** (`perf = 1.000`) |
| **CPU Breakout PPO (15M steps, 8T, `bf16`)** | **873.7K SPS (`20.2s`)** | **776.9K SPS (`24.3s`)** (stock `breakout.h`) | Flat inline bricks + batched FFI |
| **CPU Breakout Pure Micro-Bench (16T, flat `bf16`)** | **39.32 M SPS** | **47.66 M SPS** (`clang -O3 -march=native`) | **0.82x** of peak flat C |
| **CPU Cartpole PPO (10M steps, SIMD8 SoA)** | **975.0K SPS** (`Env` 97ms), `199.98 / 200` | **809.1K SPS** (`Env` 295ms) | 0 bounds traps, 421.4M SPS pure CPU |
