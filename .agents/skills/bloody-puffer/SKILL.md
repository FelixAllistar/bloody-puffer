---
name: bloody-puffer
description: Build, optimize, and benchmark ultra-fast CPU (staticlib) and GPU (LLVM IR -> NVPTX .ptx) PufferLib 5.0 RL environments in the Blood programming language, and diagnose/patch Blood compiler or stdlib bottlenecks when Blood lags behind C or CUDA.
---

# Bloody Puffer — Fast Blood CPU & GPU Envs for PufferLib 5.0

Use this skill whenever building or optimizing a Blood (`blood-lang.org` / `anomalyco/blood`) environment inside PufferLib 5.0 (CPU via `--emit staticlib`, or GPU via `--emit ir` -> NVPTX `.ptx`).

Read the general Blood language skill first if needed: `~/.gemini/config/skills/blood/SKILL.md`.

---

## 1. Choosing CPU vs GPU

| Env workload | Target | Architecture | Expected speed |
|---|---|---|---|
| Complex, branchy, stateful games (roguelikes, RPGs, strategy, board games) | **Blood CPU** (`staticlib`) | `PUF_CPU_STEP_BATCH` + `PUF_CPU_RESET_BATCH` in `pufferl.cu` + thin `ocean/<env>/<env>.h` shim | **0.80–1.00x** of peak flat C (often **faster** than stock pointer-chasing C envs) |
| Math/physics/grid envs with massive parallelism (Cartpole, Breakout, continuous control) | **Blood GPU** (`.ptx`) | `blood build --emit ir` -> `blood_to_ptx.py` -> `opt-19` + `llc-19 -march=nvptx64` -> `ptxas` -> embedded `*_ptx.h` -> `cuModuleLoadData` / `cuLaunchKernel` inside PufferLib `--cu` CUDA Graphs | **~1.0x of native CUDA C++** (e.g. Breakout: 1.4M SPS, 14.3s vs 14.4s CUDA C++ on GTX 1060) |

Reference templates in this repo:
- **CPU SIMD8 SoA:** `pufferlib/ocean/cartpole_blood/`
- **CPU + GPU Dual (bf16 obs, collisions, bitmask):** `pufferlib/ocean/breakout_blood/`

---

## 2. CPU Blood Env Recipe (`--emit staticlib`)

### Mandatory rules for C-level throughput
1. **NEVER cross C -> Blood per env (`chunk = 1`).**
   Every `@export` call runs `_setjmp`, `__blood_trap_guard_reset`, `__blood_export_enter`/`leave`, and $O(k^2)$ pairwise slice-overlap checks across `mut [T]` args (~3–4x slowdown if called per env).
   - Always define `PUF_CPU_RESET_BATCH` and `PUF_CPU_STEP_BATCH` in `ocean/<env>/<env>.h` (hooked in `src/pufferl.cu`), so PufferLib calls Blood **once per OpenMP thread chunk** (256–1024 envs/call).
   - **Put `#pragma omp parallel` inside a `static inline` C helper function, NOT `_Pragma("omp ...")` inside a macro** (`nvcc` silently ignores `_Pragma` in macro expansions!).
   - Guard `<omp.h>` with `#ifdef _OPENMP` so `--cpu` standalone builds (compiled without OpenMP) still build cleanly.
2. **Register foreign OpenMP threads once per thread:**
   ```c
   static inline void ensure_blood_thread(void) {
       static __thread int entered = 0;
       if (__builtin_expect(!entered, 0)) { blood_thread_enter(); entered = 1; }
   }
   ```
3. **Flat contiguous state, zero heap allocs per step:**
   - Keep a contiguous `State` array (or SoA float arrays) in C, NOT mixed inside PufferLib's cold `struct Env` fields.
   - Store small grids/boards inline (`[u8; 108]` or `u32` bitmasks) inside `@repr(C)` structs instead of `Vec` or `calloc` pointers.
   - Aggregate episode logs into a tiny `mut log_agg: [f32]` (5–7 floats) per thread chunk inside Blood, then add to `envs[lo].log` in O(1) in C — avoids an extra per-env sync loop and avoids adding extra slice parameters to `@export`.
4. **Minimize `@export` `mut` slice parameter count:**
   Blood checks pairwise pointer-range overlap on all $\binom{k}{2}$ pairs of mutable slices at `@export` entry. Pack related per-env scalars into one `@repr(C)` struct (or keep slice counts small) to avoid multi-KB entry wrappers.
5. **Write `bf16` observations directly inside Blood when `PRECISION_FLOAT` is off:**
   ```blood
   @inline(always) @overflow(wrap)
   priv fn f32_to_bf16(v: f32) -> u16 {
       let b = v.to_bits()
       let lsb = (b >> 16) & 1
       ((b + 0x7fff + lsb) >> 16).to_u16()
   }
   ```
   Pass `(uint16_t*)observations` from C when `defined(from_float) && !defined(PRECISION_FLOAT)`.
6. **Check generated C struct names:**
   When `lib.blood` declares `namespace foo;`, `--emit-header` names exported structs `foo_MyState`. Add `typedef foo_MyState MyState;` in the `.h` shim. Always rely on the auto-generated `_Static_assert(sizeof(...))` checks.

---

## 3. GPU Blood Env Recipe (`--emit ir` -> NVPTX `.ptx`)

No compiler fork is needed! Blood's LLVM IR lowers cleanly to NVIDIA PTX:

1. **Declare GPU thread/block intrinsics as an `extern service`:**
   ```blood
   extern service Gpu {
       fn tid_x() -> u32 = "blood_gpu_tid_x";
       fn bid_x() -> u32 = "blood_gpu_bid_x";
       fn bdim_x() -> u32 = "blood_gpu_bdim_x";
   }
   ```
   Provide `Gpu` in a dummy `pub fn main() -> u8` root that calls your kernel functions so `blood build --emit ir` emits them in `*shard_0.ll`.
2. **Match PufferLib's `Env` struct byte-for-byte (`Log` at offset 0):**
   - `pufferl.cu`'s GPU `log_reduce` reads `envs[i].log` (offset 0) and `envs->num_agents` using `sizeof(Env)`.
   - Mirror `Agent agents[1]` (48 bytes on x86-64: 5 pointers + `int policy` + 4B pad) in Blood `@repr(C) pub struct GpuEnv` as six `u64` pad fields, and enforce exact layout in C with `static_assert(sizeof(Env) == ...)` and `static_assert(offsetof(...))`.
3. **Keep device kernels strictly in the GPU kernel subset:**
   - Zero heap/arena allocations (`Vec`, `Map`, `String` forbidden inside kernel bodies).
   - Mark all device helpers `@inline(always)` and hot wrapping/bitmask functions `@overflow(wrap)`.
   - Use domain-accurate inline FMA polynomials (or `libdevice.10.bc`) instead of cold host trig fallbacks (`sin_cos_slow32`).
   - Pack small boolean grids into `u32` bitmasks (e.g., 4 x `u32` for 128 bricks) so each thread's state fits in registers/L1.
4. **Compile LLVM IR -> `.ptx` -> embedded C header (`blood_to_ptx.py`):**
   - Replace target datalayout/triple with `nvptx64-nvidia-cuda`, strip x86 `align 64` and host `main`/non-device functions (note: PTX forbids `.` in visible symbol names, so keep only device functions internal/inlined under clean `ptx_kernel` entrypoints).
   - Map `blood_gpu_{tid,bid,bdim}_x` -> `@llvm.nvvm.read.ptx.sreg.{tid,ctaid,ntid}.x`, `@blood$std.f32.{fma,min,max}` -> `@llvm.{fma,minnum,maxnum}.f32`, `@__blood_trap_*` -> `@llvm.trap()` (replacing `@.site_*` with `null`).
   - Emit `define ptx_kernel void @kernel_name(ptr %p, i64 %n, ...)` wrappers that build stack `{ ptr, i64 }` slices and call the `alwaysinline` Blood kernel; `opt-19 -O3` SROAs the allocas away completely.
   - Run `opt-19 -O3` -> `llc-19 -march=nvptx64 -mcpu=sm_<CC> -O3` -> validate with `ptxas -arch=sm_<CC> out.ptx -o /dev/null`.
   - Embed `out.ptx` into `*_ptx.h` (`static const unsigned char ...[]`) so the trainer binary is self-contained.
5. **Launch via CUDA Driver API in `ocean/<env>/<env>.cu`:**
   - Link with `-L/usr/local/cuda/lib64/stubs -lcuda`.
   - Call `cudaFree(0)` once in `puf_vec_create` before `cuModuleLoadData` to ensure the CUDA context exists.
   - Launch with `cuLaunchKernel(..., (CUstream)g_gpu.stream, params, NULL)` — this captures natively inside PufferLib 5.0's **CUDA Graphs** with zero changes to `src/pufferl.cu`.

---

## 4. Performance Audit Checklist (What Agents MUST Inspect!)

Never guess why a Blood env is slower than C. Always run `objdump -dr` on `lib<env>.a` (or inspect `blood build --emit ir` `*shard_0.ll`) and check every item below in order:

1. **Out-of-line helper calls in hot loops (`objdump -dr | grep call`):**
   - Blood's `@inline` is only a hint; multi-caller helpers (`step_one`, `write_obs_bf16`) frequently stay out-of-line and kill L1 cache under multi-threading.
   - **Fix:** Use `@inline(always)` on hot per-env helpers (gave `23.97M -> 39.32M SPS` on 16T Breakout!).
2. **Cross-shard `std.simd` method calls & scalarized `.abs()`:**
   - Calling `std.simd.f32x8.mul(a, b)`, `.add`, `.sub`, `.div` can emit cross-shard `call ... sret` instructions!
   - `std.simd.f32x8.abs(v)` currently scalarizes via `to_array` / `from_array`!
   - **Fix:** Use native vector operators `a + b`, `a - b`, `a * b`, `a / b`, `-v` directly on `simd<f32, 8>`, and replace `abs(x) > lim` with `(x > lim) | (-x > lim)` (or `max(x, -x)`).
3. **Surviving runtime bounds checks blocking auto-vectorization (`grep -c 'trap_bounds'`):**
   - Blood's prover proves `let b = i * 4; obs[b + 0..31]` (`0` traps!) when guarded by `if obs.len() < n * 4 { return }` and `while i + 8 <= n`.
   - It currently **misses** nested `for k in 0..8u64 { let idx = i + k; let base = idx * 4; obs[base + c] }` (issue `#816`), leaving 32 `cmp`/`jae` traps that stop LLVM from vectorizing scatter loops.
   - **Fix in env code:** Hoist `let b = i * K` out of the inner fixed-width step (`obs[b + 0..K*8-1]`) and put `if dst.len() < n * K { return }` as its own guard. Verify `trap_bounds` drops to `0` in `objdump`.
4. **Checked integer overflow inside tight loops (`grep 'trap_integer_overflow'` or `vpcmpgtd` on SIMD `+`):**
   - Plain `a + b` on `simd<i32, 8>` emits a 6-instruction SIMD overflow trap check!
   - **Fix:** Use `std.simd.i32x8.wrapping_add` or `@overflow(wrap)` on RNG, hashing, bitmask, bf16 bit-packing, and tick-increment helpers where wrap/boundedness is guaranteed.
5. **Scalar `std.f32.sin_cos` and missing SIMD trig:**
   - `std.f32.sin_cos` currently doesn't emit FMA in Cody-Waite/polynomial evaluation (issue `#817`), and `std.simd` has no trig functions yet.
   - **Fix:** For bounded RL angles (e.g., Cartpole `|theta| <= 0.21`, Breakout `|angle| <= pi/4`), use an inline `std.f32.fma` / `std.simd.f32x8.fma` Taylor polynomial accurate to `< 1e-8`.
6. **Multi-thread scaling check (1T / 2T / 4T / 8T / 16T):**
   - Blood's `@export` runtime has zero locks/atomics (pure TLS), so poor 16T scaling usually means either (a) memory bandwidth saturation on large obs, (b) L1 I-cache pressure from un-inlined helpers (`@inline(always)`), or (c) too-small chunk sizes causing `@export` `_setjmp` overhead to dominate.
   - Always run a standalone C vs Blood micro-benchmark with **identical flat memory layout & RNG** (no cheating!) alongside end-to-end `./puffer train` numbers.

---

## 5. When & How to Patch the Blood Compiler Itself

Local compiler checkout: `/home/felix/puffertank/forks/blood` (keep Blood compiler changes separate from PufferLib; `anomalyco/blood` does not accept external PRs, so file clean minimal issues on GitHub and keep local patches minimal).

### Where key passes live
- **Bounds-check / affine prover:** `compiler/prove/kernel/facts.blood` (`facts_proves_le_inner`, `facts_scaled_chain_bound`) & `compiler/prove/kernel/propagate.blood` (`facts_proves_scaled_bridge`)
- **Stdlib math & SIMD:** `std/math/trig.blood`, `std/simd.blood`
- **LLVM emission & `@export` wrappers:** `compiler/llvm/`

### Fast compiler workflow & timings (observed on this machine)
```sh
cd /home/felix/puffertank/forks/blood
blood load --stage-only .                                     # ~40s once per checkout
blood check compiler/prove/kernel/facts.blood                 # ~0.2-1s incremental
blood test compiler/prove/verify_bir_domain_tests.blood       # a few seconds
blood build --dev blood.drive.main -o /tmp/blood-dev          # ~7m cold, fast incremental
/tmp/blood-dev build --std-store /tmp/blood-std-store-dev     # ~3m (must match blood-dev format!)
BLOOD_STD_STORE=/tmp/blood-std-store-dev /tmp/blood-dev build ...
```
- **Always check `blood update --check` first** — upstream ships multiple releases per week (e.g. `0.0.19 -> 0.0.23` in 3 days).
- **Before filing an upstream GitHub issue on `anomalyco/blood`:**
  1. Search existing issues (`gh issue list -R anomalyco/blood --search ...`) to avoid duplicates.
  2. Verify the root cause in `objdump -d` / `--emit ir` (don't guess!).
  3. Build a 15-line standalone reproducer and confirm with interleaved benchmarks.
  4. Verify Blood doesn't already have an annotation/feature (`@inline(always)`, `@overflow(wrap)`, `blood guide perf`, `blood guide ffi`).
