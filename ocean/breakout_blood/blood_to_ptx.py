#!/usr/bin/env python3
"""Minimal Blood LLVM IR -> NVIDIA PTX (.ptx) compiler pass."""
import glob
import os
import re
import subprocess
import sys

NVPTX_DATALAYOUT = (
    'target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"'
)
NVPTX_TRIPLE = 'target triple = "nvptx64-nvidia-cuda"'


def find_shard(ir_dir: str) -> str:
    for p in sorted(glob.glob(os.path.join(ir_dir, "*shard_0.ll"))):
        txt = open(p).read()
        if "gpu_breakout_step" in txt:
            return p
    raise RuntimeError(f"Could not find gpu_breakout_step in {ir_dir}")


def extract_device_ir(src: str) -> tuple[str, str, str]:
    lines = src.splitlines()
    out = [
        NVPTX_DATALAYOUT,
        NVPTX_TRIPLE,
        "",
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone",
        "declare void @llvm.trap() noreturn nounwind",
        "declare float @llvm.fma.f32(float, float, float) nounwind readnone",
        "declare float @llvm.minnum.f32(float, float) nounwind readnone",
        "declare float @llvm.maxnum.f32(float, float) nounwind readnone",
        "declare void @llvm.assume(i1 noundef)",
        "declare i32 @llvm.fptosi.sat.i32.f32(float) nounwind readnone",
        "declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)",
        "declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)",
        "declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)",
        "",
        "; Device stubs for Blood std.f32 helpers & traps",
        "define internal fastcc float @__dev_f32_fma(float %a, float %b, float %c) alwaysinline {",
        "  %r = call float @llvm.fma.f32(float %a, float %b, float %c)",
        "  ret float %r",
        "}",
        "define internal fastcc float @__dev_f32_min(float %a, float %b) alwaysinline {",
        "  %r = call float @llvm.minnum.f32(float %a, float %b)",
        "  ret float %r",
        "}",
        "define internal fastcc float @__dev_f32_max(float %a, float %b) alwaysinline {",
        "  %r = call float @llvm.maxnum.f32(float %a, float %b)",
        "  ret float %r",
        "}",
        "define internal void @__blood_trap_bounds(ptr %site, i64 %idx, i64 %len) cold noreturn alwaysinline {",
        "  call void @llvm.trap()",
        "  unreachable",
        "}",
        "define internal void @__blood_trap_bounds_check(ptr %site) cold noreturn alwaysinline {",
        "  call void @llvm.trap()",
        "  unreachable",
        "}",
        "define internal void @__blood_trap_integer_overflow(ptr %site) cold noreturn alwaysinline {",
        "  call void @llvm.trap()",
        "  unreachable",
        "}",
        "define internal i32 @blood_gpu_tid_x() alwaysinline {",
        "  %r = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
        "  ret i32 %r",
        "}",
        "define internal i32 @blood_gpu_bid_x() alwaysinline {",
        "  %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()",
        "  ret i32 %r",
        "}",
        "define internal i32 @blood_gpu_bdim_x() alwaysinline {",
        "  %r = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()",
        "  ret i32 %r",
        "}",
        "",
    ]

    reset_sym = None
    step_sym = None
    in_fn = False
    keep_fn = False
    site_globals = []
    type_defs = []

    for line in lines:
        if line.startswith("%") and " = type " in line:
            type_defs.append(line)
            continue
        if line.startswith("@.site_"):
            site_globals.append(line)
            continue
        if line.startswith("define "):
            in_fn = True
            # Drop host main() and any non-device functions
            if ".main$" in line or "breakout_blood_gpu" not in line:
                keep_fn = False
                continue
            keep_fn = True
            m_rst = re.search(r"(@blood\$[^\s(]*gpu_breakout_reset\$[0-9a-f]+)", line)
            if m_rst:
                reset_sym = m_rst.group(1)
            m_stp = re.search(r"(@blood\$[^\s(]*gpu_breakout_step\$[0-9a-f]+)", line)
            if m_stp:
                step_sym = m_stp.group(1)
            # Strip x86 align 64 on function definitions (not valid/needed on NVPTX)
            clean = re.sub(r"\balign 64\b", "", line)
            # Force alwaysinline on kernel impls so ptx_kernel wrapper SROAs slice allocas
            if (m_rst or m_stp) and "alwaysinline" not in clean:
                clean = clean.replace(" #0 {", " alwaysinline #0 {")
            out.append(clean)
            continue
        if in_fn:
            if keep_fn:
                # Redirect std.f32.{fma,min,max} calls to our inline device wrappers
                line = re.sub(r"@blood\$std\.f32\.fma\$[0-9a-f]+", "@__dev_f32_fma", line)
                line = re.sub(r"@blood\$std\.f32\.min\$[0-9a-f]+", "@__dev_f32_min", line)
                line = re.sub(r"@blood\$std\.f32\.max\$[0-9a-f]+", "@__dev_f32_max", line)
                # Drop host @.site_ pointers in trap calls (device traps ignore site)
                line = re.sub(r"@\.site_[A-Za-z0-9_.$]+", "null", line)
                # Remove !prof metadata references if not emitted
                line = re.sub(r", !prof ![0-9]+", "", line)
                out.append(line)
            if line == "}":
                in_fn = False
                keep_fn = False

    if not reset_sym or not step_sym:
        raise RuntimeError(f"Missing kernel symbols: reset={reset_sym}, step={step_sym}")

    # Emit only referenced @.site_ globals
    body_text = "\n".join(out)
    used_sites = [g for g in site_globals if g.split(" = ")[0] in body_text]

    # NVPTX ptx_kernel entry wrappers
    wrappers = f"""
define ptx_kernel void @gpu_breakout_reset(
    ptr %envs_p, i64 %envs_n,
    ptr %obs_p, i64 %obs_n,
    ptr %rew_p, i64 %rew_n,
    ptr %term_p, i64 %term_n
) #0 {{
  %s0 = alloca {{ ptr, i64 }}, align 8
  store ptr %envs_p, ptr %s0, align 8
  %s0_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s0, i32 0, i32 1
  store i64 %envs_n, ptr %s0_l, align 8

  %s1 = alloca {{ ptr, i64 }}, align 8
  store ptr %obs_p, ptr %s1, align 8
  %s1_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s1, i32 0, i32 1
  store i64 %obs_n, ptr %s1_l, align 8

  %s2 = alloca {{ ptr, i64 }}, align 8
  store ptr %rew_p, ptr %s2, align 8
  %s2_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s2, i32 0, i32 1
  store i64 %rew_n, ptr %s2_l, align 8

  %s3 = alloca {{ ptr, i64 }}, align 8
  store ptr %term_p, ptr %s3, align 8
  %s3_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s3, i32 0, i32 1
  store i64 %term_n, ptr %s3_l, align 8

  %rc = call fastcc i8 {reset_sym}(ptr %s0, ptr %s1, ptr %s2, ptr %s3)
  ret void
}}

define ptx_kernel void @gpu_breakout_step(
    ptr %envs_p, i64 %envs_n,
    ptr %obs_p, i64 %obs_n,
    ptr %act_p, i64 %act_n,
    ptr %rew_p, i64 %rew_n,
    ptr %term_p, i64 %term_n,
    i32 %frameskip
) #0 {{
  %s0 = alloca {{ ptr, i64 }}, align 8
  store ptr %envs_p, ptr %s0, align 8
  %s0_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s0, i32 0, i32 1
  store i64 %envs_n, ptr %s0_l, align 8

  %s1 = alloca {{ ptr, i64 }}, align 8
  store ptr %obs_p, ptr %s1, align 8
  %s1_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s1, i32 0, i32 1
  store i64 %obs_n, ptr %s1_l, align 8

  %s3 = alloca {{ ptr, i64 }}, align 8
  store ptr %rew_p, ptr %s3, align 8
  %s3_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s3, i32 0, i32 1
  store i64 %rew_n, ptr %s3_l, align 8

  %s4 = alloca {{ ptr, i64 }}, align 8
  store ptr %term_p, ptr %s4, align 8
  %s4_l = getelementptr inbounds {{ ptr, i64 }}, ptr %s4, i32 0, i32 1
  store i64 %term_n, ptr %s4_l, align 8

  %rc = call fastcc i8 {step_sym}(ptr %s0, ptr %s1, ptr %act_p, i64 %act_n, ptr %s3, ptr %s4, i32 %frameskip)
  ret void
}}

attributes #0 = {{ nounwind }}
attributes #1 = {{ cold noreturn nounwind }}
"""

    full_ir = NVPTX_DATALAYOUT + "\n" + NVPTX_TRIPLE + "\n\n" + "\n".join(type_defs) + "\n\n" + "\n".join(out[2:]) + "\n" + wrappers
    return full_ir, reset_sym, step_sym


def main():
    if len(sys.argv) < 3:
        print("Usage: blood_to_ptx.py <ir_dir> <out.ptx> [sm_61]")
        sys.exit(1)
    ir_dir = sys.argv[1]
    out_ptx = sys.argv[2]
    sm = sys.argv[3] if len(sys.argv) > 3 else "sm_61"

    shard = find_shard(ir_dir)
    dev_ll = out_ptx + ".dev.ll"
    opt_ll = out_ptx + ".opt.ll"

    full_ir, reset_sym, step_sym = extract_device_ir(open(shard).read())
    with open(dev_ll, "w") as f:
        f.write(full_ir)

    subprocess.run(["opt-19", "-O3", "-S", dev_ll, "-o", opt_ll], check=True)
    subprocess.run(
        ["llc-19", "-march=nvptx64", f"-mcpu={sm}", "-O3", opt_ll, "-o", out_ptx],
        check=True,
    )
    subprocess.run(["ptxas", f"-arch={sm}", out_ptx, "-o", "/dev/null"], check=True)
    # Also emit C header embedding the PTX as a NUL-terminated char array
    hdr_path = os.path.splitext(out_ptx)[0] + "_ptx.h"
    ptx_bytes = open(out_ptx, "rb").read() + b"\x00"
    with open(hdr_path, "w") as hf:
        hf.write("#pragma once\n/* Auto-generated from pure Blood LLVM IR -> NVPTX */\n")
        hf.write("static const unsigned char BREAKOUT_BLOOD_PTX[] = {\n")
        for off in range(0, len(ptx_bytes), 16):
            chunk = ptx_bytes[off:off + 16]
            hf.write("  " + ", ".join(str(b) for b in chunk) + ",\n")
        hf.write("};\n")
    print(f"OK: compiled Blood IR ({os.path.basename(shard)}) -> {out_ptx} + {os.path.basename(hdr_path)} ({sm}), validated with ptxas!")


if __name__ == "__main__":
    main()
