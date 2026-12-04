# -*- coding: utf-8 -*-
"""Fused Triton element-wise kernels for CXA07X / RWKV-7 (Windows & CUDA Graph friendly).

Eliminates ~450 small PyTorch element-wise kernel launches per decode/verify step
without requiring MSVC / torch.compile (inductor):
  1. fused_rms_norm(x, w, eps) : 1-pass FP32 variance + rsqrt + weight scale
  2. fused_swiglu(gu)          : 1-pass silu(gu[:, :F]) * gu[:, F:]
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    X, W, Y,
    stride_x, stride_y,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x * rstd) * w
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_kernel(
    GU, Y,
    stride_gu, stride_y,
    F,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    pid_f = tl.program_id(1)
    offs = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs < F
    base = GU + row * stride_gu
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + F + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(Y + row * stride_y + offs, y.to(Y.dtype.element_ty), mask=mask)


def _rms_impl(x: torch.Tensor, w: torch.Tensor, eps: float, launch_wrap=None) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x2 = x.reshape(-1, N)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y2 = torch.empty_like(x2)
    M = x2.shape[0]
    block_n = triton.next_power_of_2(N)
    num_warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
    kern = launch_wrap(_rms_norm_kernel) if launch_wrap is not None else _rms_norm_kernel
    kern[(M,)](x2, w, y2, x2.stride(0), y2.stride(0), N, eps, BLOCK_N=block_n, num_warps=num_warps)
    return y2.view(orig_shape)


def _swiglu_impl(gu: torch.Tensor, launch_wrap=None) -> torch.Tensor:
    if gu.stride(-1) != 1:
        gu = gu.contiguous()
    M, two_f = gu.shape
    F = two_f // 2
    y = torch.empty((M, F), device=gu.device, dtype=gu.dtype)
    block_f = 1024
    grid = (M, triton.cdiv(F, block_f))
    kern = launch_wrap(_swiglu_kernel) if launch_wrap is not None else _swiglu_kernel
    kern[grid](gu, y, gu.stride(0), y.stride(0), F, BLOCK_F=block_f, num_warps=4)
    return y


try:
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON_OP = True
except ImportError:
    _HAS_TRITON_OP = False

if _HAS_TRITON_OP:
    @triton_op("rwkv_next::fused_rms_norm", mutates_args={})
    def fused_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return _rms_impl(x, w, eps, launch_wrap=wrap_triton)

    @triton_op("rwkv_next::fused_swiglu", mutates_args={})
    def fused_swiglu(gu: torch.Tensor) -> torch.Tensor:
        return _swiglu_impl(gu, launch_wrap=wrap_triton)
else:
    def fused_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return _rms_impl(x, w, eps)

    def fused_swiglu(gu: torch.Tensor) -> torch.Tensor:
        return _swiglu_impl(gu)
