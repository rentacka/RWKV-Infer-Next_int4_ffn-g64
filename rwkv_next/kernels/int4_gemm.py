# -*- coding: utf-8 -*-
"""Portable 4-bit asymmetric weight-only GEMM/GEMV in Triton (W4A16).

Derived directly from int6_gemm.py by dropping the 2-bit high plane (`hi`) and
using asymmetric group-128 quantisation:
    w ~= q * s + z,   q in [0, 15] (4-bit unsigned),  s, z in fp16

Memory footprint:
    0.500 (lo4) + 0.0156 (fp16 scale) + 0.0156 (fp16 zero-point) = 0.531 B/weight
    (~30.7% smaller VRAM & weight bandwidth than int6's 0.766 B/weight).

Because each 64-row chunk stays inside one GROUP_K (64 or 128) group, the
zero-point correction factors cleanly outside the dot product:
    A @ (q * s + z) = (A @ q) * s + sum_k(A) * z
so TensorCore `tl.dot` operates directly on unpacked [0..15] tiles with near-zero
overhead from asymmetric zero-points.
"""

import os
import threading

import torch
import triton
import triton.language as tl

CHUNK = 64                # rows per packing chunk (4 sub-tiles of 16)
QMIN, QMAX = 0, 15


# --------------------------------------------------------------------------- #
# quantisation / packing
# --------------------------------------------------------------------------- #
@torch.no_grad()
def quantize_int4(w, group_k=128, clip_search=True):
    """(K, N) or (B, K, N) float -> (lo uint8 (.., K/2, N), scales fp16 (.., K/group_k, N),
    zeros fp16 (.., K/group_k, N), group_k).

    Runs on w's device. group_k must be a multiple of 64 and divide K.
    """
    squeeze = (w.dim() == 2)
    if squeeze:
        w = w.unsqueeze(0)
    B, K, N = w.shape
    g = group_k if group_k and 0 < group_k < K else K
    if K % CHUNK or g % CHUNK or K % g:
        raise ValueError(f"int4 needs K % 64 == 0 and group_k % 64 == 0 dividing K (K={K}, group_k={g})")
    G = K // g
    lo = torch.empty((B, K // 2, N), dtype=torch.uint8, device=w.device)
    sc = torch.empty((B, G, N), dtype=torch.float16, device=w.device)
    zp = torch.empty((B, G, N), dtype=torch.float16, device=w.device)
    step = max(256, (1 << 23) // K)                      # column chunks: bounded fp32 temporaries
    for b, n0 in ((b, n0) for b in range(B) for n0 in range(0, N, step)):
        n1 = min(N, n0 + step)
        Nc = n1 - n0
        wf = w[b, :, n0:n1].float().reshape(G, g, Nc)
        wmin = wf.amin(dim=1, keepdim=True)
        wmax = wf.amax(dim=1, keepdim=True)
        mid = 0.5 * (wmax + wmin)
        half_span = (0.5 * (wmax - wmin)).clamp(min=1e-10)
        ratios = (1.0, 0.96, 0.92, 0.88, 0.84) if clip_search else (1.0,)
        best_s, best_z, best_e = None, None, None
        for r in ratios:
            lo_c = (mid - r * half_span).half().float()
            hi_c = (mid + r * half_span)
            s = ((hi_c - lo_c) / 15.0).clamp(min=1e-10).half().float()
            q = torch.round((wf - lo_c) / s).clamp(QMIN, QMAX)
            e = ((q * s + lo_c - wf) ** 2).sum(dim=1, keepdim=True)
            if best_s is None or best_z is None or best_e is None:
                best_s, best_z, best_e = s, lo_c, e
            else:
                m = e < best_e
                best_s = torch.where(m, s, best_s)
                best_z = torch.where(m, lo_c, best_z)
                best_e = torch.where(m, e, best_e)
        assert best_s is not None and best_z is not None
        q = torch.round((wf - best_z) / best_s).clamp(QMIN, QMAX).to(torch.uint8).reshape(K // CHUNK, CHUNK, Nc)
        sc[b, :, n0:n1] = best_s.reshape(G, Nc).half()
        zp[b, :, n0:n1] = best_z.reshape(G, Nc).half()
        lo[b, :, n0:n1] = (q[:, :32] | (q[:, 32:] << 4)).reshape(K // 2, Nc)
        del wf, q
    if squeeze:
        lo, sc, zp = lo[0], sc[0], zp[0]
    return lo.contiguous(), sc.contiguous(), zp.contiguous(), g


@torch.no_grad()
def dequantize_int4(lo, sc, zp, group_k, dtype=torch.float32):
    """Inverse of quantize_int4 (reference / fallback path)."""
    squeeze = (lo.dim() == 2)
    if squeeze:
        lo, sc, zp = lo[None], sc[None], zp[None]
    B, K2, N = lo.shape
    K = K2 * 2
    C = K // CHUNK
    L = lo.reshape(B, C, 32, N).to(torch.int16)
    q = torch.cat([L & 15, L >> 4], dim=2).reshape(B, K // group_k, group_k, N).to(dtype)
    w = (q * sc.to(dtype).unsqueeze(2) + zp.to(dtype).unsqueeze(2)).reshape(B, K, N)
    return w[0] if squeeze else w


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
def _configs():
    out = []
    for bn, w, st in ((128, 4, 2), (256, 4, 2), (256, 8, 2), (512, 8, 2),
                      (128, 4, 3), (256, 4, 3), (256, 8, 3), (512, 8, 3), (64, 4, 3)):
        out.append(triton.Config({"BLOCK_N": bn}, num_warps=w, num_stages=st))
    return out


_RED_MAX_ELEMS = 16384


def _prune(configs, named_args, **kwargs):
    use_dot = kwargs.get("USE_DOT", named_args.get("USE_DOT"))
    bm = kwargs.get("BLOCK_M") or named_args.get("BLOCK_M") or 1
    if use_dot:
        keep = [c for c in configs if c.kwargs["BLOCK_N"] <= 256]
    else:
        keep = [c for c in configs if bm * 16 * c.kwargs["BLOCK_N"] <= _RED_MAX_ELEMS]
    return keep or [min(configs, key=lambda c: c.kwargs["BLOCK_N"])]


@triton.autotune(configs=_configs(), key=["M_KEY", "N", "K", "GROUP_K", "SPLIT_K", "USE_DOT"],
                 prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _w4a16(
    A, L, S, Z, P,
    M, N, K, M_KEY, NUM_M,
    sa_b, sa_m, sa_k,
    sl_b, sl_k, sl_n,
    ss_b, ss_g, ss_n,
    sz_b, sz_g, sz_n,
    sp_s, sp_b, sp_m, sp_n,
    GROUP_K: tl.constexpr, SPLIT_K: tl.constexpr, USE_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """P[s, b] = A[b, :, chunks s, s+SPLIT_K, ..] @ dequant(W[b])."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_bm = tl.program_id(2)
    pid_b = pid_bm // NUM_M
    pid_m = pid_bm % NUM_M
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, 16)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_base = A + pid_b * sa_b + offs_m[:, None] * sa_m + offs_r[None, :] * sa_k
    l_base = L + pid_b * sl_b + offs_r[:, None] * sl_k + offs_n[None, :] * sl_n
    s_base = S + pid_b * ss_b + offs_n * ss_n
    z_base = Z + pid_b * sz_b + offs_n * sz_n
    am = m_mask[:, None]
    wm = n_mask[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for c in range(pid_s, K // 64, SPLIT_K):
        la = tl.load(l_base + (c * 32) * sl_k, mask=wm, other=0).to(tl.int32)
        lb = tl.load(l_base + (c * 32 + 16) * sl_k, mask=wm, other=0).to(tl.int32)
        w0 = la & 15
        w1 = lb & 15
        w2 = la >> 4
        w3 = lb >> 4
        ap = a_base + (c * 64) * sa_k
        a0 = tl.load(ap, mask=am, other=0.0)
        a1 = tl.load(ap + 16 * sa_k, mask=am, other=0.0)
        a2 = tl.load(ap + 32 * sa_k, mask=am, other=0.0)
        a3 = tl.load(ap + 48 * sa_k, mask=am, other=0.0)
        if USE_DOT:
            p = tl.dot(a0, w0.to(a0.dtype), out_dtype=tl.float32)
            p = tl.dot(a1, w1.to(a1.dtype), p, out_dtype=tl.float32)
            p = tl.dot(a2, w2.to(a2.dtype), p, out_dtype=tl.float32)
            p = tl.dot(a3, w3.to(a3.dtype), p, out_dtype=tl.float32)
        else:
            p = tl.sum(a0.to(tl.float32)[:, :, None] * w0.to(tl.float32)[None, :, :], axis=1)
            p += tl.sum(a1.to(tl.float32)[:, :, None] * w1.to(tl.float32)[None, :, :], axis=1)
            p += tl.sum(a2.to(tl.float32)[:, :, None] * w2.to(tl.float32)[None, :, :], axis=1)
            p += tl.sum(a3.to(tl.float32)[:, :, None] * w3.to(tl.float32)[None, :, :], axis=1)
        a_sum = (
            tl.sum(a0.to(tl.float32), axis=1)
            + tl.sum(a1.to(tl.float32), axis=1)
            + tl.sum(a2.to(tl.float32), axis=1)
            + tl.sum(a3.to(tl.float32), axis=1)
        )
        g_idx = (c * 64) // GROUP_K
        s = tl.load(s_base + g_idx * ss_g, mask=n_mask, other=0.0).to(tl.float32)
        z = tl.load(z_base + g_idx * sz_g, mask=n_mask, other=0.0).to(tl.float32)
        acc += p * s[None, :] + a_sum[:, None] * z[None, :]
    p_ptr = P + pid_s * sp_s + pid_b * sp_b + offs_m[:, None] * sp_m + offs_n[None, :] * sp_n
    tl.store(p_ptr, acc.to(P.dtype.element_ty), mask=am & wm)


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
RED_MAX_M = int(os.environ.get("RWKV_INT4_RED_MAX_M") or (4 if getattr(torch.version, "hip", None) else 1))
DOT_MIN_M = 16
TILE_M = 64
MAX_M = int(os.environ.get("RWKV_INT4_MAX_M", str(1 << 30)))
_LAUNCH_LOCK = threading.Lock()
_SM: dict[int, int] = {}


def _sm_count(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def plan_int4(M, N, K, n_batch, device=None):
    """(split_k, use_dot) for one shape."""
    use_dot = M > RED_MAX_M
    sm = _sm_count(device if device is not None else torch.device("cuda"))
    blocks = n_batch * -(-N // 256) * (-(-M // TILE_M) if M > TILE_M else 1)
    chunks = K // CHUNK
    sk = 1
    while blocks * sk < 3 * sm and sk * 2 <= 32 and chunks // (sk * 2) >= 2:
        sk *= 2
    return sk, use_dot


def _impl(a, lo, s, z, group_k, split_k, use_dot, launch_wrap=None):
    batched = (a.dim() == 3)
    A = a if batched else a.unsqueeze(0)
    Lq = lo if lo.dim() == 3 else lo.unsqueeze(0)
    S = s if s.dim() == 3 else s.unsqueeze(0)
    Z = z if z.dim() == 3 else z.unsqueeze(0)
    B, M, K = A.shape
    Bq, _, N = Lq.shape
    if Lq.shape[1] * 2 != K:
        raise ValueError(f"K mismatch: a has {K}, int4 weight has {Lq.shape[1] * 2}")
    if A.stride(2) != 1:
        A = A.contiguous()
    if M > MAX_M:
        w = dequantize_int4(Lq, S, Z, group_k, dtype=a.dtype)
        C = torch.bmm(A, w.expand(B, -1, -1)) if (Bq == 1 and B > 1) else torch.bmm(A, w)
        return C if batched else C[0]
    m_key = min(triton.next_power_of_2(M), 2 * TILE_M)
    block_m = (max(DOT_MIN_M, m_key) if M <= TILE_M else TILE_M) if use_dot else m_key
    num_m = triton.cdiv(M, block_m)
    sb = (lambda t: t.stride(0) if Bq == B else 0)
    if split_k > 1:
        P = torch.empty((split_k, B, M, N), device=a.device, dtype=torch.float32)
    else:
        P = torch.empty((1, B, M, N), device=a.device, dtype=a.dtype)
    kern = launch_wrap(_w4a16) if launch_wrap is not None else _w4a16
    kern[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_k, B * num_m)](
        A, Lq, S, Z, P, M, N, K, m_key, num_m,
        A.stride(0), A.stride(1), A.stride(2),
        sb(Lq), Lq.stride(1), Lq.stride(2),
        sb(S), S.stride(1), S.stride(2),
        sb(Z), Z.stride(1), Z.stride(2),
        P.stride(0), P.stride(1), P.stride(2), P.stride(3),
        GROUP_K=group_k, SPLIT_K=split_k, USE_DOT=use_dot, BLOCK_M=block_m)
    C = P.sum(0).to(a.dtype) if split_k > 1 else P[0]
    return C if batched else C[0]


def _autotune_load():
    from .int8_gemm import _autotune_load as f
    f()


def int4_matmul(a, lo, s, z, group_k, split_k=None, use_dot=None):
    """a (M, K) | (B, M, K) @ dequant(int4 weight (K, N) | (B, K, N)) -> a.dtype."""
    _autotune_load()
    B = a.shape[0] if a.dim() == 3 else 1
    M, K, N = a.shape[-2], a.shape[-1], lo.shape[-1]
    if split_k is None or use_dot is None:
        sk, ud = plan_int4(M, N, K, B, a.device)
        split_k = sk if split_k is None else split_k
        use_dot = ud if use_dot is None else use_dot
    with _LAUNCH_LOCK, torch.cuda.device(a.device):
        return _impl(a, lo, s, z, group_k, split_k, use_dot)


try:
    from torch.library import triton_op, wrap_triton
    _HAS_TRITON_OP = True
except ImportError:                                   # pragma: no cover
    _HAS_TRITON_OP = False

if _HAS_TRITON_OP:
    @triton_op("rwkv_next::int4_matmul", mutates_args={})
    def int4_matmul_op(a: torch.Tensor, lo: torch.Tensor, s: torch.Tensor, z: torch.Tensor,
                       group_k: int, split_k: int, use_dot: bool) -> torch.Tensor:
        """Functional op for torch.compile / CUDA graphs."""
        _autotune_load()
        with _LAUNCH_LOCK, torch.cuda.device(a.device):
            return _impl(a, lo, s, z, group_k, split_k, use_dot, launch_wrap=wrap_triton)
else:                                                 # pragma: no cover
    def int4_matmul_op(a, lo, s, z, group_k, split_k, use_dot):
        return int4_matmul(a, lo, s, z, group_k, split_k, use_dot)
