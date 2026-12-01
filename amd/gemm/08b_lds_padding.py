import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def v6b_lds_padding(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Stage the wide loads through LDS with four padding elements every two K rows."""
    pid = gl.program_id(axis=0)
    num_pid_n = N // BLOCK_N
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    k_lanes: gl.constexpr = BLOCK_K // 8
    row_lanes: gl.constexpr = 64 // k_lanes
    gLoadLayoutA: gl.constexpr = gl.BlockedLayout([1, 8], [row_lanes, k_lanes], [4, 1], [1, 0])
    gLoadLayoutB: gl.constexpr = gl.BlockedLayout([8, 1], [k_lanes, row_lanes], [1, 4], [0, 1])
    # BLOCK_K=32. Insert a four-element gap every two rows of K-contiguous data.
    sharedLayoutA: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[64, 4]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    sharedLayoutB: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[64, 4]], [BLOCK_K, BLOCK_N], [0, 1]
    )

    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gLoadLayoutA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gLoadLayoutA))

    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gLoadLayoutB))

    a_offsets = offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak
    b_offsets = offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    nBuffers: gl.constexpr = 2
    smemA = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [nBuffers, BLOCK_M, BLOCK_K], sharedLayoutA
    )
    smemB = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [nBuffers, BLOCK_K, BLOCK_N], sharedLayoutB
    )

    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[2, 2]
    )

    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=4)
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=4)

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfmaLayout)

    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn
    a_step = BLOCK_K * stride_ak
    b_step = BLOCK_K * stride_bk
    iterMax = K // BLOCK_K

    ## Prologue: fill both LDS buffers and read tile 0 into the MFMA layout.
    a_global = gl.amd.cdna3.buffer_load(a_base, a_offsets)
    smemA.index(0).store(a_global)
    b_global = gl.amd.cdna3.buffer_load(b_base, b_offsets)
    smemB.index(0).store(b_global)
    a_base += a_step
    b_base += b_step

    a_global = gl.amd.cdna3.buffer_load(a_base, a_offsets)
    smemA.index(1).store(a_global)
    b_global = gl.amd.cdna3.buffer_load(b_base, b_offsets)
    smemB.index(1).store(b_global)
    a_base += a_step
    b_base += b_step

    a = smemA.index(0).load(dotOpLayoutA)
    b = smemB.index(0).load(dotOpLayoutB)

    for k in range(0, iterMax - 1):
        ## Compute tile k, refill its slot with k+2, then read k+1.
        g_idx = k % 2
        l_idx = 1 - g_idx
        acc = gl.amd.cdna3.mfma(a, b, acc)
        more = k != iterMax - 2
        a_global = gl.amd.cdna3.buffer_load(a_base, a_offsets, mask=more, other=0)
        smemA.index(g_idx).store(a_global)
        b_global = gl.amd.cdna3.buffer_load(b_base, b_offsets, mask=more, other=0)
        smemB.index(g_idx).store(b_global)
        a = smemA.index(l_idx).load(dotOpLayoutA)
        b = smemB.index(l_idx).load(dotOpLayoutB)
        a_base += a_step
        b_base += b_step

    ## Epilogue: finish the last K tile.
    acc = gl.amd.cdna3.mfma(a, b, acc)
    c = acc.to(c_ptr.dtype.element_ty)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfmaLayout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfmaLayout))
    c_base = c_ptr + pid_m * BLOCK_M * stride_cm + pid_n * BLOCK_N * stride_cn
    c_offsets = offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    gl.amd.cdna3.buffer_store(ptr=c_base, offsets=c_offsets, stored_value=c)


def matmul(a, b, c=None, schedule_hint=""):
    M, K = a.shape
    N = b.shape[1]
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
    if b.shape[0] != K or M % BLOCK_M or N % BLOCK_N or K % BLOCK_K or K < 2 * BLOCK_K:
        raise ValueError("Expected whole 128 x 128 x 32 tiles and K >= 64")
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("Expected matching FP16 or BF16 inputs")
    if c is None:
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if a.device != b.device or a.device != c.device:
        raise ValueError("Expected tensors on the same device")
    if c.shape != (M, N) or c.dtype != a.dtype:
        raise ValueError("Expected an M x N output with the input dtype")

    GRID_MN = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (GRID_MN,)

    v6b_lds_padding[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        schedule_hint=schedule_hint,
    )
    return c
