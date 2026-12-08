import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def v13_wave_load_layout(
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
    """Assign neighboring rows to each wave's global loads."""
    pid = gl.program_id(axis=0)
    num_pid_n = N // BLOCK_N
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    gLoadLayoutA: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [16, 0], [128, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[32, 0], [64, 0]],
        block_bases=[],
        shape=[BLOCK_M, BLOCK_K],
    )
    gLoadLayoutB: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8], [0, 16], [0, 128]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_K, BLOCK_N],
    )
    sharedLayoutA: gl.constexpr = gl.SwizzledSharedLayout(8, 1, BLOCK_K // 8, order=[1, 0])
    sharedLayoutB: gl.constexpr = gl.SwizzledSharedLayout(8, 1, BLOCK_K // 8, order=[0, 1])

    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gLoadLayoutA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gLoadLayoutA))

    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gLoadLayoutB))

    a_offsets = offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak
    b_offsets = offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    smemA = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K], sharedLayoutA
    )
    smemB = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N], sharedLayoutB
    )

    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[2, 2]
    )

    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=8)
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=8)

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfmaLayout)

    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn
    a_step = BLOCK_K * stride_ak
    b_step = BLOCK_K * stride_bk
    iterMax = K // BLOCK_K

    ## Prologue: bring tile 0 through the single pair of LDS slots.
    a_global = gl.amd.cdna3.buffer_load(a_base, a_offsets)
    smemA.store(a_global)
    b_global = gl.amd.cdna3.buffer_load(b_base, b_offsets)
    smemB.store(b_global)
    a = smemA.load(dotOpLayoutA)
    b = smemB.load(dotOpLayoutB)

    for k in range(1, iterMax):
        ## Fetch tile k while MFMA uses the previous operands in registers.
        a_global = gl.amd.cdna3.buffer_load(a_base + k * a_step, a_offsets)
        b_global = gl.amd.cdna3.buffer_load(b_base + k * b_step, b_offsets)
        acc = gl.amd.cdna3.mfma(a, b, acc, cd_regclass="a")
        smemA.store(a_global)
        smemB.store(b_global)
        a = smemA.load(dotOpLayoutA)
        b = smemB.load(dotOpLayoutB)

    ## Epilogue: finish the last K tile.
    acc = gl.amd.cdna3.mfma(a, b, acc, cd_regclass="a")
    c = acc.to(c_ptr.dtype.element_ty)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfmaLayout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfmaLayout))
    c_base = c_ptr + pid_m * BLOCK_M * stride_cm + pid_n * BLOCK_N * stride_cn
    c_offsets = offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    gl.amd.cdna3.buffer_store(ptr=c_base, offsets=c_offsets, stored_value=c)


def matmul(a, b, c=None, schedule_hint=""):
    M, K = a.shape
    N = b.shape[1]
    BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 64
    if b.shape[0] != K or M % BLOCK_M or N % BLOCK_N or K % BLOCK_K or K < 2 * BLOCK_K:
        raise ValueError("Expected whole 256 x 256 x 64 tiles and K >= 128")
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

    v13_wave_load_layout[grid](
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
