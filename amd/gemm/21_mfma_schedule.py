import os

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

SWZ_VEC = gl.constexpr(int(os.environ.get("GFX942_SWZ_VEC", 8)))
SWZ_PER_PHASE = gl.constexpr(int(os.environ.get("GFX942_SWZ_PER_PHASE", 1)))
SWZ_MAX_PHASE = gl.constexpr(int(os.environ.get("GFX942_SWZ_MAX_PHASE", 8)))


@gluon.jit
def v19_group_m(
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
    GRID_MN: gl.constexpr,
):
    """Visit four M tiles for each N tile to reuse B within the group."""
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)

    ## Map each XCD group to a consecutive range of logical tile IDs.
    NUM_XCDS: gl.constexpr = 8
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = GRID_MN % NUM_XCDS
    tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid

    ## Visit four tiles along M before advancing along N.
    GROUP_SIZE_M: gl.constexpr = 4
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    gLoadLayoutA: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [16, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[32, 0], [64, 0]],
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_K],
    )
    gLoadLayoutB: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8], [0, 16]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_K, BLOCK_N // 2],
    )
    sharedLayoutA: gl.constexpr = gl.SwizzledSharedLayout(
        SWZ_VEC, SWZ_PER_PHASE, SWZ_MAX_PHASE, order=[1, 0]
    )
    sharedLayoutB: gl.constexpr = gl.SwizzledSharedLayout(
        SWZ_VEC, SWZ_PER_PHASE, SWZ_MAX_PHASE, order=[0, 1]
    )

    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=3, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[2, 2]
    )

    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=8)
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=8)

    smemA_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemA_bot = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemB_left = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )
    smemB_right = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )

    offs_am = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gLoadLayoutA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gLoadLayoutA))
    offs_bn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gLoadLayoutB))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))

    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn

    a_top_offsets = offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak
    a_bot_offsets = a_top_offsets + (BLOCK_M // 2) * stride_am
    b_left_offsets = offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    b_right_offsets = b_left_offsets + (BLOCK_N // 2) * stride_bn

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)

    iterMax = gl.cdiv(K, BLOCK_K)
    gl.assume(iterMax > 2)

    ## Prologue: stage tile 0 in LDS and prefetch tile 1 into registers.
    gB_left = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_left_offsets)
    gA_top = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_top_offsets)
    gA_bot = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_bot_offsets)
    gB_right = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_right_offsets)
    a_base += BLOCK_K * stride_ak
    b_base += BLOCK_K * stride_bk

    smemB_left.store(gB_left)
    smemA_top.store(gA_top)
    smemA_bot.store(gA_bot)
    smemB_right.store(gB_right)

    gB_left = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_left_offsets)

    ## Issue B-left before the other prologue loads.
    gl.barrier()

    gA_top = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_top_offsets)
    gA_bot = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_bot_offsets)
    gB_right = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_right_offsets)
    a_base += BLOCK_K * stride_ak
    b_base += BLOCK_K * stride_bk

    b_left = smemB_left.load(dotOpLayoutB)
    a_top = smemA_top.load(dotOpLayoutA)

    ## Complete the LDS reads before the first loop iteration refills the slots.
    gl.barrier()

    ## Main loop: compute k, refill LDS for k+1 and fetch k+2.
    for k in range(0, iterMax - 2):
        acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")

        a_bot = smemA_bot.load(dotOpLayoutA)  # LR A_bot(k)
        smemB_left.store(gB_left)  # LW B_left(k+1)
        gB_left = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_left_offsets)  # GR B_left(k+2)

        acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")

        b_right = smemB_right.load(dotOpLayoutB)  # LR B_right(k)
        smemA_top.store(gA_top)  # LW A_top(k+1)
        gA_top = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_top_offsets)  # GR A_top(k+2)

        acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")

        b_left = smemB_left.load(dotOpLayoutB)  # LR B_left(k+1)
        smemA_bot.store(gA_bot)  # LW A_bot(k+1)
        gA_bot = gl.amd.cdna3.buffer_load(ptr=a_base, offsets=a_bot_offsets)  # GR A_bot(k+2)

        acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")

        a_top = smemA_top.load(dotOpLayoutA)  # LR A_top(k+1)
        smemB_right.store(gB_right)  # LW B_right(k+1)
        gB_right = gl.amd.cdna3.buffer_load(ptr=b_base, offsets=b_right_offsets)  # GR B_right(k+2)

        a_base += BLOCK_K * stride_ak
        b_base += BLOCK_K * stride_bk

    ## Penultimate tile: refill LDS once more.
    acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
    a_bot = smemA_bot.load(dotOpLayoutA)
    smemB_left.store(gB_left)

    acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
    b_right = smemB_right.load(dotOpLayoutB)
    smemA_top.store(gA_top)

    acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
    b_left = smemB_left.load(dotOpLayoutB)
    smemA_bot.store(gA_bot)

    acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")
    a_top = smemA_top.load(dotOpLayoutA)
    smemB_right.store(gB_right)

    ## Last tile: consume the remaining operands.
    acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
    a_bot = smemA_bot.load(dotOpLayoutA)

    acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
    b_right = smemB_right.load(dotOpLayoutB)

    acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
    acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")

    ## Store the four quadrants of C.
    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, mfmaLayout))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, mfmaLayout))
    c_quad_offsets = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_tl_base = c_ptr + pid_m * BLOCK_M * stride_cm + pid_n * BLOCK_N * stride_cn
    c_bl_base = c_tl_base + (BLOCK_M // 2) * stride_cm
    c_tr_base = c_tl_base + (BLOCK_N // 2) * stride_cn
    c_br_base = c_bl_base + (BLOCK_N // 2) * stride_cn

    gl.amd.cdna3.buffer_store(
        ptr=c_tl_base, offsets=c_quad_offsets, stored_value=acc_tl.to(c_ptr.dtype.element_ty)
    )
    gl.amd.cdna3.buffer_store(
        ptr=c_bl_base, offsets=c_quad_offsets, stored_value=acc_bl.to(c_ptr.dtype.element_ty)
    )
    gl.amd.cdna3.buffer_store(
        ptr=c_tr_base, offsets=c_quad_offsets, stored_value=acc_tr.to(c_ptr.dtype.element_ty)
    )
    gl.amd.cdna3.buffer_store(
        ptr=c_br_base, offsets=c_quad_offsets, stored_value=acc_br.to(c_ptr.dtype.element_ty)
    )


def matmul(a, b, c=None, schedule_hint="mfma-schedule"):
    M, K = a.shape
    N = b.shape[1]
    BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 64
    if b.shape[0] != K or M % BLOCK_M or N % BLOCK_N or K % BLOCK_K or K < 4 * BLOCK_K:
        raise ValueError("Expected whole 256 x 256 x 64 tiles and K >= 256")
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("Expected matching FP16 or BF16 inputs")
    if c is None:
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if a.device != b.device or a.device != c.device:
        raise ValueError("Expected tensors on the same device")
    if c.shape != (M, N) or c.dtype != a.dtype:
        raise ValueError("Expected an M x N output with the input dtype")

    # Both global loads read contiguous values along K.
    b = b.t().contiguous().t()
    GRID_MN = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (GRID_MN,)

    v19_group_m[grid](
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
        GRID_MN=GRID_MN,
        num_warps=4,
        schedule_hint=schedule_hint,
    )
    return c
