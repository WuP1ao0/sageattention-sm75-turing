"""Sol-Attn sm75 可靠性修复: 路由决策上移主机端, 内核控制流零归约。

根因: 原版 _forward_ptr 的标量化精确块压实循环
    for _ in range(tl.sum(exact.to(tl.int32))):
        offset = tl.min(exact_offsets)
在 Turing 上, 跨 warp 标量归约用于循环控制会误编译 → 1~20% 跨进程块级损坏。

修复:
1. 主机端用 torch 计算精确路由 route_exact[B,H,NT,NT] (uint8), 数学与内核一致:
   scores = blocksum(q)·kc * scale_log2 / q_len;  routed = scores>thr | 相邻 | sink
2. 内核: 近似掩码用向量 load 的路由 tile; 精确块循环改 dense j 循环 +
   逐块标量 load 路由标志 (无归约、无跨 warp 控制流)。
"""
import torch
import triton
import triton.language as tl

BLOCK = 64
GROUP = 32

_PTR_CONFIGS_SM75 = [
    # 修复后仍保守: 只用 w4s1 (Turing 上 w8 归约与多 stage 流水线均不可信)
    triton.Config({}, num_warps=4, num_stages=1),
]


def _tuned(configs):
    return triton.autotune(configs=configs, key=["T"])


@_tuned(_PTR_CONFIGS_SM75)
@triton.jit
def _forward_ptr_sm75(
    q_ptr, k_ptr, v_ptr, kc_ptr, vc_ptr, route_ptr, count_ptr, list_ptr, threshold, o_ptr,
    scale,
    sink_start,
    sink_end,
    sink_q_start,
    sink_q_end,
    T,
    sq_b, sq_t, sq_h,
    sk_b, sk_t, sk_h,
    sv_b, sv_t, sv_h,
    H: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    BV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """_forward_ptr 的 sm75 修复版: 路由/精确块表在主机端算好,
    内核控制流只用标量 load (无归约、无围绕 dot 的数据分支)。"""
    v_tile, q_block, batch_head = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    batch, head = batch_head // H, batch_head % H
    group_offsets = tl.max_contiguous(tl.arange(0, GROUP_SIZE), GROUP_SIZE)
    token_offsets = tl.max_contiguous(tl.arange(0, BLOCK_SIZE), BLOCK_SIZE)
    d_offsets = tl.arange(0, D)
    bv_offsets = v_tile * BV + tl.arange(0, BV)
    q_start = q_block * BLOCK_SIZE
    q_rows = q_start + token_offsets
    q = tl.load(
        q_ptr + batch * sq_b + q_rows[:, None].to(tl.int64) * sq_t + head * sq_h + d_offsets[None, :],
        mask=(q_rows < T)[:, None],
        other=0.0,
    )
    q_len = tl.minimum(BLOCK_SIZE, T - q_start).to(tl.float32)

    output = tl.zeros([BLOCK_SIZE, BV], dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    row_max = tl.full((BLOCK_SIZE,), -float("inf"), tl.float32)
    scale_log2 = scale * 1.4426950408889634
    tail_length = T - (NT - 1) * BLOCK_SIZE
    route_threshold = tl.load(
        threshold + (batch * NT + q_block) * H + head
    )

    route_row = route_ptr + ((batch * H + head) * NT + q_block) * NT
    count = tl.load(count_ptr + (batch * H + head) * NT + q_block)
    list_base = list_ptr + ((batch * H + head) * NT + q_block) * NT

    for group_start in range(0, NT, GROUP_SIZE):
        block_indices = group_start + group_offsets
        valid = block_indices < NT
        vc = tl.load(
            vc_ptr + ((batch * NT + block_indices[:, None]) * H + head) * D + bv_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # sm75: 不用 .T 转置 (Turing 布局转换偶发损坏), 直接转置寻址加载 kc_t
        kc_t = tl.load(
            kc_ptr + ((batch * NT + block_indices[None, :]) * H + head) * D + d_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        scores = tl.dot(q, kc_t).to(tl.float32) * scale_log2

        # 路由 tile: 向量 load, 无归约。exact_vec=1 表示该 KV 块走精确路径
        exact_vec = tl.load(route_row + block_indices, mask=valid, other=0).to(tl.int32)
        approximate = (exact_vec == 0) & valid

        approximate_scores = tl.where(
            approximate[None, :], scores, -float("inf")
        )
        new_max = tl.maximum(row_max, tl.max(approximate_scores, axis=1))
        alpha = tl.math.exp2(tl.where(row_max == new_max, 0.0, row_max - new_max))
        approximate_probability = tl.where(
            approximate[None, :],
            tl.math.exp2(approximate_scores - new_max[:, None]),
            0.0,
        )
        output = output * alpha[:, None] + tl.dot(
            approximate_probability.to(vc.dtype), vc
        )
        lengths = tl.where(
            block_indices == NT - 1, tail_length, BLOCK_SIZE
        ).to(tl.float32)
        row_sum = row_sum * alpha + tl.sum(
            approximate_probability * lengths[None, :], axis=1
        )
        row_max = new_max

    # 决定性实验版: 编译期静态全循环 (无动态控制流), 用 where 屏蔽非精确块
    for j in range(0, NT):
        block = j
        flag = tl.load(route_row + block).to(tl.float32)
        kv_start = block * BLOCK_SIZE
        k_rows = kv_start + token_offsets
        # sm75: 转置寻址直接加载 [D, BLOCK], 避免 .T 布局转换
        k_t = tl.load(
            k_ptr + batch * sk_b + k_rows[None, :].to(tl.int64) * sk_t + head * sk_h + d_offsets[:, None],
            mask=(k_rows < T)[None, :],
            other=0.0,
        )
        exact_scores = tl.dot(q, k_t).to(tl.float32) * scale_log2
        exact_scores += tl.where(
            (k_rows < T)[None, :],
            0.0,
            -float("inf"),
        )
        exact_scores = tl.where(flag != 0.0, exact_scores, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(exact_scores, axis=1))
        alpha = tl.math.exp2(row_max - new_max)
        exact_probability = tl.math.exp2(exact_scores - new_max[:, None])
        row_sum = row_sum * alpha + tl.sum(exact_probability, axis=1)
        v = tl.load(
            v_ptr + batch * sv_b + k_rows[:, None].to(tl.int64) * sv_t + head * sv_h + bv_offsets[None, :],
            mask=(k_rows < T)[:, None],
            other=0.0,
        )
        output = output * alpha[:, None] + tl.dot(
            exact_probability.to(v.dtype), v
        )
        row_max = new_max

    tl.store(
        o_ptr + ((batch * T + q_rows[:, None]) * H + head) * D + bv_offsets[None, :],
        (output / row_sum[:, None]).to(o_ptr.dtype.element_ty),
        mask=(q_rows < T)[:, None],
    )


def compute_route_exact(q, kc, threshold, scale, sink_blocks=(0, 0), sink_q=(0, 0)):
    """主机端路由计算, 与原内核数学一致。返回 uint8 [B,H,NT,NT]。

    q: [B,T,H,D]  kc: [B,NT,H,D] (prepare 的块均值)  threshold: [B,NT,H]
    """
    B, T, H, D = q.shape
    NT = kc.shape[1]
    scale_log2 = scale * 1.4426950408889634
    # blocksum(q): [B,H,NT,D]
    pad = NT * BLOCK - T
    if pad:
        q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad))
    qs = q.view(B, NT, BLOCK, H, D).sum(dim=2)          # [B,NT,H,D]
    scores = torch.einsum("bqhd,bnhd->bhqn", qs.float(), kc.float()) * scale_log2
    # 每 q_block 的有效行数: 最后一个块可能不满
    rows = torch.arange(0, NT * BLOCK, BLOCK, device=q.device)
    q_len = (T - rows).clamp(max=float(BLOCK)).float()  # [NT]
    scores = scores / q_len.view(1, 1, NT, 1)
    thr = threshold.permute(0, 2, 1).unsqueeze(-1)      # [B,H,NT,1]
    qb = torch.arange(NT, device=q.device).view(1, 1, NT, 1)
    nb = torch.arange(NT, device=q.device).view(1, 1, 1, NT)
    routed = (scores > thr) | ((qb - nb).abs() <= 1)
    if sink_blocks[1] > sink_blocks[0]:
        routed |= (nb >= sink_blocks[0]) & (nb < sink_blocks[1])
    if sink_q[1] > sink_q[0]:
        in_sink = (qb >= sink_q[0]) & (qb < sink_q[1])
        routed |= in_sink
    return routed.to(torch.uint8).contiguous()


def sol_attn_sm75(q, k, v, kc, vc, threshold, *, scale, sink_blocks=(0, 0), sink_q=(0, 0)):
    """修复版入口: 输入与原版 sol_attn 的 prepare 输出对接。"""
    B, T, H, D = q.shape
    NT = triton.cdiv(T, BLOCK)
    route = compute_route_exact(q, kc, threshold, scale, sink_blocks, sink_q)
    # 主机端压实精确块表: count[B,H,NT] + list[B,H,NT,NT] (int32)
    Bq = route  # [B,H,NT,NT] uint8
    count = Bq.sum(dim=-1, dtype=torch.int32).contiguous()          # [B,H,NT]
    idx = Bq.reshape(B * H, NT, NT)
    lst = torch.argsort((1 - idx).to(torch.int8), dim=-1, stable=False)
    lst = lst.to(torch.int32).contiguous()                          # 精确块索引排前面
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    _forward_ptr_sm75[(1, NT, B * H)](
        q, k, v, kc, vc, route, count, lst, threshold, out,
        scale,
        sink_blocks[0], sink_blocks[1], sink_q[0], sink_q[1],
        T,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        H=H, D=D, NT=NT, BV=D, BLOCK_SIZE=BLOCK, GROUP_SIZE=GROUP,
    )
    return out
