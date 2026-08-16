"""Sol-Attn sm75 最终方案: 纯 torch 两路实现 (零自定义内核, 绝对可靠)。

五轮内核结构变体证明: sm75 的 Triton 对任何非平凡内核都有偶发误编译。
本实现把 Sol-Attn 的完整语义(块均值近似 + 精确块路由 + softmax 合并)
用纯 torch 静态算子实现:
  - 近似路: q·kc 块均值注意力 (S×NT, 比稠密便宜 ~64 倍)
  - 精确路: 按路由 gather 每 q_block 的精确 KV 块, 分块 bmm 注意力
  - 合并: 全精度 logsumexp (近似块带 length 权重, 与原内核一致)
全部 cuBLAS 静态算子, 与 SDPA 同级的确定性。
"""
import torch
import torch.nn.functional as F

BLOCK = 64
CHUNK_QB = 16  # 精确路每次处理的 q_block 数 (控制显存)


def sol_attn_torch(q, k, v, kc, vc, route, *, scale):
    """纯 torch 的 Sol-Attn。q/k/v: [B,T,H,D];  kc/vc: [B,NT,H,D];
    route: uint8 [B,H,NTq,NTk] (1=精确)。返回 [B,T,H,D] (与 q 同 dtype)。"""
    B, T, H, D = q.shape
    NT = kc.shape[1]
    NTq = (T + BLOCK - 1) // BLOCK
    dev = q.device

    qf = q.float().permute(0, 2, 1, 3)          # [B,H,T,D]
    kf16 = k.permute(0, 2, 1, 3)                # [B,H,T,D] fp16
    vf16 = v.permute(0, 2, 1, 3)
    kcf = kc.float().permute(0, 2, 1, 3)        # [B,H,NT,D]
    vcf = vc.float().permute(0, 2, 1, 3)

    # ---------- 近似路 (块均值注意力, 带 length 权重) ----------
    sa = torch.matmul(q.half().permute(0, 2, 1, 3), kc.half().permute(0, 2, 1, 3).transpose(2, 3)).float() * scale  # fp16 matmul 加速
    approx = (route == 0)                                       # [B,H,NTq,NTk]
    keep = approx.repeat_interleave(BLOCK, dim=2)[:, :, :T]     # 只保留近似块的均值贡献
    sa = sa.masked_fill(~keep, -float("inf"))
    lengths = torch.full((NT,), float(BLOCK), device=dev)
    lengths[-1] = float(T - (NT - 1) * BLOCK)
    la = sa                                                   # 近似块视为单个 KV 项
    lse_a = torch.logsumexp(la, dim=-1)                       # [B,H,T]

    # ---------- 精确路 (分块 gather + bmm) ----------
    MAXE = max(int(route.sum(-1).max().item()), 1)
    idx_sorted = torch.argsort((1 - route).to(torch.int8), dim=-1)
    gather_idx = idx_sorted[..., :MAXE]                         # [B,H,NTq,MAXE]
    exact_sel = route.gather(-1, idx_sorted)[..., :MAXE].bool() # [B,H,NTq,MAXE]
    # 块号展开成 token 索引: [B,H,NTq,MAXE*BLOCK]
    tok_idx = gather_idx.unsqueeze(-1) * BLOCK + torch.arange(BLOCK, device=dev)
    tok_idx = tok_idx.reshape(B, H, NTq, MAXE * BLOCK)
    tok_gather = tok_idx.clamp(max=T - 1)  # 越界位置先夹住 (后面再 mask)

    pad_q = NTq * BLOCK - T
    if pad_q:
        qf = F.pad(qf, (0, 0, 0, pad_q))

    lse_e = torch.full((B, H, NTq * BLOCK), -float("inf"), dtype=torch.float32, device=dev)
    num_e = torch.zeros(B, H, NTq * BLOCK, D, dtype=torch.float32, device=dev)

    for c0 in range(0, NTq, CHUNK_QB):
        c1 = min(c0 + CHUNK_QB, NTq)
        cq = c1 - c0
        ti = tok_gather[:, :, c0:c1].reshape(B, H, -1)          # [B,H,cq*MAXE*BLOCK]
        sel = ti.unsqueeze(-1).expand(B, H, ti.shape[-1], D)
        kg = kf16.gather(2, sel).view(B, H, cq, MAXE * BLOCK, D)
        vg = vf16.gather(2, sel).float().view(B, H, cq, MAXE * BLOCK, D)
        qt = qf[:, :, c0 * BLOCK:c1 * BLOCK].view(B, H, cq, BLOCK, D)
        se = torch.matmul(qt.half(), kg.transpose(3, 4)).float() * scale  # fp16 matmul 加速
        # 屏蔽: 填充槽位(exact_sel=False) + 越界 token
        sel = exact_sel[:, :, c0:c1].unsqueeze(-1).expand(B, H, cq, MAXE, BLOCK)
        tok_ok = (tok_idx[:, :, c0:c1] < T) & sel.reshape(B, H, cq, MAXE * BLOCK)
        se = se.masked_fill(~tok_ok.unsqueeze(3), -float("inf"))
        lse_c = torch.logsumexp(se, dim=-1)                     # [B,H,cq,BLOCK]
        # 全屏蔽行 lse=-inf, 置 0 避免后续 NaN (其 we/ne 本应为 0)
        lse_c = lse_c.masked_fill(torch.isinf(lse_c), 0.0)
        we = torch.exp(se - lse_c.unsqueeze(-1))
        ne = torch.matmul(we, vg)                               # [B,H,cq,BLOCK,D]
        lse_e[:, :, c0 * BLOCK:c1 * BLOCK] = lse_c.reshape(B, H, cq * BLOCK)
        num_e[:, :, c0 * BLOCK:c1 * BLOCK] = ne.reshape(B, H, cq * BLOCK, D)

    # 全屏蔽行的 num_e 可能为 NaN (0×inf), 清零 (其 we_scale=0, 无贡献)
    num_e = torch.nan_to_num(num_e, nan=0.0)

    # ---------- 合并 (logsumexp merge) ----------
    # 内核语义: 近似块贡献 = exp(sa)·vc 进分子, exp(sa)·length 进分母
    lse_e = lse_e[:, :, :T]
    m = torch.maximum(lse_a, lse_e)
    wa = torch.exp(la - m.unsqueeze(-1))
    we_scale = torch.exp(lse_e - m)                             # 精确路已有的 lse 归一化后整体缩放
    num = torch.matmul(wa, vcf) + num_e[:, :, :T] * we_scale.unsqueeze(-1)
    den = (wa * lengths).sum(-1) + we_scale
    out = num / den.clamp(min=1e-30).unsqueeze(-1)
    return out.permute(0, 2, 1, 3).to(q.dtype)


# 便捷包装: 与 sol_sm75_fixed_kernel 相同的对外接口
from sol_sm75_fixed_kernel import compute_route_exact  # noqa: E402


def sol_attn_sm75_torch(q, k, v, kc, vc, threshold, *, scale, sink_blocks=(0, 0), sink_q=(0, 0)):
    route = compute_route_exact(q, kc, threshold, scale, sink_blocks, sink_q)
    return sol_attn_torch(q, k, v, kc, vc, route, scale=scale)
