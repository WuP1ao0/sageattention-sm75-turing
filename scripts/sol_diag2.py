"""诊断残余失败: 找到失败 seed, 按块对比, 检查路由/阈值。

用法: python sol_diag2.py
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"C:/Users/22509/Desktop/rocm/sol-check")

import torch
import torch.nn.functional as F
import triton

import sol_kernel.fwd as fwd
from sol_kernel.preprocess import prepare

fwd._validate = lambda q, k, v, kv_splits, thresh_type: (7, 5)
fwd._use_pointer_arch = lambda arch: True

DEV = torch.device("cuda")
D = 128
B, H, S = 1, 24, 8192
SM = 1.0 / (D ** 0.5)
BLOCK = 64


def ref_fp32(q, k, v):
    q32 = q.float().transpose(1, 2)
    k32 = k.float().transpose(1, 2)
    v32 = v.float().transpose(1, 2)
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM
    e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
    return (torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous()


def cos(a, b):
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


# 先复现 sweep 找到失败 seed
fails = []
for i in range(50):
    g = torch.Generator(device="cuda").manual_seed(i * 7 + 1)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    with torch.no_grad():
        out = fwd.sol_attn(q, k, v, tau=-100.0)
    c = cos(out, ref_fp32(q, k, v))
    if c <= 0.999:
        fails.append((i, i * 7 + 1, c))
print("失败 seeds:", fails, flush=True)
if not fails:
    print("本轮零失败")
    raise SystemExit

i, seed, c = fails[0]
g = torch.Generator(device="cuda").manual_seed(seed)
q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
           for _ in range(3))
ref = ref_fp32(q, k, v)
with torch.no_grad():
    out = fwd.sol_attn(q, k, v, tau=-100.0)
    kc, vc, threshold = prepare(q, k, v, tau=-100.0, scale=SM, thresh_type="diag")

print(f"\nseed={seed} cos={c:.4f}")
print(f"threshold: dtype={threshold.dtype} nan={torch.isnan(threshold).any().item()} "
      f"inf={torch.isinf(threshold).any().item()} min={threshold.min().item():.4g} max={threshold.max().item():.4g}")
print(f"kc: nan={torch.isnan(kc).any().item()} absmax={kc.abs().max().item():.4g}")

# 按 (head, q-block) 找错误位置
err = (out.float() - ref).reshape(B, S // BLOCK, BLOCK, H, D)
block_err = err.pow(2).mean(dim=(0, 2, 3, 4)).sqrt()  # [nblocks] per q-block over all heads... 
# 更细: per (q_block, head)
be2 = err.pow(2).mean(dim=(0, 2, 4)).sqrt()  # [nqb, H]
bad = (be2 > 0.01).nonzero()
print(f"坏块数量 (rmse>0.01): {bad.shape[0]}, 前 10 个 (q_block, head): {bad[:10].tolist()}")
# 坏块是否集中在特定 q_block 或 head
if bad.shape[0]:
    qb_unique = bad[:, 0].unique()
    h_unique = bad[:, 1].unique()
    print(f"涉及 q_block: {qb_unique.tolist()[:20]} (共 {len(qb_unique)})")
    print(f"涉及 head: {h_unique.tolist()[:20]} (共 {len(h_unique)})")
