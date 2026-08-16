"""诊断: S8192 精确模式失败是路由错误还是精确路径数值错误。

对比同一失败输入:
  A. sol_attn(tau=-100)
  B. 手动把 threshold 强制 -inf 后直调内核 (绕过路由)
  C. fp32 参考
若 B 正确而 A 错误 -> 路由/threshold 计算在 fp16 下出问题。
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


for seed in (8 * 7 + 1, 10 * 7 + 1, 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    ref = ref_fp32(q, k, v)

    with torch.no_grad():
        out_a = fwd.sol_attn(q, k, v, tau=-100.0)

        # B: 手动 prepare, threshold 强制 -inf, 直调 pointer 内核
        kc, vc, threshold = prepare(q, k, v, tau=-100.0, scale=SM, thresh_type="diag")
        print(f"seed={seed} threshold: dtype={threshold.dtype} "
              f"nan={torch.isnan(threshold).any().item()} inf={torch.isinf(threshold).any().item()} "
              f"min={threshold.min().item():.3g} max={threshold.max().item():.3g} "
              f"kc: nan={torch.isnan(kc).any().item()} max={kc.abs().max().item():.3g}")
        blocks = triton.cdiv(S, BLOCK)
        threshold_forced = torch.full_like(threshold, -float("inf"))
        out_b = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        fwd._forward_ptr[(1, blocks, B * H)](
            q, k, v, kc, vc, threshold_forced, out_b,
            SM, 0, 0, 0, 0, S,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            H=H, D=D, NT=blocks, BV=D, BLOCK_SIZE=BLOCK, GROUP_SIZE=32,
        )
        torch.cuda.synchronize()
    print(f"  A(原路由) vs ref: cos={cos(out_a, ref):.6f}")
    print(f"  B(强制全精确) vs ref: cos={cos(out_b, ref):.6f}")
