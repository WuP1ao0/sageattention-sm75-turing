import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"C:/Users/22509/Desktop/rocm/sol-check")

import torch
import torch.nn.functional as F

import sol_kernel.fwd as fwd
fwd._validate = lambda q, k, v, kv_splits, thresh_type: (7, 5)
fwd._use_pointer_arch = lambda arch: True

DEV = torch.device("cuda")
D = 128
B, H, S = 1, 24, 8192
SM = 1.0 / (D ** 0.5)

g = torch.Generator(device="cuda").manual_seed(246)
q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
           for _ in range(3))

q32 = q.float().transpose(1, 2)
k32 = k.float().transpose(1, 2)
v32 = v.float().transpose(1, 2)
sc = torch.matmul(q32, k32.transpose(2, 3)) * SM
e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
ref = (torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous()

with torch.no_grad():
    out = fwd.sol_attn(q, k, v, tau=-100.0)

of, rf = out.float(), ref
print("out: nan", torch.isnan(out).any().item(), "inf", torch.isinf(out).any().item(),
      "absmax", of.abs().max().item())
print("ref: nan", torch.isnan(rf).any().item(), "absmax", rf.abs().max().item())
d = of - rf
print("diff absmax", d.abs().max().item(), "rmse", d.pow(2).mean().sqrt().item())
print("cos", F.cosine_similarity(of.reshape(-1), rf.reshape(-1), dim=0).item())
# 找出 diff 大的位置
idx = (d.abs() > 1.0).nonzero()
print("diff>1 的元素数:", idx.shape[0])
if idx.shape[0]:
    print("前 10 个位置 [b, s, h, d]:", idx[:10].tolist())
    svals = idx[:, 1].unique()
    print("涉及 token 范围:", svals.min().item(), "-", svals.max().item(), "共", len(svals))
