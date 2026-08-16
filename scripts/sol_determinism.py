"""Sol-Attn sm75 确定性与稳定性扫描 (sage 教训: 正确性必须含重复性校验)。

用法: python sol_determinism.py
"""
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
SM = 1.0 / (D ** 0.5)


def ref_fp32(q, k, v):
    q32 = q.float().transpose(1, 2)
    k32 = k.float().transpose(1, 2)
    v32 = v.float().transpose(1, 2)
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM
    e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
    return (torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous()


def run(B, H, S, tau, int8_qk, seed, reps):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    with torch.no_grad():
        ref_out = fwd.sol_attn(q, k, v, tau=tau, int8_qk=int8_qk)
        ndiff = sum(1 for _ in range(reps - 1)
                    if not torch.equal(fwd.sol_attn(q, k, v, tau=tau, int8_qk=int8_qk), ref_out))
    return ndiff, reps - 1


def exact_sweep(B, H, S, reps=50):
    """随机输入, 全精确模式, 与 fp32 参考对比 + 确定性"""
    fails = 0
    for i in range(reps):
        g = torch.Generator(device="cuda").manual_seed(i * 7 + 1)
        q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
                   for _ in range(3))
        with torch.no_grad():
            out = fwd.sol_attn(q, k, v, tau=-100.0)
        cos = F.cosine_similarity(out.float().reshape(-1), ref_fp32(q, k, v).reshape(-1), dim=0).item()
        if cos <= 0.999:
            fails += 1
            print(f"  FAIL S{S} run{i}: cos={cos:.6f}", flush=True)
    return fails


print("=== 确定性探针 (同输入 50 次, 不一致次数) ===")
for (tau, i8, label) in [(-100.0, False, "精确"), (1.0, False, "生产fp16"), (1.0, True, "生产int8qk")]:
    for S in (1950, 8192):
        nd, n = run(1, 24, S, tau, i8, 42, 50)
        print(f"  [{label}] S{S}: {nd}/{n} 不一致", flush=True)

print("=== 精确模式随机扫描 (cos<=0.999 记失败) ===")
for S, reps in [(1950, 100), (8192, 50)]:
    nf = exact_sweep(1, 24, S, reps)
    print(f"  S{S}: {nf}/{reps} 失败", flush=True)
