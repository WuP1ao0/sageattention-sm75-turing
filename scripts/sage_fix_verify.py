"""other=0 修复的加强验证: 多形状 × 大样本 × 极端激活。

用法: python sage_fix_verify.py
"""
import importlib.util
import inspect
import os
import time

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)

import sageattention.core as C
from sageattention.core import sageattn_qk_int8_pv_fp16_triton
import sageattention.triton.attn_qk_int8_per_block as M

# 打 other=0 补丁并落盘为真实文件再 import (triton.jit 需要真实源文件)
src = inspect.getsource(M)
src = src.replace("k = tl.load(K_ptrs, mask=k_mask)",
                  "k = tl.load(K_ptrs, mask=k_mask, other=0)")
src = src.replace("v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))",
                  "v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n), other=0)")
src = src.replace("q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len)",
                  "q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len, other=0)")
assert src.count("other=0") == 3
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_patched_attn_verify.py")
open(p, "w", encoding="utf-8").write(src)
spec = importlib.util.spec_from_file_location("patched_attn_verify", p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
C.attn_false = mod.forward


def run_case(B, H, S, std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
               for _ in range(3))
    q32 = q.float().transpose(1, 2).contiguous()
    k32 = k.float().transpose(1, 2).contiguous()
    v32 = v.float().transpose(1, 2).contiguous()
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM_SCALE
    e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
    ref = (torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous()
    with torch.no_grad():
        out = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                              is_causal=False, sm_scale=SM_SCALE)
    of = out.float()
    cos = F.cosine_similarity(of.reshape(-1), ref.reshape(-1), dim=0).item()
    return cos, (of - ref).abs().max().item()


CASES = [
    # (B, H, S, std, reps)
    (1, 24, 1950, 1.0, 500),
    (1, 24, 8000, 1.0, 300),
    (1, 40, 30000, 1.0, 50),
    (1, 24, 1950, 10.0, 200),   # 极端激活
    (2, 40, 8000, 1.0, 100),    # batch>1
]


def main():
    total_fail = 0
    for (b, h, s, std, reps) in CASES:
        nf = 0
        worst = 1.0
        t0 = time.time()
        # warmup / JIT
        run_case(b, h, s, std, 0)
        for i in range(reps):
            cos, ma = run_case(b, h, s, std, i * 7 + 1)
            if cos <= 0.99:
                nf += 1
                worst = min(worst, cos)
                print(f"  FAIL B{b} H{h} S{s} std{std} run{i}: cos={cos:.4f} max_abs={ma:.2e}",
                      flush=True)
        total_fail += nf
        print(f"[B{b} H{h} S{s} std{std}] {nf}/{reps} 失败, worst_cos={worst:.6f}, "
              f"用时 {time.time() - t0:.0f}s", flush=True)
    print(f"\n=== 总失败: {total_fail} / {sum(c[4] for c in CASES)} ===")
    print("VERDICT:", "PASS (修复有效)" if total_fail == 0 else "FAIL (仍有偶发损坏)")


if __name__ == "__main__":
    main()
