"""Turing fork (1506086927) CUDA 内核验证: 数值扫描 + 确定性 + 速度。

用 PYTHONPATH 指向 fork 目录运行:
  PYTHONPATH=C:\\Users\\22509\\Desktop\\rocm\\turing_sage python sage_cuda_verify.py
"""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import torch
import torch.nn.functional as F

import sageattention
from sageattention import sageattn
print("sageattention:", sageattention.__file__)

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)


def ref_fp32_chunked(q, k, v, chunk=64):
    Bb, S, Hh, _ = q.shape
    q32 = q.float().permute(0, 2, 1, 3)
    k32 = k.float().permute(0, 2, 3, 1)
    v32 = v.float().permute(0, 2, 1, 3)
    out = torch.empty(Bb, Hh, S, D, dtype=torch.float32, device=DEV)
    for i0 in range(0, S, chunk):
        i1 = min(i0 + chunk, S)
        sc = torch.matmul(q32[:, :, i0:i1], k32) * SM_SCALE
        e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
        out[:, :, i0:i1] = torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)
        del sc, e
    return out.permute(0, 2, 1, 3).contiguous()


def one(Bb, Hh, S, std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = ((torch.randn(Bb, S, Hh, D, generator=g, device=DEV) * std).to(torch.float16)
               for _ in range(3))
    ref = ref_fp32_chunked(q, k, v)
    with torch.no_grad():
        out = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
    if isinstance(out, tuple):
        out = out[0]
    of = out.float()
    cos = F.cosine_similarity(of.reshape(-1), ref.reshape(-1), dim=0).item()
    nan = bool(torch.isnan(out).any().item())
    del q, k, v, ref, of
    return cos, nan


CASES = [
    (1, 24, 1950, 1.0, 200),
    (1, 24, 8000, 1.0, 200),
    (1, 40, 30000, 1.0, 30),
    (1, 24, 1950, 10.0, 100),
    (2, 40, 8000, 1.0, 50),
]

total_fail = total = 0
for (b, h, s, std, reps) in CASES:
    nf = nn = 0
    worst = 1.0
    one(b, h, s, std, 0)
    for i in range(reps):
        cos, nan = one(b, h, s, std, i * 7 + 1)
        if nan:
            nn += 1
        if cos <= 0.99 or nan:
            nf += 1
            worst = min(worst, cos)
            print(f"  FAIL B{b} H{h} S{s} std{std} run{i}: cos={cos:.4f} nan={nan}", flush=True)
    total_fail += nf
    total += reps
    print(f"[B{b} H{h} S{s} std{std}] {nf}/{reps} 失败 (nan={nn}) worst={worst:.6f}", flush=True)
    torch.cuda.empty_cache()

print(f"\n=== 总失败 {total_fail}/{total} ===")
print("VERDICT:", "PASS" if total_fail == 0 else "FAIL")

print("\n=== 速度 (fork CUDA qattn vs SDPA) ===")
for (b, h, s) in [(1, 24, 1950), (1, 24, 8000), (1, 40, 30000)]:
    g = torch.Generator(device="cuda").manual_seed(1)
    q, k, v = ((torch.randn(b, s, h, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    with torch.no_grad():
        sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
        F.scaled_dot_product_attention(qh, kh, vh)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
        torch.cuda.synchronize()
        t1 = (time.perf_counter() - t0) / 20 * 1e3
        t0 = time.perf_counter()
        for _ in range(20):
            F.scaled_dot_product_attention(qh, kh, vh)
        torch.cuda.synchronize()
        t2 = (time.perf_counter() - t0) / 20 * 1e3
    print(f"  B{b} H{h} S{s}: fork {t1:.2f}ms  SDPA {t2:.2f}ms  speedup {t2/t1:.2f}x", flush=True)
    del q, k, v, qh, kh, vh
    torch.cuda.empty_cache()
