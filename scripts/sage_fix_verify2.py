"""warps=4 补丁的加强验证 + 速度基准。

修复: _attn_fwd 启动参数 num_warps 8 -> 4 (sm75 上 8 warp 跨 warp 归约竞态)。

用法: python sage_fix_verify2.py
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

src = inspect.getsource(M)
src = src.replace("num_warps=4 if head_dim == 64 else 8", "num_warps=4")
assert "num_warps=4\n" in src or src.count("num_warps=4") >= 1
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_patched_attn_warps4.py")
open(p, "w", encoding="utf-8").write(src)
spec = importlib.util.spec_from_file_location("patched_attn_warps4", p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
C.attn_false = mod.forward


def ref_fp32_chunked(q, k, v, chunk=64):
    """分块 fp32 参考, 控制显存。q/k/v: [B, S, H, D] NHD"""
    Bb, S, Hh, _ = q.shape
    q32 = q.float().permute(0, 2, 1, 3)   # B H S D
    k32 = k.float().permute(0, 2, 3, 1)   # B H D S
    v32 = v.float().permute(0, 2, 1, 3)   # B H S D
    out = torch.empty(Bb, Hh, S, D, dtype=torch.float32, device=DEV)
    for i0 in range(0, S, chunk):
        i1 = min(i0 + chunk, S)
        sc = torch.matmul(q32[:, :, i0:i1], k32) * SM_SCALE
        e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
        out[:, :, i0:i1] = torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)
        del sc, e
    return out.permute(0, 2, 1, 3).contiguous()


def run_case(Bb, Hh, S, std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = ((torch.randn(Bb, S, Hh, D, generator=g, device=DEV) * std).to(torch.float16)
               for _ in range(3))
    ref = ref_fp32_chunked(q, k, v)
    with torch.no_grad():
        out = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                              is_causal=False, sm_scale=SM_SCALE)
    of = out.float()
    cos = F.cosine_similarity(of.reshape(-1), ref.reshape(-1), dim=0).item()
    del q, k, v, ref, of, out
    return cos


CASES = [
    (1, 24, 1950, 1.0, 500),
    (1, 24, 8000, 1.0, 300),
    (1, 40, 30000, 1.0, 50),
    (1, 24, 1950, 10.0, 200),
    (2, 40, 8000, 1.0, 100),
]


def main():
    total_fail = total = 0
    for (b, h, s, std, reps) in CASES:
        nf = 0
        worst = 1.0
        t0 = time.time()
        run_case(b, h, s, std, 0)  # warmup/JIT
        for i in range(reps):
            cos = run_case(b, h, s, std, i * 7 + 1)
            if cos <= 0.99:
                nf += 1
                worst = min(worst, cos)
                print(f"  FAIL B{b} H{h} S{s} std{std} run{i}: cos={cos:.4f}", flush=True)
        total_fail += nf
        total += reps
        print(f"[B{b} H{h} S{s} std{std}] {nf}/{reps} 失败 worst_cos={worst:.6f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    print(f"\n=== 总失败: {total_fail}/{total} ===")
    print("VERDICT:", "PASS" if total_fail == 0 else "FAIL")

    # 速度基准: warps=4 sage vs SDPA
    print("\n=== 速度基准 (warps=4) ===")
    for (b, h, s) in [(1, 24, 1950), (1, 24, 8000), (1, 40, 30000)]:
        g = torch.Generator(device="cuda").manual_seed(1)
        q, k, v = ((torch.randn(b, s, h, D, generator=g, device=DEV)).to(torch.float16)
                   for _ in range(3))
        qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
        with torch.no_grad():
            sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                            is_causal=False, sm_scale=SM_SCALE)
            F.scaled_dot_product_attention(qh, kh, vh)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                                is_causal=False, sm_scale=SM_SCALE)
            torch.cuda.synchronize()
            t_sage = (time.perf_counter() - t0) / 20 * 1e3
            t0 = time.perf_counter()
            for _ in range(20):
                F.scaled_dot_product_attention(qh, kh, vh)
            torch.cuda.synchronize()
            t_sdpa = (time.perf_counter() - t0) / 20 * 1e3
        print(f"  B{b} H{h} S{s}: sage_w4 {t_sage:.2f}ms  SDPA {t_sdpa:.2f}ms  "
              f"speedup {t_sdpa / t_sage:.2f}x", flush=True)
        del q, k, v, qh, kh, vh
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
