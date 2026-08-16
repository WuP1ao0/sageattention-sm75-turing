"""Sol-Attn sm75 尖刺测试: 绕过架构门, fp16 直调 pointer 内核。

用法: python sol_sm75_spike.py
"""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"C:/Users/22509/Desktop/rocm/sol-check")

import torch
import torch.nn.functional as F

import sol_kernel.fwd as fwd

# 绕过架构与 dtype 校验, 强制 pointer 路径
fwd._validate = lambda q, k, v, kv_splits, thresh_type: (7, 5)
fwd._use_pointer_arch = lambda arch: True

DEV = torch.device("cuda")
D = 128
B, H, S = 1, 24, 8192


def ref_fp32_chunked(q, k, v, chunk=64):
    SM = 1.0 / (D ** 0.5)
    Bb, T, Hh, _ = q.shape
    q32 = q.float().permute(0, 2, 1, 3)
    k32 = k.float().permute(0, 2, 3, 1)
    v32 = v.float().permute(0, 2, 1, 3)
    out = torch.empty(Bb, Hh, T, D, dtype=torch.float32, device=DEV)
    for i0 in range(0, T, chunk):
        i1 = min(i0 + chunk, T)
        sc = torch.matmul(q32[:, :, i0:i1], k32) * SM
        e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
        out[:, :, i0:i1] = torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)
        del sc, e
    return out.permute(0, 2, 1, 3).contiguous()


def metrics(out, ref):
    of, rf = out.float().reshape(-1), ref.float().reshape(-1)
    cos = F.cosine_similarity(of, rf, dim=0).item()
    rmse = (of - rf).pow(2).mean().sqrt().item()
    rel_l2 = (of - rf).norm().item() / (rf.norm().item() + 1e-12)
    return cos, rmse, rel_l2


def main():
    g = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    ref = ref_fp32_chunked(q, k, v)

    for tau, label in [(-100.0, "全精确 tau=-100"), (1.0, "生产 tau=1.0")]:
        try:
            out = fwd.sol_attn(q, k, v, tau=tau)
            torch.cuda.synchronize()
            cos, rmse, rel = metrics(out, ref)
            print(f"[{label}] cos={cos:.6f} rmse={rmse:.2e} rel_l2={rel:.4f}")
        except Exception as e:
            print(f"[{label}] 失败: {type(e).__name__}: {str(e)[:300]}")
            import traceback; traceback.print_exc()
            return

    # int8_qk 路径
    try:
        out = fwd.sol_attn(q, k, v, tau=1.0, int8_qk=True)
        torch.cuda.synchronize()
        cos, rmse, rel = metrics(out, ref)
        print(f"[int8_qk tau=1.0] cos={cos:.6f} rmse={rmse:.2e} rel_l2={rel:.4f}")
    except Exception as e:
        print(f"[int8_qk] 失败: {type(e).__name__}: {str(e)[:300]}")

    # 速度: fp16 Sol vs SDPA (各 warmup + 20 次)
    qh, kh, vh = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    with torch.no_grad():
        fwd.sol_attn(q, k, v, tau=1.0)
        F.scaled_dot_product_attention(qh, kh, vh)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            fwd.sol_attn(q, k, v, tau=1.0)
        torch.cuda.synchronize()
        t_sol = (time.perf_counter() - t0) / 20 * 1e3
        t0 = time.perf_counter()
        for _ in range(20):
            F.scaled_dot_product_attention(qh, kh, vh)
        torch.cuda.synchronize()
        t_sdpa = (time.perf_counter() - t0) / 20 * 1e3
        try:
            t0 = time.perf_counter()
            for _ in range(20):
                fwd.sol_attn(q, k, v, tau=1.0, int8_qk=True)
            torch.cuda.synchronize()
            t_i8 = (time.perf_counter() - t0) / 20 * 1e3
        except Exception:
            t_i8 = float("nan")
    print(f"\n速度 B{B} H{H} S{S}: sol_fp16 {t_sol:.2f}ms  sol_int8qk {t_i8:.2f}ms  SDPA {t_sdpa:.2f}ms")
    print(f"加速比: fp16 {t_sdpa/t_sol:.2f}x, int8_qk {t_sdpa/t_i8:.2f}x")


if __name__ == "__main__":
    main()
