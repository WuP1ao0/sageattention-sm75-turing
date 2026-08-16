"""sm75 dtype 能力探针: tl.dot 对 bf16 / fp16 / int8 输入的正确性与速度。

决定 Sol-Attn 移植路线是否成立:
- bf16 dot 若编译失败/错误/极慢 -> Sol 精确路径在 sm75 无立足点
- int8 dot (已知可用) 若正常 -> 还有 int8_qk 路径可救
"""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import torch
import triton
import triton.language as tl
import torch.nn.functional as F

print("triton", triton.__version__, "| device", torch.cuda.get_device_name(0),
      torch.cuda.get_device_capability(0))


@triton.jit
def dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               OUT_FP32: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, K)
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
    b = tl.load(B + offs_k[:, None] * N + offs_n[None, :])
    if OUT_FP32:
        acc = tl.dot(a, b, out_dtype=tl.float32)
    else:
        acc = tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def probe(dtype, M=128, N=128, K=128):
    print(f"\n--- {dtype} ---")
    try:
        if dtype == torch.int8:
            a = torch.randint(-127, 127, (M, K), dtype=torch.int8, device="cuda")
            b = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
            ref = (a.float() @ b.float())
            out_dt = torch.float32
            out_fp32 = True
        else:
            a = torch.randn(M, K, dtype=dtype, device="cuda")
            b = torch.randn(K, N, dtype=dtype, device="cuda")
            ref = (a.float() @ b.float())
            out_dt = torch.float32
            out_fp32 = True
        c = torch.empty(M, N, dtype=out_dt, device="cuda")
        dot_kernel[(1,)](a, b, c, M, N, K, OUT_FP32=out_fp32)
        torch.cuda.synchronize()
        err = (c - ref).abs().max().item()
        rel = err / ref.abs().max().item()
        print(f"  编译运行 OK, max_abs_err={err:.4g}, rel={rel:.4g}")
        # 计时 (大矩阵循环)
        M2, N2, K2 = 2048, 2048, 2048
        if dtype == torch.int8:
            a2 = torch.randint(-127, 127, (M2, K2), dtype=torch.int8, device="cuda")
            b2 = torch.randint(-127, 127, (K2, N2), dtype=torch.int8, device="cuda")
        else:
            a2 = torch.randn(M2, K2, dtype=dtype, device="cuda")
            b2 = torch.randn(K2, N2, dtype=dtype, device="cuda")
        c2 = torch.empty(M2, N2, dtype=out_dt, device="cuda")
        grid = (M2 // M, N2 // N)
        # 简单 tiled 版本太重, 就循环调用单 tile 估算吞吐量 (仅相对比较)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(20):
            dot_kernel[(1,)](a, b, c, M, N, K, OUT_FP32=out_fp32)
        torch.cuda.synchronize()
        t_tile = (time.perf_counter() - t0) / 20 * 1e6
        print(f"  单 tile ({M}x{N}x{K}) 耗时 {t_tile:.1f} us")
        return True
    except Exception as e:
        print(f"  失败: {type(e).__name__}: {str(e)[:300]}")
        return False


probe(torch.float16)
probe(torch.bfloat16)
probe(torch.int8)
