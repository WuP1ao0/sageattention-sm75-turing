"""竞态构造定位: _attn_fwd 的 warps/stages 网格 + 最小 int8 dot 复现。

同输入重复调用比较输出是否逐字节一致 (无需参考实现, 只测确定性)。

用法: python sage_race_grid.py
"""
import importlib.util
import inspect
import os

import torch
import triton
import triton.language as tl

DEV = torch.device("cuda")
D = 128
B, H, S = 1, 24, 8000

import sageattention.triton.attn_qk_int8_per_block as M
from sageattention.triton.quant_per_block import per_block_int8

BASE_SRC = inspect.getsource(M)


def build(tag, nw=None, ns=None):
    src = BASE_SRC
    if nw:
        src = src.replace("num_warps=4 if head_dim == 64 else 8", f"num_warps={nw}")
    if ns is not None:
        src = src.replace("num_stages=3 if head_dim == 64 else 4", f"num_stages={ns}")
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"_patched_grid_{tag}.py")
    open(p, "w", encoding="utf-8").write(src)
    spec = importlib.util.spec_from_file_location(f"patched_grid_{tag}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.forward


def det_rate(fn, reps=50):
    with torch.no_grad():
        ref = fn()
        ndiff = sum(1 for _ in range(reps - 1) if not torch.equal(fn(), ref))
    return ndiff


# ---------- 最小 int8 dot 复现内核 ----------
@triton.jit
def _mini_dot(Q8, K8, Out, stride_qn, stride_kn, stride_on,
              kv_len, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
    q = tl.load(Q8 + offs_m[:, None] * stride_qn + offs_k[None, :])
    K_ptrs = K8 + offs_n[None, :] * stride_kn + offs_k[:, None]
    for start_n in range(0, kv_len, BLOCK_N):
        k = tl.load(K_ptrs)
        acc += tl.dot(q, k)
        K_ptrs += BLOCK_N * stride_kn
    tl.store(Out + offs_m[:, None] * stride_on + offs_n[None, :], acc.to(tl.float32))


def mini_dot(q8, k8, nw, ns):
    # q8: [S, D] int8, k8: [S, D] int8 -> out: [S, BLOCK_N] 只算前 BLOCK_N 列... 简化: 全量太大, 算一个 M-block x 全部 N 的 int32 再求和
    qm = q8[:128].contiguous()
    out = torch.empty(128, 64, dtype=torch.float32, device=DEV)
    grid = (1,)
    _mini_dot[grid](qm, k8, out, qm.stride(0), k8.stride(0), out.stride(0),
                    S, HEAD_DIM=D, BLOCK_M=128, BLOCK_N=64, num_warps=nw, num_stages=ns)
    return out


def main():
    g = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    km = k.mean(dim=1, keepdim=True)
    q8, qs, k8, ks = per_block_int8(q, k, km=km, sm_scale=SM_SCALE_VAL, tensor_layout="NHD")

    print("=== 网格: num_warps x num_stages, 同输入 50 次不一致次数 ===", flush=True)
    for nw in (1, 2, 4, 8):
        for ns in (1, 2, 4):
            fwd = build(f"w{nw}s{ns}", nw=nw, ns=ns)
            fn = lambda: fwd(q8, k8, v, qs, ks, tensor_layout="NHD",
                             output_dtype=torch.float16)[0]
            try:
                fn()  # JIT
                torch.cuda.synchronize()
                nd = det_rate(fn)
                print(f"  warps={nw} stages={ns}: {nd}/49 不一致", flush=True)
            except Exception as e:
                print(f"  warps={nw} stages={ns}: 编译/运行错误 {type(e).__name__}", flush=True)

    print("=== 最小 int8 dot 复现 (无 softmax, 无流水线逻辑) ===", flush=True)
    for nw in (4, 8):
        for ns in (1, 4):
            fn = lambda: mini_dot(q8[0, :, 0, :], k8[0, :, 0, :], nw, ns)
            fn()
            torch.cuda.synchronize()
            nd = det_rate(fn)
            print(f"  mini_dot warps={nw} stages={ns}: {nd}/49 不一致", flush=True)


SM_SCALE_VAL = 1.0 / (D ** 0.5)

if __name__ == "__main__":
    main()
