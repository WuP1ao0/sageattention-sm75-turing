"""哨兵护栏实验: 检测 sm75 sage triton 内核是否存在越界写。

设计: 在 q/k/v (fp16 输入) 前后分配填满哨兵值的大缓冲区; 打补丁的 forward
在输出 o 前后也加护栏。每次调用后检查所有护栏是否完好。
若护栏被踩 -> 越界写实锤, 且能定位是哪个缓冲区、哪个方向。

用法: python sage_guard_test.py [reps]
"""
import importlib.util
import inspect
import os
import sys

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)
B, H, S = 1, 24, 8000          # 失败率最高的形状
GUARD_BYTES = 64 * 1024 * 1024  # 64MB 护栏
SENT = 77.0                     # 哨兵值 (fp16 可精确表示)

import sageattention.core as C
from sageattention.core import sageattn_qk_int8_pv_fp16_triton
import sageattention.triton.attn_qk_int8_per_block as M

# 补丁版 forward: o 分配改为 大buffer中段, 前后带护栏
src = inspect.getsource(M)
old = '    o = torch.empty(q.shape, dtype=output_dtype, device=q.device)'
new = '''    _flat = torch.empty(q.numel() + 2 * GUARD_NUM, dtype=output_dtype, device=q.device)
    _flat[:GUARD_NUM].fill_(SENTINEL)
    _flat[GUARD_NUM + q.numel():].fill_(SENTINEL)
    o = _flat[GUARD_NUM:GUARD_NUM + q.numel()].view(q.shape)
    o._guard_buf = _flat'''
assert old in src
src = src.replace(old, new)
src = src.replace("def forward(", "GUARD_NUM = None\nSENTINEL = None\ndef forward(", 1)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_patched_attn_guard.py")
open(p, "w", encoding="utf-8").write(src)
spec = importlib.util.spec_from_file_location("patched_attn_guard", p)
mod = importlib.util.module_from_spec(spec)
mod.GUARD_NUM = GUARD_BYTES // 2
mod.SENTINEL = SENT
spec.loader.exec_module(mod)
# exec 后再设一次 (模块级常量在函数引用 globals)
mod.GUARD_NUM = GUARD_BYTES // 2
mod.SENTINEL = SENT
C.attn_false = mod.forward


def alloc_guarded(shape, dtype):
    numel = 1
    for s in shape:
        numel *= s
    g_pre = torch.full((GUARD_BYTES // 2,), SENT, dtype=torch.float16, device=DEV)
    t = torch.randn(shape, device=DEV).to(dtype)
    g_post = torch.full((GUARD_BYTES // 2,), SENT, dtype=torch.float16, device=DEV)
    return g_pre, t, g_post


def guard_ok(g):
    return bool((g == SENT).all().item())


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    g_q_pre, q, g_q_post = alloc_guarded((B, S, H, D), torch.float16)
    g_k_pre, k, g_k_post = alloc_guarded((B, S, H, D), torch.float16)
    g_v_pre, v, g_v_post = alloc_guarded((B, S, H, D), torch.float16)
    guards = {"q_pre": g_q_pre, "q_post": g_q_post,
              "k_pre": g_k_pre, "k_post": g_k_post,
              "v_pre": g_v_pre, "v_post": g_v_post}
    print(f"=== guard test B{B} H{H} S{S} reps={reps} guard={GUARD_BYTES // 1e6:.0f}MB ===", flush=True)

    # warmup + JIT
    with torch.no_grad():
        out = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                              is_causal=False, sm_scale=SM_SCALE)
    torch.cuda.synchronize()

    # fp32 参考 (S8000 全量 sc = 24*8000*8000*4B = 6.1GB, 可以接受)
    q32 = q.float().transpose(1, 2).contiguous()
    k32 = k.float().transpose(1, 2).contiguous()
    v32 = v.float().transpose(1, 2).contiguous()
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM_SCALE
    e = torch.exp(sc - sc.max(dim=-1, keepdim=True).values)
    ref = (torch.matmul(e, v32) / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous()
    del q32, k32, v32, sc, e
    torch.cuda.empty_cache()

    nf = 0
    o_guard = out._guard_buf if hasattr(out, "_guard_buf") else None
    for i in range(reps):
        with torch.no_grad():
            out = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                                  is_causal=False, sm_scale=SM_SCALE)
        torch.cuda.synchronize()
        cos = F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        bad_guards = [name for name, g in guards.items() if not guard_ok(g)]
        if o_guard is not None:
            n = GUARD_BYTES // 2
            if not bool((o_guard[:n] == SENT).all().item()):
                bad_guards.append("o_pre")
            if not bool((o_guard[n + out.numel():] == SENT).all().item()):
                bad_guards.append("o_post")
        fail = cos <= 0.99
        if fail or bad_guards:
            nf += fail
            print(f"run{i:03d}: cos={cos:.4f} {'FAIL' if fail else 'ok'} "
                  f"护栏被踩: {bad_guards if bad_guards else '无'}", flush=True)
        if bad_guards:
            print("  *** 越界写实锤 ***", flush=True)
    print(f"\n=== {nf}/{reps} 失败; 护栏检查完成 ===", flush=True)


if __name__ == "__main__":
    main()
