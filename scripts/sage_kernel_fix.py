"""sm75 sage triton 内核修复实验: 补丁变体 × 偶发失败率扫描。

每个变体 exec 修改后的 attn_qk_int8_per_block 模块源码并 monkeypatch
sageattention.core.attn_false, 然后经 sageattn_qk_int8_pv_fp16_triton 完整管线
跑 N 次随机输入, 统计 cos<=0.99 的失败率。

用法: python sage_kernel_fix.py [reps] [变体名...]
"""
import importlib.util
import inspect
import os
import sys
import time

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)
B, H, S = 1, 24, 1950

import sageattention.core as C
from sageattention.core import sageattn_qk_int8_pv_fp16_triton
import sageattention.triton.attn_qk_int8_per_block as M

BASE_SRC = inspect.getsource(M)


def build_variant(tag, loads_other0=False, bm=None, bn=None, nw=None, ns=None):
    src = BASE_SRC
    if loads_other0:
        src = src.replace("k = tl.load(K_ptrs, mask=k_mask)",
                          "k = tl.load(K_ptrs, mask=k_mask, other=0)")
        src = src.replace("v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))",
                          "v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n), other=0)")
        src = src.replace("q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len)",
                          "q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len, other=0)")
        assert "other=0" in src
    if bm: src = src.replace("BLOCK_M = 128", f"BLOCK_M = {bm}")
    if bn: src = src.replace("BLOCK_N = 64", f"BLOCK_N = {bn}")
    if nw: src = src.replace("num_warps=4 if head_dim == 64 else 8", f"num_warps={nw}")
    if ns is not None: src = src.replace("num_stages=3 if head_dim == 64 else 4", f"num_stages={ns}")
    mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"_patched_attn_{tag}.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"patched_attn_{tag}", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.forward


def make_activations(std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple((torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
                 for _ in range(3))


def ref_fp32(q, k, v):
    q32 = q.float().transpose(1, 2).contiguous()
    k32 = k.float().transpose(1, 2).contiguous()
    v32 = v.float().transpose(1, 2).contiguous()
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM_SCALE
    mx = sc.max(dim=-1, keepdim=True).values
    e = torch.exp(sc - mx)
    num = torch.matmul(e, v32)
    return (num / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous().float()


def run_pipeline(q, k, v):
    return sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                           is_causal=False, sm_scale=SM_SCALE)


def sweep(reps, label):
    nf = 0
    worst = 1.0
    t_kernel = []
    for i in range(reps):
        seed = i * 7 + 1
        q, k, v = make_activations(1.0, seed)
        ref = ref_fp32(q, k, v)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = run_pipeline(q, k, v)
        torch.cuda.synchronize()
        t_kernel.append(time.perf_counter() - t0)
        of = out.float()
        cos = F.cosine_similarity(of.reshape(-1), ref.reshape(-1), dim=0).item()
        if cos <= 0.99:
            nf += 1
            worst = min(worst, cos)
            print(f"    FAIL run{i:03d} seed{seed}: cos={cos:.4f} "
                  f"max_abs={(of - ref).abs().max().item():.2e}", flush=True)
    avg = sum(t_kernel) / len(t_kernel) * 1e3
    print(f"  [{label}] {nf}/{reps} 失败 ({nf / reps * 100:.1f}%) worst_cos={worst:.4f} avg={avg:.2f}ms",
          flush=True)
    return nf


def determinism_probe(reps=50):
    q, k, v = make_activations(1.0, 12345)
    with torch.no_grad():
        outs = [run_pipeline(q, k, v) for _ in range(reps)]
    base = outs[0]
    ndiff = sum(1 for o in outs[1:] if not torch.equal(o, base))
    print(f"  [确定性探针] 同输入 {reps} 次, 输出不同次数: {ndiff}", flush=True)


VARIANTS = {
    "baseline":           dict(),
    "other0":             dict(loads_other0=True),
    "cfg_bm64_bn64_w4_s2": dict(bm=64, bn=64, nw=4, ns=2),
    "cfg_bm128_bn64_w8_s2": dict(bm=128, bn=64, nw=8, ns=2),
    "cfg_bm128_bn32_w8_s2": dict(bm=128, bn=32, nw=8, ns=2),
    "cfg_bm64_bn64_w8_s2": dict(bm=64, bn=64, nw=8, ns=2),
    "cfg_bm128_bn64_w8_s1": dict(bm=128, bn=64, nw=8, ns=1),
    "other0_bm128_bn64_w8_s2": dict(loads_other0=True, bm=128, bn=64, nw=8, ns=2),
    "cfg_bm64_bn32_w4_s2": dict(bm=64, bn=32, nw=4, ns=2),
}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    names = sys.argv[2:] or list(VARIANTS)
    print(f"=== reps={reps} variants={names} ({B}x{S}x{H} D={D} NHD fp16 std=1) ===", flush=True)
    results = {}
    for name in names:
        print(f"[{name}] {VARIANTS[name]}", flush=True)
        C.attn_false = build_variant(name, **VARIANTS[name])
        q, k, v = make_activations(1.0, 0)   # warmup / JIT
        with torch.no_grad():
            run_pipeline(q, k, v)
        results[name] = sweep(reps, name)
        determinism_probe()
    print("\n=== 汇总 ===")
    for name, nf in results.items():
        print(f"  {name}: {nf}/{reps}")


if __name__ == "__main__":
    main()
