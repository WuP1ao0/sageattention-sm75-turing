"""竞态定位: 同输入重复调用, 比较输出是否逐字节一致。

A) 完整管线 100x
B) 量化一次后直调 attention kernel 100x
C) 只跑量化 kernel 100x, 比较量化输出

用法: python sage_isolate_race.py [reps] [S]
"""
import sys

import torch

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)

import sageattention.core as C
from sageattention.core import sageattn_qk_int8_pv_fp16_triton
from sageattention.triton.quant_per_block import per_block_int8
from sageattention.triton.attn_qk_int8_per_block import forward as attn_fwd


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    B, H = 1, 24
    g = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = ((torch.randn(B, S, H, D, generator=g, device=DEV)).to(torch.float16)
               for _ in range(3))
    km = k.mean(dim=1, keepdim=True)  # smooth_k=True 路径

    # --- A: 完整管线 ---
    with torch.no_grad():
        ref = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                              is_causal=False, sm_scale=SM_SCALE)
        diffs_a = 0
        for _ in range(reps - 1):
            out = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                                  is_causal=False, sm_scale=SM_SCALE)
            if not torch.equal(out, ref):
                diffs_a += 1
    print(f"A 完整管线: {diffs_a}/{reps - 1} 次输出与首次不同", flush=True)

    # --- C: 只跑量化 kernel ---
    q8_0, qs_0, k8_0, ks_0 = per_block_int8(q, k, km=km, sm_scale=SM_SCALE, tensor_layout="NHD")
    diffs_c = 0
    for _ in range(reps - 1):
        q8, qs, k8, ks = per_block_int8(q, k, km=km, sm_scale=SM_SCALE, tensor_layout="NHD")
        if not (torch.equal(q8, q8_0) and torch.equal(qs, qs_0)
                and torch.equal(k8, k8_0) and torch.equal(ks, ks_0)):
            diffs_c += 1
    print(f"C 量化kernel: {diffs_c}/{reps - 1} 次输出与首次不同", flush=True)

    # --- B: 固定量化结果, 直调 attention kernel ---
    with torch.no_grad():
        ref_b = attn_fwd(q8_0, k8_0, v, qs_0, ks_0, tensor_layout="NHD",
                         output_dtype=torch.float16)
        if isinstance(ref_b, tuple):
            ref_b = ref_b[0]
        diffs_b = 0
        for _ in range(reps - 1):
            out_b = attn_fwd(q8_0, k8_0, v, qs_0, ks_0, tensor_layout="NHD",
                             output_dtype=torch.float16)
            if isinstance(out_b, tuple):
                out_b = out_b[0]
            if not torch.equal(out_b, ref_b):
                diffs_b += 1
    print(f"B attention kernel: {diffs_b}/{reps - 1} 次输出与首次不同", flush=True)

    print("\n结论:",
          "竞态在量化 kernel" if diffs_c > 0 and diffs_b == 0 else
          "竞态在 attention kernel" if diffs_b > 0 else
          "两者都稳定 (问题在交互/输入分配)" if diffs_a == 0 else
          "单层稳定但管线不稳 (输入分配/交互)")


if __name__ == "__main__":
    main()
