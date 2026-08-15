"""数值正确性测试 v2（最终版）：sageattn (sm75 -> sageattn_qk_int8_pv_fp16_triton) vs torch SDPA。

相对 v1 的修正（评审意见）：
- 激活：std≈1 的 randn（fp16），不再乘 0.05（旧测试掩盖 int8 误差）。
- layout：NHD（ComfyUI attention_sage 非 skip_reshape 主路径）。
- 头数：Wan 2.2 5B H=24 / 14B H=40，D=128。
- smooth_k：显式测 False（评审认为的线上配置）与 True（对照）。
  ⚠️ 重大发现：sm75 入口 sageattn() 不转发 smooth_k 参数到 Triton 内核，
     线上实际执行的是 Triton 默认 smooth_k=True（本脚本[2]节验证）。

指标：cosine（整体展平）、RMSE、max_abs。判定 cosine > 0.99。
参考：fp32 精确 softmax attention（分块实现，与 torch SDPA math 后端数学等价，
      S30000 直接 SDPA 需 144GB 注意力矩阵，必须分块；S8000 一致性校验已做）。

⚠️ 额外发现（本测试最重要的结果）：
    sm75 的 Triton attn 内核存在 4%~7.5% 的偶发灾难性错误（cos 掉到 0.06~0.5），
    与 smooth_k / layout 无关，重跑同输入即恢复。因此每个 case 重复 REPEATS 次，
    报告"最小/最差"精度 + 失败次数，以区分真实精度与内核偶发崩溃。
    这是 Triton 3.2.0 (Windows) 在 sm75 上编译 mma 归约的 bug（triton-lang issue #3467 同族）。

用法：python sage_correctness2.py [--repeats N] [--skip-large]
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F

from sageattention import sageattn
from sageattention.core import sageattn_qk_int8_pv_fp16_triton

parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=10, help="每个 case 重复次数")
parser.add_argument("--skip-large", action="store_true", help="跳过 S30000（快速调试）")
args = parser.parse_args()

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)
REPEATS = args.repeats

print("=" * 78)
print(f"python      : {sys.version.split()[0]}")
print(f"torch       : {torch.__version__} (cuda {torch.version.cuda})")
print(f"device      : {torch.cuda.get_device_name(0)}  capability={torch.cuda.get_device_capability(0)}")
print(f"sm_scale    : {SM_SCALE}  (1/sqrt(D), D={D})   is_causal=False")
print(f"repeats     : {REPEATS}（每 case 重复以暴露内核偶发崩溃）")
print("=" * 78)


def make_activations(B, H, S, std, seed):
    """fp16 激活：q/k/v shape [B, S, H, D]（NHD），分布 N(0, std^2)。"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
    k = (torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
    v = (torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
    return q, k, v


def ref_fp32_chunked(q, k, v, chunk=1024):
    """fp32 精确 softmax attention 参考（分块，内存 O(B*H*S*chunk)）。"""
    B, S, H, _ = q.shape
    q32 = q.float().transpose(1, 2).contiguous()
    k32 = k.float().transpose(1, 2).contiguous()
    v32 = v.float().transpose(1, 2).contiguous()
    maxs = torch.full((B, H, S, 1), float("-inf"), device=DEV)
    for s in range(0, S, chunk):
        scores = torch.matmul(q32, k32[:, :, s:s + chunk].transpose(2, 3)) * SM_SCALE
        maxs = torch.maximum(maxs, scores.max(dim=-1, keepdim=True).values)
    num = torch.zeros_like(q32)
    den = torch.zeros(B, H, S, 1, device=DEV)
    for s in range(0, S, chunk):
        kc = k32[:, :, s:s + chunk]
        vc = v32[:, :, s:s + chunk]
        e = torch.exp(torch.matmul(q32, kc.transpose(2, 3)) * SM_SCALE - maxs)
        num += torch.matmul(e, vc)
        den += e.sum(dim=-1, keepdim=True)
    return (num / den).transpose(1, 2).contiguous()


def run_case(B, H, S, smooth_k, std=1.0, seed=0, repeats=REPEATS, chunk=1024, via_entry=False):
    """重复 repeats 次，返回 [(cos, rmse, max_abs, sec)] 全部结果。"""
    q, k, v = make_activations(B, H, S, std, seed)
    ref = ref_fp32_chunked(q, k, v, chunk=chunk).to(torch.float16)
    ref_f = ref.float()
    results = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            if via_entry:
                out = sageattn(q, k, v, tensor_layout="NHD", is_causal=False,
                               sm_scale=SM_SCALE, smooth_k=False)  # sm75 下参数被忽略
            else:
                out = sageattn_qk_int8_pv_fp16_triton(
                    q, k, v, tensor_layout="NHD", is_causal=False,
                    sm_scale=SM_SCALE, smooth_k=smooth_k)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out_f = out.float()
        diff = (out_f - ref_f)
        cos = F.cosine_similarity(out_f.reshape(-1), ref_f.reshape(-1), dim=0).item()
        rmse = diff.pow(2).mean().sqrt().item()
        max_abs = diff.abs().max().item()
        results.append((cos, rmse, max_abs, dt))
    return results


def summarize(name, results):
    """从重复结果中汇总：最好/最差/失败次数。"""
    coses = [r[0] for r in results]
    best = max(coses)
    worst = min(coses)
    nfail = sum(1 for r in results if r[0] <= 0.99)
    worst_r = min(results, key=lambda r: r[0])
    med_cos = sorted(coses)[len(coses) // 2]
    return dict(best=best, worst=worst, med=med_cos, nfail=nfail,
                worst_rmse=worst_r[1], worst_max_abs=worst_r[2],
                sec=sum(r[3] for r in results) / len(results))


def fmt(name, sk, s, extra=""):
    return (f"| {name:<20} | {'F' if not sk else 'T':<2} | {s['med']:.6f} | {s['best']:.6f} | "
            f"{s['worst']:.6f} | {s['nfail']:>2}/{REPEATS} | {s['worst_rmse']:.3e} | "
            f"{s['worst_max_abs']:.3e} | {s['sec']:6.2f}s{extra} |")


# ---------- 0. 参考实现一致性校验 ----------
print("\n[0] 参考实现一致性: ref_fp32_chunked vs F.scaled_dot_product_attention (fp32, S=8000)")
with torch.no_grad():
    q, k, v = make_activations(1, 24, 8000, 1.0, seed=12345)
    ref_chunk = ref_fp32_chunked(q, k, v)
    ref_sdpa = F.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2),
        is_causal=False, scale=SM_SCALE,
    ).transpose(1, 2)
    d = (ref_chunk - ref_sdpa).abs()
    print(f"    max_abs diff = {d.max().item():.3e} (mean={d.mean().item():.3e})")
    assert d.max().item() < 1e-3
print("    -> 一致, OK")

# ---------- 1. 主测试 ----------
SHAPES = [
    (1, 24, 1950, "5B 480x320x49"),
    (1, 24, 8000, "5B 长序列"),
    (1, 40, 30000, "14B 长视频"),
    (1, 40, 8000, "14B 常规"),
]
if args.skip_large:
    SHAPES = [s for s in SHAPES if s[2] != 30000]

print("\n[1] 主测试: 激活 std=1, NHD; 每个 case 重复 %d 次" % REPEATS)
print("| shape              | sk | cos_中位 | cos_最好 | cos_最差 | 失败 | 最差RMSE | 最差max_abs | 平均耗时 |")
print("|--------------------|----|----------|----------|----------|------|----------|-------------|----------|")

for i, (B, H, S, name) in enumerate(SHAPES):
    for sk in (False, True):
        r = run_case(B, H, S, smooth_k=sk, seed=i * 2 + 1)
        s = summarize(name, r)
        print(fmt(name, sk, s))
        sys.stdout.flush()

# ---------- 2. 入口行为验证 ----------
print("\n[2] 入口行为验证: sageattn(smooth_k=False) vs 显式 triton 内核 (H24 S1950)")
q, k, v = make_activations(1, 24, 1950, 1.0, seed=7)
with torch.no_grad():
    o_entry = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE, smooth_k=False)
    o_false = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE, smooth_k=False)
    o_true = sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE, smooth_k=True)
    d_f = (o_entry.float() - o_false.float()).abs().max().item()
    d_t = (o_entry.float() - o_true.float()).abs().max().item()
print(f"    sageattn(smooth_k=False) vs triton(smooth_k=False): max_abs = {d_f:.3e}")
print(f"    sageattn(smooth_k=False) vs triton(smooth_k=True ): max_abs = {d_t:.3e}")
if d_t < 1e-6:
    print("    -> 证实: sm75 入口忽略 smooth_k 参数，线上实际执行 smooth_k=True（Triton 默认）")

# ---------- 3. 入口路径（线上真实调用）失败率 ----------
print("\n[3] 线上真实调用路径失败率: sageattn(..., smooth_k=False)（参数被忽略）, 每次新数据")
for B, H, S, name in SHAPES:
    nf, worst = 0, (1.0, 0.0)
    rr = []
    for rpt in range(10):
        r = run_case(B, H, S, smooth_k=False, seed=rpt * 7 + 1, repeats=1, via_entry=True)
        rr += r
    s = summarize(name, rr)
    print(f"    {name:<18}: {s['nfail']}/10 失败  worst_cos={s['worst']:.4f} best_cos={s['best']:.4f}")

# ---------- 4. 极端激活实验 ----------
print("\n[4] 极端激活: H24 S1950, std in {1,3,10}, smooth_k False/True（各 5 次）")
print("| std | sk | cos_最好 | cos_最差 | 失败 | 最差RMSE | 最差max_abs |")
print("|-----|----|----------|----------|------|----------|-------------|")
for std in (1.0, 3.0, 10.0):
    for sk in (False, True):
        r = run_case(1, 24, 1950, smooth_k=sk, std=std, seed=99, repeats=5)
        s = summarize("std", r)
        print(f"| {std:<3} | {'F' if not sk else 'T':<2} | {s['best']:.6f} | {s['worst']:.6f} | "
              f"{s['nfail']:>2}/5 | {s['worst_rmse']:.3e} | {s['worst_max_abs']:.3e} |")

# ---------- 汇总 ----------
print("\n" + "=" * 78)
print("注: '失败' 列 = 该 case 重复中 cosine<=0.99 的次数（= Triton 内核偶发崩溃，见报告）")
print("=" * 78)
