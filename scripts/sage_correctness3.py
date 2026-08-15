"""第0步独立复核: sm75 sageattn() 入口偶发失败率 (H24 D128 S1950, NHD, fp16, std=1)。

Mode:
  sweep       sageattn() 入口 200 次, 每次新随机数据 (线上路径)
  lineinfo    同 sweep 但 100 次, 需在 TRITON_DISABLE_LINE_INFO=1 环境下运行 (编译 knob 缓解测试)
  stages2     完整管线 (per_block_int8_triton + attn_fwd) 但 num_stages=2, 100 次
  stages3     同上 num_stages=3

每个失败输出额外记录: 是否含 NaN、输出 max_abs、输出 min——用于评估 wrapper 重试方案的
检测可行性 (缓解项 b)。

判定: cosine <= 0.99 即失败。
"""
import inspect
import sys
import time

import torch
import torch.nn.functional as F

from sageattention import sageattn
from sageattention.core import sageattn_qk_int8_pv_fp16_triton

DEV = torch.device("cuda")
D = 128
SM_SCALE = 1.0 / (D ** 0.5)
B, H, S = 1, 24, 1950


def make_activations(std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple((torch.randn(B, S, H, D, generator=g, device=DEV) * std).to(torch.float16)
                 for _ in range(3))


def ref_fp32(q, k, v):
    """fp32 精确 softmax attention (S1950 全量 matmul 足够, 无需分块)。"""
    q32 = q.float().transpose(1, 2).contiguous()
    k32 = k.float().transpose(1, 2).contiguous()
    v32 = v.float().transpose(1, 2).contiguous()
    sc = torch.matmul(q32, k32.transpose(2, 3)) * SM_SCALE
    mx = sc.max(dim=-1, keepdim=True).values
    e = torch.exp(sc - mx)
    num = torch.matmul(e, v32)
    return (num / e.sum(dim=-1, keepdim=True)).transpose(1, 2).contiguous().float()


def make_patched_attn(num_stages, num_warps):
    """复制 sageattention triton 模块的 forward(), 覆盖 num_stages/num_warps 后 exec。

    返回新函数, 通过 monkeypatch sageattention.core.attn_false 使完整管线使用该配置。
    """
    import sageattention.triton.attn_qk_int8_per_block as M
    src = inspect.getsource(M.forward)
    src = src.replace("num_stages=3 if head_dim == 64 else 4", f"num_stages={num_stages}")
    src = src.replace("num_warps=4 if head_dim == 64 else 8", f"num_warps={num_warps}")
    ns = {}
    exec(src, {k: v for k, v in vars(M).items()}, ns)
    return ns["forward"]


def check_failure(out, ref):
    """返回 (cos, max_abs_err, has_nan, out_max, out_min)。"""
    of = out.float()
    diff = (of - ref)
    cos = F.cosine_similarity(of.reshape(-1), ref.reshape(-1), dim=0).item()
    ma = diff.abs().max().item()
    has_nan = bool(torch.isnan(out).any().item())
    return cos, ma, has_nan, of.abs().max().item(), of.min().item()


def sweep(reps, label, fn):
    """fn(seed) -> out tensor (入口或完整管线)。统计失败率 + 失败细节。"""
    nf = 0
    worst = (1.0, 0.0)
    fail_details = []
    out_maxes = []          # 全部 run 的输出 max_abs (评估超幅阈值可行性)
    t_kernel = []
    for i in range(reps):
        seed = i * 7 + 1
        q, k, v = make_activations(1.0, seed)
        ref = ref_fp32(q, k, v)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = fn(q, k, v)
        torch.cuda.synchronize()
        t_kernel.append(time.perf_counter() - t0)
        cos, ma, has_nan, omax, omin = check_failure(out, ref)
        out_maxes.append(omax)
        if cos <= 0.99:
            nf += 1
            if cos < worst[0]:
                worst = (cos, ma)
            fail_details.append((i, seed, cos, ma, has_nan, omax, omin))
            print(f"    FAIL run{i:03d} seed{seed}: cos={cos:.4f} max_abs={ma:.2e} "
                  f"nan={has_nan} out_max={omax:.2f} out_min={omin:.2f}", flush=True)
    ok_max = max(om for i, om in enumerate(out_maxes)
                 if i not in [d[0] for d in fail_details])
    # 超幅检测: 阈值 = 2x 成功 run 的最大 |o|; 统计失败中被该阈值捕获的比例
    thr = 2.0 * ok_max if ok_max > 0 else 1e9
    caught = sum(1 for d in fail_details if d[5] > thr)
    nan_cnt = sum(1 for d in fail_details if d[4])
    print(f"  [{label}] {nf}/{reps} 失败 ({nf / reps * 100:.1f}%), "
          f"worst_cos={worst[0]:.4f} worst_max_abs={worst[1]:.2e}")
    print(f"      成功run最大|o|={ok_max:.3f}  超幅阈值(2x)={thr:.3f}  "
          f"失败中被超幅检测捕获={caught}/{nf}  失败含NaN={nan_cnt}/{nf}  "
          f"平均内核耗时={sum(t_kernel) / len(t_kernel) * 1e3:.1f}ms")
    return nf, fail_details


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else (200 if mode == "sweep" else 100)
    print(f"=== mode={mode} reps={reps}  ({B}x{S}x{H} D={D} std=1 NHD fp16) "
          f"TRITON_DISABLE_LINE_INFO={__import__('os').environ.get('TRITON_DISABLE_LINE_INFO')} ===",
          flush=True)

    if mode in ("sweep", "lineinfo"):
        # 预热一次 (triton JIT 编译); lineinfo 模式靠进程环境变量 TRITON_DISABLE_LINE_INFO
        q, k, v = make_activations(1.0, 0)
        with torch.no_grad():
            sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
        sweep(reps, "sageattn入口" if mode == "sweep" else "sageattn入口(lineinfo)",
              lambda q, k, v: sageattn(
                  q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE))
    elif mode in ("stages2", "stages3", "warps4"):
        ns = {"stages2": (2, 8), "stages3": (3, 8), "warps4": (4, 4)}[mode]
        patched = make_patched_attn(*ns)
        import sageattention.core as C
        C.attn_false = patched
        # 预热
        q, k, v = make_activations(1.0, 0)
        with torch.no_grad():
            sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout="NHD",
                                            is_causal=False, sm_scale=SM_SCALE)
        sweep(reps, f"完整管线 num_stages={ns[0]} num_warps={ns[1]}",
              lambda q, k, v: sageattn_qk_int8_pv_fp16_triton(
                  q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE))
    elif mode == "retry":
        """wrapper 重试可行性: 同输入失败后重试是否恢复 (核心前提验证)。

        方案: 对 500 个新输入, 跑 sageattn; 若输出超幅 (|o| > 阈值), 判定失败,
        同输入重试最多 5 次, 统计恢复率与重试成本。阈值 = 2x 预热期成功 run 最大 |o|。
        """
        import os
        q, k, v = make_activations(1.0, 0)
        with torch.no_grad():
            sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
        # 预热期建立阈值: 20 个成功 run
        ok_max = 0.0
        for i in range(20):
            q, k, v = make_activations(1.0, i * 3 + 1)
            with torch.no_grad():
                out = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
            ok_max = max(ok_max, out.float().abs().max().item())
        thr = 2.0 * ok_max
        print(f"    阈值=2x{ok_max:.3f}={thr:.3f}", flush=True)
        nfail = 0
        recover_ok = 0
        missed = 0          # 检测漏掉的失败 (cos<0.99 但 |o|<=thr)
        det_false_pos = 0   # 误报 (|o|>thr 但 cos>=0.99)
        retry_costs = []
        for i in range(reps):
            seed = i * 7 + 1
            q, k, v = make_activations(1.0, seed)
            ref = ref_fp32(q, k, v)
            with torch.no_grad():
                out = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
            omax = out.float().abs().max().item()
            cos0, ma0, _, _, _ = check_failure(out, ref)
            if omax > thr:
                # 判定失败 -> 同输入重试
                nfail += 1
                recovered = False
                t0 = time.perf_counter()
                for _ in range(5):
                    with torch.no_grad():
                        out2 = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=SM_SCALE)
                    c, _, _, om2, _ = check_failure(out2, ref)
                    if om2 <= thr:
                        recovered = True
                        break
                retry_costs.append(time.perf_counter() - t0)
                if recovered:
                    recover_ok += 1
                else:
                    print(f"    未恢复 run{i} seed{seed}", flush=True)
            else:
                if cos0 <= 0.99:
                    missed += 1
                    print(f"    漏检 run{i} seed{seed}: cos={cos0:.4f} |o|={omax:.3f}", flush=True)
                if cos0 >= 0.999 and omax > thr * 0.9999:
                    det_false_pos += 1  # 不可能发生, 留作统计
        print(f"  [retry] 触发重试 {nfail}/{reps}, 重试后恢复 {recover_ok}/{nfail}, "
              f"漏检失败 {missed}, 平均重试成本 {sum(retry_costs) / max(1, len(retry_costs)) * 1e3:.1f}ms")


if __name__ == "__main__":
    main()
