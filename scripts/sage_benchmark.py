"""内核级速度对比：sageattn (sm75 triton) vs torch SDPA。

Wan 视频模型典型 attention shape（fp16, HND），各 warmup 后测 20 次取平均。
SDPA 用默认后端（sm75 下即 mem-efficient / math），与 ComfyUI 基线一致。
"""
import torch
import torch.nn.functional as F
from sageattention import sageattn

torch.manual_seed(0)
dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

SHAPES = [
    (1, 12, 12, 3000, 128, False),
    (1, 12, 12, 8000, 128, False),
    (2, 40, 40, 3000, 128, False),
    (1, 40, 40, 8000, 128, False),
    (1, 40, 40, 30000, 128, False),
    (1, 40, 40, 30000, 128, True),
    (1, 40, 10, 8000, 128, False),
]

N_ITER = 20


def timeit(fn, *args):
    fn(*args)  # warmup
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(N_ITER):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / N_ITER  # ms


print(f"{'B':>2} {'H':>3} {'HKV':>4} {'S':>6} {'D':>3} {'causal':>6} | {'sage(ms)':>10} {'sdpa(ms)':>10} {'speedup':>8}")
for (B, H, HKV, S, D, causal) in SHAPES:
    q = torch.randn(B, H, S, D, device=dev, dtype=torch.float16) * 0.05
    k = torch.randn(B, HKV, S, D, device=dev, dtype=torch.float16) * 0.05
    v = torch.randn(B, HKV, S, D, device=dev, dtype=torch.float16) * 0.05

    rep = H // HKV
    k_r = k.repeat_interleave(rep, dim=1)
    v_r = v.repeat_interleave(rep, dim=1)

    def run_sage():
        return sageattn(q, k, v, tensor_layout="HND", is_causal=causal)

    def run_sdpa():
        return F.scaled_dot_product_attention(q, k_r, v_r, is_causal=causal)

    t_sage = timeit(run_sage)
    t_sdpa = timeit(run_sdpa)
    print(f"{B:>2} {H:>3} {HKV:>4} {S:>6} {D:>3} {str(causal):>6} | {t_sage:>10.3f} {t_sdpa:>10.3f} {t_sdpa/t_sage:>7.2f}x")
