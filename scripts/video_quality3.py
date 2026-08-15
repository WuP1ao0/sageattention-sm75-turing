"""修复版 sage 视频画质对照: PSNR + 逐帧最差 + 黑帧检查。

对比对:
  sdpa_r1 vs sdpa_r2   (非确定性基线, 应 inf)
  sdpa_r1 vs fix_r1/r2/r3  (修复后 sage 与 SDPA 的差距)
  fix_r1 vs fix_r2     (修复后 sage 的运行间一致性, 应接近 inf)
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import av
import numpy as np

DIR = r"D:/ComfyUI/output"


def decode(path):
    frames = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    return frames


def psnr(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = np.mean(d * d)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def pair(fa, fb, label):
    n = min(len(fa), len(fb))
    ps = [psnr(fa[i], fb[i]) for i in range(n)]
    finite = [p for p in ps if np.isfinite(p)]
    mean_p = float("inf") if len(finite) < n else (sum(finite) / len(finite))
    worst_i = int(np.argmin(ps))
    black = sum(1 for f in fb[:n] if f.mean() < 10)
    print(f"{label}: mean_psnr={mean_p if mean_p==float('inf') else round(mean_p,2)} dB  "
          f"worst={ps[worst_i] if ps[worst_i]==float('inf') else round(ps[worst_i],2)} dB (帧{worst_i})  "
          f"黑帧={black}")


base = decode(f"{DIR}/bench2/sdpa_r1_00001_.mp4")
sdpa2 = decode(f"{DIR}/bench2/sdpa_r2_00001_.mp4")
pair(base, sdpa2, "sdpa_r1 vs sdpa_r2 (基线)")
fixes = [decode(f"{DIR}/bench3/sage_fix_r{i}_00001_.mp4") for i in (1, 2, 3)]
for i, fx in enumerate(fixes, 1):
    pair(base, fx, f"sdpa_r1 vs sage_fix_r{i}")
pair(fixes[0], fixes[1], "sage_fix_r1 vs sage_fix_r2 (一致性)")
