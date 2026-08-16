# SageAttention on RTX 2080 Ti (sm_75 / Turing)

让 SageAttention 在 RTX 2080 Ti（sm_75）上**正确、确定、有真实加速**地运行。
包含：预编译 wheel、Triton 内核竞态修复补丁、Windows 构建修复、完整的数值验证工具链。

**English summary**: This repo makes SageAttention work correctly on NVIDIA Turing (sm_75, e.g. RTX 2080 Ti) GPUs on Windows + torch 2.11/2.12 + CUDA 13. The stock Triton path races on sm75 (num_warps=8 cross-warp reduction miscompile, ~4% silent corruption); we root-caused it and provide (a) a one-line Triton workaround (`num_warps=4`, correct but slower) and (b) a prebuilt, validated sm75 CUDA kernel wheel (~2x over SDPA at long sequence lengths). All claims are backed by repeatable test scripts in `scripts/`.

---

## 背景

| 路径 | 在 sm_75 上的状态 |
|---|---|
| 官方 SageAttention CUDA kernel | 锁死 sm80+，装了静默回退（零加速刷错误日志） |
| 官方/woct0rdho Triton 路径 | `num_warps=8` 时跨 warp 归约在 sm75 上误编译 → **~4% 偶发静默输出错乱**（triton 3.2 / 3.3.7.1-sm75 改版均复现） |
| xformers 0.0.35 | wheel 支持 sm75 但内核数值损坏，且装上即静默劫持 ComfyUI 默认注意力 |
| **本仓库：sm75 CUDA kernel（自编译）** | **0/580 数值验证通过，PSNR=inf 确定性，1.7~2.0x 加速** |

## 性能（2080 Ti 22GB，fp16，head_dim=128，对 torch SDPA mem-efficient）

| 形状 | CUDA kernel | SDPA | 加速比 |
|---|---|---|---|
| B1 H24 S1950 | 1.09ms | 1.89ms | 1.73x |
| B1 H24 S8000 | 15.64ms | 29.80ms | 1.91x |
| B1 H40 S30000 | 372.2ms | 728.7ms | 1.96x |

## 快速开始（ComfyUI 用户）

要求：Windows、Python 3.12、torch 2.11.0+cu130（或其他 cu13 构建）、RTX 2080 Ti。

```bash
# 1. 安装预编译 wheel（仅含 sm_75 + 本机构建环境对应的 CUDA 内核）
pip install wheel/sageattention-2.1.2-cp312-cp312-win_amd64.whl

# 2. 安装 triton（torch.compile 等可选功能需要；sage CUDA 路径不依赖 triton）
#    见 docs/ 报告中的 triton-windows 说明

# 3. ComfyUI 启动加参数
python main.py --use-sage-attention
```

验证安装：`python scripts/sage_cuda_verify.py`（应输出 `0/580` + `VERDICT: PASS`）。

## 备选：只修 Triton 路径（不编译任何东西）

如果不想编译/装 wheel，只想要原版 SageAttention 的 Triton 内核在 sm75 上**不随机出错**：

```bash
pip install "triton-windows==3.2.0" sageattention   # 见 docs 报告 §4 的版本约束
git apply patches/triton-warps4-sm75.patch           # 在 site-packages/sageattention 目录上应用
```

该补丁把 `_attn_fwd` 的 `num_warps` 从 8 改为 4，绕开 sm75 上 8-warp 跨 warp 归约的误编译。
正确性 0/1150 通过，但长序列加速比只剩 ~1.0x（短序列 1.86x）——要速度请用上面的 CUDA wheel。

## 从源码构建（Windows）

无需 CUDA 安装器——用 pip 包组装完整 cu13 工具链（可完全删除）：

```bash
pip download nvidia-cuda-nvcc==13.0.88 nvidia-cuda-runtime==13.0.96 nvidia-cuda-crt==13.0.88 \
             nvidia-cuda-cccl==13.0.85 nvidia-nvvm==13.0.88 \
             nvidia-cublas==13.1.0.3 nvidia-cusparse==12.6.3.3 nvidia-cusolver==12.0.4.66 \
             nvidia-curand==10.4.0.35 nvidia-cufft==12.0.0.61 --no-deps -d wheels
# 解包到 cuda13_home/（nvidia/cu13/{bin,include,lib,nvvm} 结构），设置 CUDA_HOME 指向它
# 需要 VS2022 Build Tools (MSVC 14.4x)
git clone https://github.com/1506086927/SageAttention2_Optimized_Test turing_sage
cd turing_sage
git apply ../patches/windows-msvc-build.patch   # MSVC flags + README 编码修复
# torch 头补丁: torch/include/torch/csrc/dynamo/compiled_autograd.h 里
#   `} else if constexpr (::std::is_same_v<T, ::std::string>) {` 两行按本仓库 README/文档注释掉 (C2872 变通)
set TORCH_CUDA_ARCH_LIST=7.5 && python setup.py bdist_wheel
```

## 验证方法（本仓库所有结论都可复测）

- `scripts/sage_cuda_verify.py` — CUDA 内核：5 种形状 × 580 次随机输入 vs fp32 参考（cosine/RMSE/max_abs）+ 速度基准
- `scripts/sage_race_grid.py` / `sage_isolate_race.py` / `sage_guard_test.py` — 竞态定位链（网格扫描 / 量化-注意力分离 / 哨兵护栏）
- `scripts/sage_fix_verify2.py` — warps=4 补丁的 1150 次零失败验证
- 完整过程与数据：`docs/SageAttention-2080Ti-方案报告.md`

关键结论的判定标准：同输入重复调用必须逐字节一致（SDPA 在此卡上 PSNR=inf 完全确定），随机输入 cosine>0.99。

## 局限

- 仅验证 sm_75 / 2080 Ti / torch 2.11.0+cu130 / ComfyUI 0.33；其他环境请重跑验证脚本
- int8 量化在扩散采样轨迹上有固有漂移（本卡 5B/cfg=5 工况下对 SDPA 约 22dB PSNR，14B/cfg=1 约 30dB+）；不是损坏，但同 seed 输出会与 SDPA 不同
- Triton 补丁只修正确性不修速度；长序列加速必须用 CUDA wheel
- `_sm75_short_sdpa_v2`（<1024 短序列内核）随包构建，短序列走它/SDPA 差异不大

## 相关项目

- [sol-attn-sm75](https://github.com/WuP1ao0/sol-attn-sm75) — Sol-Attn 在 sm_75 的可靠纯 torch 实现（姊妹项目；官方 Triton 内核在 Turing 上平台级不可靠的根因分析与解决全程见其中交接文档）

## 致谢与来源

- [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention)（原版，Apache 2.0）
- [Ph0rk0z/SageAttention2](https://github.com/Ph0rk0z/SageAttention2) / [1506086927/SageAttention2_Optimized_Test](https://github.com/1506086927/SageAttention2_Optimized_Test)（Turing 移植，本仓库 wheel 的源码）
- [woct0rdho/SageAttention](https://github.com/woct0rdho/SageAttention) 与 [triton-windows](https://github.com/woct0rdho/triton-windows)（Windows 生态与 sm75 讨论）
- [TMmachine 的 triton 3.7.1-sm_75 改版](https://huggingface.co/TMmachine/triton_windows-3.7.1-cp312-cp312-win_amd64-sm_75)（恢复 Turing 的 triton 构建）

License: Apache 2.0（随上游）。
