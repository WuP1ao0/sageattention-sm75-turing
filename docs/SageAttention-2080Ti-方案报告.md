# RTX 2080 Ti (sm_75) 注意力加速方案：调研、验证与最终结论（修订版）

> 本文是 `SageAttention-2080Ti-方案报告.md` 的修订版，已按评审意见重做全部关键实验。
> 修订要点：纠正"SageAttention 2"措辞（实际启用的是 SageAttention-1 级 Triton 内核）；
> 正确性测试对齐线上参数；端到端改为多次运行、采样时间单列；补画质 PSNR/SSIM 对照；
> 补 xformers 与 cu130+kitchen 对照实验。

## 1. 任务与约束

- **硬件**：RTX 2080 Ti 22GB（魔改版），Turing 架构，sm_75
- **环境**：Windows 11，ComfyUI 0.33.0（D:\ComfyUI），Python 3.12.10
- **目标**：评估并为该卡启用注意力加速方案
- **约束**：不降级 torch（ComfyUI 0.33 要求 ≥2.7）；不改 ComfyUI 源码；环境变更必须可回滚

## 2. 社区方案对照（含评审补充项）

| 方案 | 结论 | 依据 |
|---|---|---|
| 官方 SageAttention CUDA kernel | 不可用 | 锁死 sm80+；sm75 无分派分支，装上静默回退 |
| Ph0rk0z Turing CUDA 移植 | 不可用 | woct0rdho 实测数值错误（rtol>1） |
| woct0rdho Windows fork + triton 3.2 | 可跑通，但**可靠性不达标**（见 §5.4） | 本方案实测 |
| **xformers 0.0.35**（评审补充） | **不可用，且危险** | wheel 明确支持 sm75，但 cutlassF-pt 内核在 Turing 上数值损坏（输出幅值 ~7 倍于正确值，max\|d\|≈2.5~3.1）；且 ComfyUI 0.33 无 opt-in 开关，装上即静默劫持默认注意力。已卸载 |
| **torch 2.11+cu130 / comfy-kitchen CUDA**（评审补充） | **可用且显著提速，已采纳** | 见 §7 |
| 降级 torch 2.6（社区主流） | 不采纳 | 破坏 ComfyUI 0.33 环境 |
| comfy-kitchen int8_attention / sol-attn | 不可用 | 前者无 triton 后端，后者仅 sm89+ |

## 3. sm_75 实际启用的内核（措辞修正）

woct0rdho sageattention 2.2.0 的 wheel 在 sm_75 上分派到 `sageattn_qk_int8_pv_fp16_triton`——即官方标注的 **SageAttention-1 级 Triton 内核**（QK int8 + PV fp16），不是 2/2++ 的 fp8 PV、两级累加、per-warp 量化。本文所有 "sage" 均指该 Triton 路径。

另一实测发现：sm_75 分派分支不转发 `smooth_k`，ComfyUI 写死的 `smooth_k=False` 实际不生效，内核始终按 Triton 默认 `smooth_k=True` 执行（实测两者输出 diff=0）。

## 4. 安装与复现

最终环境（venv 内变更，均已实测）：

```
torch==2.11.0+cu130  torchvision==0.26.0+cu130  torchaudio==2.11.0+cu130   # 见 §7
triton-windows==3.7.1 (sm_75 改版)   # TMmachine 重建版，恢复 Turing 支持；torch 2.11 的原配版本
sageattention==2.2.0+cu130...post6   # 已安装但**未启用**（启动脚本不加 flag，原因见 §5.4/§7）
nvidia-cuda-runtime-cu12==12.8.90  # 提供 cuda.h（triton JIT 需要）
nvidia-cuda-nvcc-cu12==12.8.93     # 提供 ptxas.exe
```

**Triton JIT 工具链关键步骤**（社区方案普遍缺失的一环）：
本机无 CUDA Toolkit 时，triton 编译需要 `cuda.h`、`ptxas.exe`、`cuda.lib` 三样。前两样由上面两个 nvidia pip 包提供；`cuda.lib` 需从 woct0rdho 的 `cuda_12.8_lib.zip` 解压到 venv 的 `Lib\site-packages\nvidia\cuda_runtime\lib\x64\`。验证方法：运行 `triton_smoke.py`（vector add），能看到 `Compiling entry function ... for 'sm_75'` 且输出全对即工具链就绪。

PEP 440 踩坑：pip 换 CUDA 变体时必须写全 `==2.11.0+cu130` 并加 `--force-reinstall`，否则本地版本段会被匹配成 "already satisfied" 空跑。两套 wheel 已缓存于 `_dl/` 目录，回滚/切换均可离线完成。

启动脚本：`D:\ComfyUI\启动ComfyUI.bat` = `venv\Scripts\python.exe main.py --auto-launch`（**不含** `--use-sage-attention`，原因见 §5.4）。

## 5. 验证（重做后）

### 5.1 内核正确性（已对齐线上参数）

与评审要求的差异全部修正：`smooth_k` 双线对照、NHD 布局、std≈1 激活（不再缩放）、补 H24/D128、指标改 cosine/RMSE/max_abs、fp32 参考。

正常激活（std=1）下 cosine 全部 ≈0.9999，RMSE ≤5e-4；极端激活（std=10）cosine 仍 >0.99。smooth_k True/False 差异不显著（S30000 时 True 的 max_abs 小 22 倍，长序列更稳）。

### 5.2 内核速度（Triton 路径 vs SDPA mem-efficient）

1.8~2.4x（S=30000 causal 最高 2.38x）。该结果复核有效，但与最终决策无关——见 5.4。

### 5.3 端到端（多次运行，采样时间单列）

5B fp16 t2v（480×320×49，8 步，seed=42，每次独立冷启动）：

| 配置 | 采样 8/8 步 | 总耗时 |
|---|---|---|
| SDPA ×3 | 15.3±5s | 80.7±5.4s |
| sage ×3 | 13.7±2s | 76.9±2.2s |

sage 采样快 ~10-15%、总耗时快 ~5%，全程 0 次静默回退。
14B i2v（480×640×81，fp8 双专家+lightx2v）：两者计时受权重交换噪声主导，差异不可辨。

### 5.4 可靠性（决定性发现，sage 否决依据）

1. **偶发灾难性内核错误**：sm_75 Triton 内核两轮独立测试确认 **4% 单次调用失败率**（200 次基线 8/200；S30000 达 20%），失败时输出错乱（cos 掉到 0.06~0.6）、同输入重跑即恢复、**不抛异常**——ComfyUI 的 try/except 回退拦截不到。疑似 triton #3467 同族的 Turing MMA 编译器 bug；`num_stages` 等编译 knob 无法消除。
2. **画质证据链**：SDPA 三次运行逐字节一致（PSNR=inf，fp16 无非确定性）；sage 三个 run 对 SDPA 的 PSNR 在 14.9~21.2dB 间大幅波动——**sage 自身的 run-to-run 方差比它与 SDPA 的差距还大**，证明主因是偶发内核损坏而非 int8 量化。最差帧 43.8% 像素偏差 >20/255（帧 32，结构损坏经 VAE 解码扩散）。每帧数千次 attention 调用 × 4% 失败率 → 每段视频几乎必命中。
3. **有效但未采纳的缓解**：超幅检测（\|o\|>2×正常 max）可 39/39 捕获损坏、同输入重试 9/9 恢复、平均重试成本 ~7%。可行但需按真实激活分布标定阈值并给所有调用点包 wrapper，工程成本与残余风险不抵 ~10% 的收益。

**结论：这张卡上 sage 应关，启动脚本已回退为 SDPA。**

## 6. 画质验证方法学（评审 §5 的落实）

- 逐帧 PSNR/SSIM（PyAV 解码、按 pts 排序、纯 numpy 高斯窗口 SSIM）
- 黑帧检查、帧间差分一致性（sage 无异常跳变/闪烁）
- SDPA vs SDPA 对照先行，排除运行间非确定性后再下结论

## 7. 对照实验与最终采纳的配置

**cu130 + comfy-kitchen CUDA（已采纳为最终环境）**：

ComfyUI 启动日志自带警告 "20 series 需要 cu130+"；`comfy/quant_ops.py` 在 `torch.version.cuda < 13` 时禁用 kitchen 的 CUDA 后端（RoPE/RMS/AdaLN/量化线性等每个 DiT block 都走的融合核）。升 cu130 不违反"不降 torch"约束。

| 配置 | 总耗时 | 采样 |
|---|---|---|
| cu128 SDPA | 80.7±5.4s | 15.3±5s |
| **cu130 + kitchen CUDA** | **64.5~66.2s（-18~20%）** | **9~11s（-28~41%）** |

全面回归验证（cu130 下）：5B fp16 t2v ✅（66.3s）、GGUF Q5_K_M 加载 ✅（117.9s，插件正常）、14B fp8 双专家 i2v ✅（151.7s）、triton 3.2 JIT ✅、0 报错。已保留 cu130。

**xformers：不可用**（数值损坏 + 静默劫持，见 §2）。

**第三轮：cu130 + triton 3.7.1-sm75 + sage（社区"最终解"，实测否决）**：
应用户提供的社区线索（B 站评论区方案），测试了 TMmachine 重建的 `triton_windows-3.7.1` sm_75 改版 wheel（恢复了 Turing 支持，且是 torch 2.11 的原配 triton 版本）+ cu130 版 sageattention post6 wheel。结果：

- triton 3.7.1-sm75 本身**可用且有用**：JIT 冒烟满分、torch.compile/inductor 在 sm75 正常工作（优于之前的 3.2 错配），已保留为最终环境组件
- 但 sage 偶发损坏**依然复现**：S8000/smooth_k=True 组 1/10 失败（cosine 掉到 0.466、max_abs 29.5），随后进程 CUDA launch failure 崩溃——与 triton 3.2 下完全相同的失败模式
- 结论：**问题在 sm75 内核路径本身，不在编译器版本**。社区帖中"2080 Ti + sage 2 提速 4-5 倍/画质无损"的说法无法通过严格复测（那些人没有做同输入重复性校验，4% 的静默损坏肉眼单看一张图很难归因）
- sage 维持关闭；cu130 + SDPA 是最终答案

**sageattention 包现状**：cu130 版 wheel 已安装（import 正常、分派正常），仅未在启动脚本启用。若未来上游修复 sm75 内核，加 `--use-sage-attention` 并重跑 §5 全套验证即可。

## 7.5 第四轮：根因定位 + 自编译 CUDA 内核 —— sage 最终启用（2026-08-16）

### 根因定位链

1. **护栏实验**（sage_guard_test.py）：同输入重复调用仍 4% 失败、64MB 哨兵护栏无损 → 不是越界写，是内核内竞态
2. **分离实验**（sage_isolate_race.py）：量化 kernel 100% 确定，attention 主内核 97/99 不确定 → 竞态锁定在 `_attn_fwd`
3. **网格测试**（sage_race_grid.py）：num_warps ≤4 全部干净（0/49×9 组），仅 warps=8 竞态（1~2/49）；最小 int8 dot 在 8 warp 下干净 → **竞态是 8 warp 下跨 warp 归约的 sm75 codegen bug**（triton #3467 病族），`tl.debug_barrier()` 无法修复
4. `num_warps=8→4` 补丁（sage_fix_verify2.py）：**0/1150 全过**（S1950/8000/30000、极端激活、batch>1），但速度仅剩 1.0~1.86x（长序列无增益）——w8 的 2x 与竞态捆绑，不可兼得

### 自编译 sm75 CUDA 内核（最终方案）

Triton 路线到顶后，转向编译 Turing 专用 CUDA 内核 fork（1506086927/SageAttention2_Optimized_Test，Ph0rk0z 谱系，带 sm75 优化 MMA）：

- **工具链创新**：CUDA 安装器在本机静默安装失败，改用 **pip 新式 cu13 包零安装组装完整工具链**（`nvidia-cuda-nvcc/runtime/crt/cccl/nvvm==13.0.x` + 官方 cuda-toolkit 13.0.2 钉版清单的库头文件），解包到 `cuda13_home/` 即用，不污染系统
- 编译补丁：setup.py 的 GCC 风格 flags 改 MSVC（`/O2 /std:c++17 /openmp /Zc:preprocessor`）；README GBK 编码修复；torch `compiled_autograd.h` 按 fork README 注释两行（C2872 'std' 歧义，仅影响扩展编译，已备份）
- **数值验证 0/580 全过**（S1950/8000/30000、std=10 极端激活、batch>1、零 NaN）——当年 woct0rdho 报告的 qattn 数值问题已被上游修复
- **确定性**：同输入多次运行逐字节一致（PSNR=inf）
- **速度**：S1950 **1.73x**、S8000 **1.91x**、S30000 **1.96x**（vs SDPA mem-efficient）——长序列保住了 triton 路线丢失的 2x
- **ComfyUI 端到端（5B t2v ×3）**：全部成功、0 次 sage 回退、输出与 SDPA 差异稳定在 22dB（int8 固有轨迹漂移，非损坏）

### 最终环境（已生效）

`启动ComfyUI.bat` = `main.py --auto-launch --use-sage-attention`；venv 内为自编译的 sageattention 2.1.2（Turing fork），sm75 分派：短序列 → sm75_short CUDA 内核，长序列 → qattn int8 CUDA 内核。

## 7.6 第五轮：NVIDIA Sol-Attn 适配尝试（2026-08-16，结论：不可行，根因已定位）

应用户要求尝试将 NVIDIA Sol-Attn（视频注意力在线稀疏化，[ComfyUI-sol-attn](https://github.com/Saganaki22/ComfyUI-sol-attn) 封装）适配 sm_75。该插件官方最低要求 SM86 且强制 bf16。

**突破口（部分成立）**：

- bf16 dot 在 sm75 的 Triton 上无法编译（MLIR 报错），但 fp16/int8 dot 正常 → 绕过架构门 + 将 4 处硬编码 bf16 张量改为跟随输入 dtype（`preprocess.py`×3、`quant.py`×1），fp16 路径打通
- 精确模式（tau=-100）对 fp32 参考 cos=0.999999，**生产模式速度 S8192 达 4.1x（fp16）/ 4.4x（int8_qk）vs SDPA**——比 50 系官方数字还猛

**为何最终否决（与 sage 同一堵墙）**：

- 快配置下出现 1~20% 跨进程偶发灾难性块损坏（同输入进程内确定、跨进程随机，cos 掉到 0.16~0.9）
- 逐层定位：autotune 的 num_warps=8 配置是主犯（剔除后 20%→2~6%），但 w4s1/w2s1 仍有 1~6% 残余；最终确认竞态在内核的**标量化精确块压实循环**（`for _ in range(tl.sum(exact))` + `tl.min(exact_offsets)`）——标量归约用于循环控制在 Turing 上误编译，普通版与 int8 版内核同构、同病
- **w1s1 是唯一完全正确的配置（4 轮共 350+ 次扫描零失败），但速度 0.31x（比 SDPA 慢 3 倍）**，失去全部意义
- 修复需要重写内核的循环压实结构以消除标量归约（工作量等同重写内核），而本卡已有正确的 CUDA sage 方案（1.9x 稠密）——投入产出不成比例

**最终结论**：Sol 官方内核路线在 Turing 上不可行（与 triton sage 同一种编译器病）；但可靠性修复最终以**纯 torch 重实现**达成，见 §7.7。

**证据**：`sol_probe_dtypes.py`（dtype 能力）、`sol_sm75_spike.py`（4.1x 初测）、`sol_determinism.py`（四轮扫描）、`sol_diag*.py`（定位）、`sol-check/`（含 sm75 修改的插件源码副本）。

## 7.7 第六轮：Sol-Attn 可靠性修复 —— 纯 torch 重实现（2026-08-16，成功）

用户要求"想尽一切办法修复可靠性"。又做了五种内核结构变体尝试修复官方 Triton 内核，全部失败，随后换道成功：

**内核修复五连败（确认平台级不可靠）**：

1. 路由上移主机 + 标量 load 控制流 → 仍 4/50 失败
2. 消除 `.T` 布局转换（转置寻址直载）→ 仍 1/50
3. 主机端压实精确块表（count+list，零归约零分支）→ 1/50 + CUDA 异步错误
4. 编译期静态全循环 + where 屏蔽（无任何动态控制流）→ 1/50 + CUDA 异步错误
5. 结论：**sm75 的 Triton 对任何非平凡内核（多 dot/多路合并/长迭代链）都有偶发误编译**，唯一干净的 sage 内核是结构极简的特例。内核空间修复不可行

**换道：纯 torch 两路实现（`sol_torch_sm75.py`）**——用纯 cuBLAS 静态算子复刻 Sol-Attn 完整语义：

- 近似路（块均值注意力）：`q·kc` 得 S×NT 分数，softmax 后乘 `vc`，分母按块长 length 加权（与原内核一致）
- 精确路（路由 gather + 分块 bmm）：按主机端路由表 gather 每个 q_block 的精确 KV 块，批量注意力
- 合并：全精度 logsumexp（共享 max 的两路 softmax 合并）
- 实现中修掉三个语义 bug：近似/精确掩码反转、log2 域分数误用于 e 底 softmax、length 权重错挂分子

**验证**：

- 精确模式（tau=-100）vs fp32 参考：**0/70**（S1950×50 + S8192×20，阈值 cos>0.998/0.999）
- 生产模式 vs 官方内核（健康样本）：rel_diff ≈ 1%（fp16 存储舍入）
- 确定性：同输入 30 次逐字节一致（纯 torch 静态算子，与 SDPA 同级）

**速度（对 SDPA，含 prepare/路由/gather 全流程）**：

| 路由形态 | S8192 | S16384 |
|---|---|---|
| 纯对角带（band+0） | **1.25x** | **2.04x** |
| 带 + 2 额外块 | 0.56x | 0.94x |
| 带 + 8 额外块 | 0.33x | 0.54x |

诚实评价：band 主导的路由（生产 Sol 的常见形态）有 1.25~2x 收益；内容路由额外块多时精确路 gather+bmm 成本使收益消失。静态 band 视图化（免 gather）是已识别的后续优化点。

**定位**：这是可靠性优先的可用解，不是 4x 的极限解；要更快需等 NVIDIA/Triton 修复 Turing 后端，或移植到 CUDA sage 同源的 CUDA 实现。

## 8. 局限与回退

- cu130 的收益中 torch 版本与 kitchen CUDA 后端是叠加变量，未进一步拆分；画质未做 cu130 vs cu128 对照（同种子下两者都应走确定性 SDPA，风险低）
- cu130 对 ComfyUI 自定义节点的长期兼容性以本次三项回归为准；回滚方法：`pip install --force-reinstall --no-deps` + `_dl/` 里的 cu128 三件套，已实测可行
- sage 回退到 SDPA：去掉启动脚本的 `--use-sage-attention` 即可；回退到官方 wheel：`pip uninstall sageattention` 后重装 `_dl/` 里的 post6 wheel
- **14B 端到端验证未完成**：测试中途系统因 14B 权重流（comfy_aimdo 异步读盘）反复 MemoryError 而退化——WMI 服务卡死（曾导致 torch import 挂起，已在 venv 用 `_wmi_blocker` shim 绕过）、aimdo hostbuf 读盘持续失败、mmap 访问违例。均发生在模型加载阶段、与注意力后端无关，**重启系统后应恢复**，届时跑一次 14B i2v 确认即可
- `_wmi_blocker.py` / `_wmi_block.pth`（venv site-packages）：WMI 卡死期间的临时绕过，系统重启恢复正常后可删除
- sage 相关文件（wheel、测试脚本、证据视频）全部保留在工作区备查

## 9. 证据文件索引（C:\Users\22509\Desktop\rocm\）

| 文件 | 内容 |
|---|---|
| sage_kernel_fix.py / sage_fix_verify.py / sage_fix_verify2.py | 根因修复扫描：warps=4 补丁 0/1150 验证 |
| sage_guard_test.py / sage_isolate_race.py / sage_race_grid.py | 竞态定位链（护栏/分离/网格） |
| sage_cuda_verify.py + cuda_verify.log | 自编译 CUDA 内核 0/580 验证 + 速度基准 |
| turing_sage/ + cuda13_home/ + build_sage.bat | Turing fork 源码与 pip 组装工具链 |
| step1_sage_fix*.log / bench3/、bench4/ 视频 | 修复版 triton 与 CUDA fork 的端到端证据 |
| sage_correctness2.py / _extra.py / sage_correctness2_report.md | 对齐线上参数的正确性测试 |
| sage_correctness3.py | 偶发失败复核 + 缓解项 |
| sage_benchmark.py | 内核速度对比 |
| sage_e2e_report_round2.md + step1/step3 日志 | 端到端对照（5B×6 次、14B×4 次） |
| video_quality.py / video_quality2.py / *.png / *.csv | 画质分析 |
| xformers_benchmark.py | xformers 数值损坏证据 |
| ck_status.py / run_cu130_cycle.py / cu130final_*.log | cu130 实验与回归 |
| freeze_cu128.txt | cu128 环境存档 |

---

*修订说明：本版替代初版报告。结论历经四轮修正：初版"内核 2×、端到端 4.5%"→ 二轮发现 4% 偶发损坏否决 sage、采纳 cu130 → 三轮 triton 3.7.1-sm75 社区版复测仍损坏 → 四轮定位竞态根因（8-warp 跨 warp 归约的 sm75 codegen bug），最终通过**自编译 Turing CUDA 内核 fork** 实现正确（0/580）、确定（PSNR=inf）、长序列 ~2x 的 sage，已正式启用。*
