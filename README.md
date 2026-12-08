# GUI-RLVR: GUI Grounding Post-Training (SFT + GRPO)

基于 `Qwen2.5-VL-3B-Instruct` 的图形界面定位（GUI Grounding）后训练研究与工程项目。
项目完整实现了从 **数据预处理与动态分辨率坐标对齐 (`smart_resize`) → Cold-start SFT → 可验证奖励强化学习 GRPO (`ms-swift` + 自定义 ORM 插件) → `ScreenSpot-v2` 全量评测与误差归因** 的端到端链路，并附带单卡可运行的纯 PyTorch GRPO 实验脚本（`scripts/grpo_mini_lab.py`）。

项目的设计详细记录放在docs/design_notes.md

---

## 核心实验结果（`ScreenSpot-v2` 全量 1,272 样本）

统一设定：`MAX_PIXELS = 1003520 (1280 × 28 × 28)`，Fast-Thinking 协议（`<answer>click(point=[x, y])</answer>`），训练数据为 `GUI-R1-3K` 点击子集。

> 预实验对比（90 样本均衡子集）：`Base (CoT)` 格式率 `93.33%`、准确率 `71.11% (64/90)`；切换 `Base (Fast)` 后格式率升至 `97.78%`、准确率升至 `80.00% (72/90)`，因此正式实验统一采用 Fast-Thinking。

| 模型版本 | 训练/评测条件 | 格式率 | Desktop | Mobile | Web | Text | Icon | **Overall** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base (Fast)` | 零样本, 4-bit | 97.64% | 81.74% | 89.42% | 76.43% | 89.69% | 74.19% | **82.94% (1055/1272)** |
| `SFT-only` | 250 steps, BF16 | **100.00%** | **83.53%** | 89.22% | 81.92% | 90.25% | **78.70%** | **85.22% (1084/1272)** |
| `SFT + GRPO (Shaped)` | +200 steps, BF16 | **100.00%** | 83.23% | 89.42% | **82.15%** | 90.67% | 78.34% | **85.30% (1085/1272)** |
| `Zero-RL (Shaped)` | 200 steps, 4-bit | 99.69% | 82.04% | **90.42%** | 81.46% | **92.34%** | 75.81% | **85.14% (1083/1272)** |

---

## 关键后训练发现与误差归因

1. **SFT 与 Zero-RL 的能力互补与遗忘差异（Catastrophic Forgetting vs On-Policy 保真）**
   - `SFT` 显著补齐了 **Icon 定位**（`74.19% → 78.70%`，`+4.51%`），但逐样本对比显示：`Base → SFT` 修对 `99` 题的同时改错了 `70` 条 Base 原先答对的样本（净增 `+29`），Desktop/Mobile Text 轻微退化。
   - `Zero-RL` 在 KL 约束下直接从 Base 做 on-policy 探索：修对 `33` 题的同时**仅改错 `5` 条 Base 正确样本**（净增 `+28`），将 **Text** 推至全场最高 **`92.34%`**（其中 Mobile Text 达 **`96.90%` (281/290)**，Mobile Overall 达 **`90.42%`**）。
   - `SFT` 与 `Zero-RL` 各自独立答对对方错题 `75` / `74` 条，二者 Oracle 并集上限达到 **`91.04% (1158/1272)`**。

2. **为何 `SFT + GRPO` 仅微涨 `+0.08%`（训练动态诊断）**
   - 在 `outputs/grpo_sft_shaped/.../logging.jsonl` 中，由于 SFT 已在同一批 `GUI-R1-3K` 上高度收敛，GRPO 起步 `reward` 即达 `0.91`，导致 **`55%~75%` 的采样组出现零方差（`frac_reward_zero_std`）**，200 步后 `kl` 仅变化 `0.00017~0.00032`。
   - 相比之下，`Zero-RL` 起步 `reward=0.45`、逐步升至 `0.65~0.71`，`frac_reward_zero_std` 仅 **`0.05~0.30`**，梯度范数（`0.67~1.05`）是 `SFT+GRPO` 的 2–3 倍，`kl` 稳定增长至 `0.007~0.009`。

3. **剩余错题分布拆解（~187–189 条未命中样本）**
   - 格式失败已基本清零（`Base 27 → SFT/SFT+GRPO 0 / Zero-RL 1`）。
   - 约 `32%~35%`（`60~67` 条）错题的目标区域面积小于整图的 `0.2%`（极小图标/细粒度控件）。
   - 在 `SFT` 与 `Zero-RL` 共同失误的 `114` 条难例中，**`81` 条（`71.1%`）集中在 Icon 类型**（Web Icon 33、Mobile Icon 25、Desktop Icon 23），且超过半数错题归一化中心距离 `>= 0.15`（跨区域语义误识别，而非单纯边缘偏差）。

---

## 目录结构

```text
project/
├── configs/
│   ├── sft_qwen25vl_3b_lora.yaml   # Stage 1 SFT LoRA 配置模板
│   └── grpo_easyr1_3b.yaml         # EasyR1 / verl GRPO 配置模板
├── plugins/
│   ├── swift_gui_reward.py         # ms-swift 4.x 外部 Reward ORM 插件 (swift.rewards)
│   └── easyr1_reward.py            # EasyR1 批量 Reward 接口适配
├── scripts/
│   ├── prepare_assets.py           # 数据集/模型下载、预处理与可视化 Overlay 导出
│   ├── local_infer_smoke.py        # ScreenSpot-v2 全量/抽样推理评测与错误可视化
│   ├── run_cloud_experiments.sh    # 云端 SFT / Merge / GRPO 统一启动脚本 (24g/32g/48g)
│   ├── grpo_mini_lab.py            # 单卡 PyTorch 原生 GRPO 教学与数值自检脚本
│   └── setup_wsl_env.sh            # WSL2 缓存环境变量配置脚本
├── src/gui_rlvr/
│   ├── coords.py                   # Qwen-VL smart_resize、归一化/绝对坐标与几何指标
│   ├── rewards.py                  # Format / Binary / Distance-Shaped / BBox-IoU 奖励计算
│   ├── adapters.py                 # GUI-R1 与 ScreenSpot-v2 数据适配器
│   ├── data_prep.py                # SFT & GRPO 数据集导出与调试可视化
│   └── eval_screenspot.py          # 2D 平台/类型评测统计与离线打分 CLI
└── tests/                          # 单元测试套件
```

---

## 快速开始

### 1. 安装与单元测试（Windows / WSL2 均可秒跑）

```bash
pip install -e . --no-deps
python -m unittest discover -s tests -v
```

### 2. 数据准备与本地评测

```bash
python scripts/prepare_assets.py --prepare-only --max-pixels 1003520
python scripts/local_infer_smoke.py \
  --model-path <Qwen2.5-VL-3B-Instruct> \
  --adapter-path <checkpoint_dir> \
  --eval-jsonl data/processed/screenspot_v2_eval.jsonl \
  --num-samples 0 \
  --reasoning-mode fast \
  --max-pixels 1003520
```

### 3. 云端 SFT 与 GRPO 训练

```bash
VRAM_TIER=32g BASE_MODEL=/root/autodl-tmp/runtime/models/Qwen2.5-VL-3B-Instruct bash scripts/run_cloud_experiments.sh sft
VRAM_TIER=32g BASE_MODEL=/root/autodl-tmp/runtime/models/Qwen2.5-VL-3B-Instruct bash scripts/run_cloud_experiments.sh merge_sft <sft_ckpt_dir>
VRAM_TIER=32g BASE_MODEL=/root/autodl-tmp/runtime/models/Qwen2.5-VL-3B-Instruct bash scripts/run_cloud_experiments.sh sft_grpo_shaped
VRAM_TIER=32g BASE_MODEL=/root/autodl-tmp/runtime/models/Qwen2.5-VL-3B-Instruct bash scripts/run_cloud_experiments.sh zero_rl_shaped
```

*(默认 `USE_VLLM=false`、`GRPO_MAX_STEPS=200`、`GRPO_EVAL_STRATEGY=no`，兼容 `ms-swift 4.6.1 + transformers 5.22`；若环境 vLLM 版本对齐，可传入 `USE_VLLM=true GRPO_MAX_STEPS=-1`。)*
