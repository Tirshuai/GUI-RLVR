# GUI-RLVR: GUI Grounding Post-Training (SFT + GRPO)

基于 `Qwen2.5-VL-3B-Instruct` 的图形界面定位（GUI Grounding）后训练研究项目：
采用 **Cold-start SFT（`ms-swift`） + 可验证奖励强化学习 GRPO（`EasyR1` / `verl`）** 两阶段流水线，重点解决动态分辨率坐标偏移、Reward Hacking 以及跨平台 OOD 泛化问题。

---

## 目录结构

```text
project/
├── configs/                  # 训练与消融实验配置模板
├── scripts/                  # WSL2 / 云服务器环境初始化脚本
├── src/gui_rlvr/
│   ├── coords.py             # Qwen-VL smart_resize 精确对齐、坐标变换、几何计算
│   ├── rewards.py            # RLVR 规则奖励函数 (Format / Point-in-Box / Distance / IoU 防作弊)
│   ├── data_prep.py          # 数据格式转换 (ms-swift JSONL & EasyR1 Parquet) 与可视化 Debug
│   └── eval_screenspot.py    # ScreenSpot / ScreenSpot-v2 离线评测脚本框架
└── tests/                    # 本地单元测试（不依赖大显卡，可在 Windows / WSL2 秒跑）
```

---

## 工作流规划（零浪费算力方案）

1. **本地开发与 Debug（Windows / WSL2 + RTX 5060 8GB）**：
   - 编写并测试 `coords.py`、`rewards.py`、`data_prep.py` 及全部单元测试。
   - 使用可视化 Overlay 检查图像 `smart_resize` 后坐标是否精确对齐。
   - 所有代码修改后实时 `git push` 到 GitHub 私有仓库。
2. **轻量 SFT 验证（Kaggle 免费 GPU / 本地 0.5B~2B）**：
   - 跑通最小闭环并验证格式输出。
3. **正式训练与消融（按需租用单卡 4090-24G / 48G）**：
   - 无卡模式拉代码 + 下载 `Qwen2.5-VL-3B-Instruct` 与 `GUI-R1-3K` / `SeeClick` 子集；
   - 开卡直接运行 SFT 与 GRPO 对比实验，完成后传回日志与权重并关机。

---

## 快速开始（本地单元测试）

```bash
pip install -e .
python -m unittest discover -s tests -v
```

生成本地合成样本并验证坐标对齐与可视化标注：

```bash
python -m gui_rlvr.data_prep --create-sample --vis-out debug_vis
```
