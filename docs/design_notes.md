# VLM后训练    GUI定位项目

$$
RLVR：Reinforcement \space Learning \space with \space Verifiable \space Rewards
$$

## 初步想法

利用千问的VLM模型，尝试GRPO，SFT，CoT等技术的部署方式与效果，并学习RL Agentic的基本原理与使用。

### 关于SFT

SFT阶段主要是学习语言模板，夯实模型基本的语言能力，指令遵循能力。

（一方面借鉴DeepSeek原论文中GRPO的实验，我也考虑对比直接GRPO与先SFT冷启动再GRPO对语言能力的影响； 另一方面，后面需要其输出坐标以调用GUI工具，所以对于语言模板的输出要求更高）

关于CoT：与Gemini讨论了一下。此次问题是单步推理，不涉及多步推理，因此对于Chain of Thought的要求感觉不太高，甚至有可能有反作用，比如光顾着延长思维链而没有给出正确结果。

> 另外，Base模型也出现了**Unfaithful CoT**现象。中间推理不正确但是保证了正确的结果，说明CoT没有很强的意义。另外CoT的模板也是存在一定程度的问题，仅仅是以强调问题为主的。

### 关于RL









## 1.数据处理PIPE

首先需要搞定的问题是对于**数据的处理**



### 图片映射坐标计算 coords.py

#### `smart_resize()`

计算目标height, width

Qwen2.5-VL支持了图片的动态缩放，但是需要满足一些要求：

```python
"""
Qwen模型的要求：
1.长宽必须是28的倍数 —— 需要缩放的目标必须是 k * IMAGE_FACTOR
2.总像素数有上下限
3.长宽比必须小于200 太奇怪的图片不处理
"""
```

#### `scale_point` 点映射函数到输入图片格式

#### `scale_bbox `框映射到输入格式

#### `norm_to_abs_bbox , abs_to_norm_point  ` 绝对坐标与归一化坐标映射

#### `bbox_iou`计算交并比

#### `normalized_center_distance` 框中心与点的归一化距离（与图片对角线的占比）



### 数据预处理流 data_prep.py

定义了 `RawGuiSample`类

#### `resolve_resizec_box` 处理得到resized的图像和框

#### `build_sft_record` 与`build_rl_record`：

SFT：目标是让模型学会按照指令与格式说话，所以关键在于格式的设计。

一方面是message格式设计，分为`system` `user` `assistant`三种角色。并给出图像以及一些用来评价的必要信息（bbox，resized size）

另一方面在模板response中放入了`<think>`中用来放思考过程（或手动设计简单的思考过程），适当构建CoT。

RL：使用的是RLVR，奖励信息明确，因此答案最重要，给出ground_truth信息即可。

#### `render_debug_overlay` 绘制便于查看的图片，有参考框框和预测框，预测中心点

#### `export_datasets `处理生成数据集文件，SFT用JSONL，RL用parquet



### 模型输出的解析、奖励  rewards.py

#### `parse_model_output` 解析模型输出

严格要求：

1. `<think>...</think><answer>...</answer>`格式
2. 不允许进一步嵌套或出现多个，原因：如果允许出现，模型可能会学会拿多个答案来试错而不反悔唯一正确的答案，与我们的目标不符合。reward model的设计一定要尽量避免漏洞（reward hacking）

这部分提取了 `thought`  `answer`  `point` `bbox`等信息。

> 为何有 bbox？按照我们SFT的模板，是倾向于输出dot坐标的。
>
> 一方面，我们后续需要做的一个实验是 基座 + GRPO，没有SFT，Qwen2.5原生支持的输出倾向于输出框 
>
> 2.有些问题与数据可能会带有框
>
> 但是奖励设置仍然有些小问题，最好区分point模式与bbox模式

#### `format_reward ` 格式奖励评分

不符合格式的或者思考长度不够的不给分（训练CoT模型）

#### `compute_score` 分数计算总函数

有三种类型的评分，便于后续实验。

binary：只有 1 或者 0，严格评分

distance_shaped：在框里满分，在框外按照归一化的距离（参考中心与预测中心）非线性给分。

bbox_iou：交并比给分。如果模型没有预测框就不给分，如果预测了框但是框太大了也不给分（防止钻漏洞），否则按照交并比给分。

然后format score与action score加权得到总分。



### 预测情况汇总 eval_screenspot.py



## 2.

