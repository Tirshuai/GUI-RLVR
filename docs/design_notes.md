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

主要的目的是提升现有能力。一方面是奖励更加直接，看回答的准确性而不是语言的差距。另一方面也可以避免SFT的一个重要的劣势：灾难性遗忘。

> 本次实验去掉了CoT，因为实际上是一个单步的推理，而对于多步推理GRPO的优势更为显现。尤其是在有效设计Reward Model的情况下。
>
> RM Design：
>
> 能不能写**过程性奖励**：其实就是 **ORM**与**PRM**的区别。
>
> 有明确判断结果的（代码，数学，以及GUI 定位这种），最好是Verifiable的Reward，奖励直接避免被hack，对CoT的要求主要在于引导模型完成任务而尽量不提供奖励。当然，在ORM + CoT的场景，最大的问题就在于Unfaithful CoT。
>
> 无CoT场景下单纯ORM很适合在本次任务中进行。（在Base上的实验也证明了这一点）
>
> PRM + CoT最大的问题就是过程中的Reward Hacking。
>
> **DAPO**：解决Long-CoT，对长度小于某个阈值的思考加一个固定惩罚，对长度大于某个阈值的加平滑惩罚。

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

1. `<answer>...</answer>`格式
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



### 对ScreenSpot-v2数据集的分析

利用`render_debug_overlay`脚本进行人工核验，数据集良好，跨平台比例均衡。但是有个别的图片比较模糊，人眼放大看才能识别。因此需要对图片分辨率的压缩问题也要适当考虑。

Icon类题目难度明显较大，主要原因是需要多Icon与文字之间的关系有一定理解。

我重新生成了一份jsonl，主要是去掉了思维链的部分

实测去掉CoT的Fast模式在Base上的表现更好。





## 2.Base模型全量测试结果分析

### Bad Case 总体分析

| Platform |       Text       |       Icon       |        Overall         |
| :------- | :--------------: | :--------------: | :--------------------: |
| desktop  | 92.27% (179/194) | 67.14% (94/140)  |    81.74% (273/334)    |
| mobile   | 95.17% (276/290) | 81.52% (172/211) |    89.42% (448/501)    |
| web      | 80.77% (189/234) | 71.43% (145/203) |    76.43% (334/437)    |
| **all**  | 89.69% (644/718) | 74.19% (411/554) | **82.94% (1055/1272)** |

总体上，Base模型再移动平台上的准确率较高，而在网络平台的准确率较低；在图标类型的准确率上低于文本类型的准确率【这个在事前就有所预测，因为该模型核心依然是文本模型，文本理解能力较强；同时图标本身难度就比较大，需要图-文意思转换】。

下面的核心就在于：在保留模型语言能力的情况下，提升其图文对其能力以及跨平台识别能力。

### Bad Case 深层分析

#### 格式： 30条

其中，有27条格式是`<points x1="...", y1="...">`而被评为错误（其中大部分又出现在web网页上，这个也是有道理的（HTML标签），说明模型格式上行为有一定不稳定性，这是SFT需要关注的内容），由于我最终想要一个统一的Agent，所以一个稳定的格式输出是必要的。

#### 轻微的擦边：27条

不到30像素就可以成功，后面考虑对 distance_shaped + GRPO 的强化路线。（？应该用武断的评分还是平滑的评分呢？这个有待考虑）

#### 图形/语义盲区：160条

尤其是Icon类型的，偏离较大。



## 3.SFT

主要目的是解决格式bad case问题，直接计算标答与预测结果的语句交叉熵即可。

这部分此前已经有相关的经验，依据我设计好的chat template进行LoRA微调。

在本地5060只能用4-bit量化的方式进行小规模的微调实验，还需要用更大的显卡进行微调实验。

> 小显存微调策略：不能一个batch塞进去并行处理，这样很容易OOM。
>
> 比较好的方式是通过梯度累积，一次过一个样本，Batch次之后平均梯度之后统一更新。



## 4.GRPO 

写一个pytorch的GRPO理解思路，然后再考虑用封装好的高性能工具用于租用的显卡上跑。

reward model 利用前面写好的 rewards.py

### 目标函数

整个目标函数分为三个大块：整体的计算是利用old policy生成的数据轨迹（也就是这里面的o都是old policy的采样），然后计算old policy, new policy, reference policy 在 tearcher forcing 计算方法下的 logp 与 logits.
$$
\mathcal{J}_{GRPO+Ent}(\theta)=\mathbb{E}_{\left[q\sim P(Q),\,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{old}}(O|q)\right]}\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left\{\min\!\left[r_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(r_{i,t},\,1-\varepsilon,\,1+\varepsilon)\hat{A}_{i,t}\right] - \beta\,\mathbb{D}_{KL}\!\left[\pi_{\theta}\,\|\,\pi_{ref}\right] + \alpha\,\mathcal{H}\!\left(\pi_{\theta}(\cdot \mid q, o_{i,<t})\right)\right\}
$$

第一部分是 **clipped ratio**目标，利用蒙特卡洛抽样，并使用组均值作为Baseline归一化后作为**Advantage**：
$$
\hat{A}_{i,t}=\tilde{r}_i=\frac{r_i-\operatorname{mean}(\mathbf{r})}{\operatorname{std}(\mathbf{r})},\qquad \mathbf{r}=\{r_1,r_2,\dots,r_G\}
$$
而 $r_{i,t}$ 就是**重要性采样**的比值，第二个公式的$r_i$是reward。

第二部分是与参考策略（SFT后的或者Base模型）的相对熵的相反数（“距离”越近，相对熵越小，相反数越大），避免偏移参考策略过大造成语言能力丧失等。

这里的相对熵（KL散度）利用的是  **k3 估计器 **。这个形式在取期望的情况下与原本的形式是一致的（无偏估计），但是原本的形式如果直接使用会出现相对熵为负数等情况（因为是抽样而非真的绝对分布）。这种形式的估计器就可以避免这个问题。同时相比 **K2 估计器** $ \frac{1}{2} (log \space r)^2$是有偏估计且方差较大。
$$
\mathbb{D}_{KL}\!\left[\pi_{\theta}\,\|\,\pi_{ref}\right]=\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}-\log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}-1
$$
第三部分是**策略熵**，旨在增强策略的探索能力。原本的GRPO中并没有使用（PPO中使用了），该相对熵只有在每一组的抽样都是接近0的时候才会发挥作用，但系数也较小。（熵越大说明策略分布越不均匀）
$$
\mathcal{H}\!\left(\pi_{\theta}(\cdot \mid q, o_{i,<t})\right) = -\sum_{v \in \mathcal{V}} \pi_{\theta}(v \mid q, o_{i,<t})\log \pi_{\theta}(v \mid q, o_{i,<t}) \ge 0
$$


### pytorch 实现

尽量使用**向量计算**

#### loss mask

```python
#需要mask prompt以及padding字段。这个小函数输入的comp_ids是已经去了prompt的。这里需要精细判断，要把<EOS>之后的全部mask掉

def build_completion_mask(comp_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    g, t_comp = comp_ids.shape
    #设置标兵
    eos_idx = torch.full((g,), t_comp, dtype=torch.long, device=comp_ids.device) 
    #得到哪些位置是<EOS>
    is_eos = comp_ids == eos_token_id 
    #压到哪些行有<EOS>
    has_eos = is_eos.any(dim=1) 
    #有<EOS>的行都要把第一个True（<EOS>位置拿到），argmax返回第一个最大值（0/1中1最大）
    eos_idx[has_eos] = is_eos[has_eos].int().argmax(dim=1) 
    #向量化建立位置表（每行都是1，2，...）
    positions = torch.arange(t_comp, device=comp_ids.device).unsqueeze(0) 
    #把<EOS>以及之前的都保留设置为1，后面的都设置为0.便于后面OUTPUT总Token数量。（长度归一化&组平均）
    return (positions <= eos_idx.unsqueeze(1)).float() 
```

#### Group Relative Advantage

```python
#此处的问题：有可能出现std = 0的情况，此时A均为0，都相同。这种情况一般不做更新减少计算开销。当然也可能有更好的做法，因为有可能这里所有样本都是错误的，如果直接跳过似乎也不是太好。

def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    ave = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - ave) / (std + eps)
```

#### 对数概率与相对熵计算

```python
def compute_token_logps_and_entropy(
    logits: torch.Tensor,
    comp_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    #去掉前面Prompt的位置的logits
    start = 0 if logits.shape[1] == comp_ids.shape[1] + 1 else prompt_len - 1
    comp_logits = logits[:, start : start + comp_ids.shape[1], :]
    
    #对数概率（Vocabulary中每个token的）
    log_probs = F.log_softmax(comp_logits.float(), dim=-1)
    
    #对数概率，实际取出来的那个token的。这里维度转换需要注意。
    token_logps = torch.gather(log_probs, dim=-1, index=comp_ids.unsqueeze(-1)).squeeze(-1)
    
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1) #顺便还可以计算出策略熵，增强探索。

    return token_logps, entropy

```

#### grpo loss

```python
#按照公式计算即可
def compute_grpo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:

    #计算重要性采样比值，以及组相对优势
    ratio = torch.exp(new_logps - old_logps)
    adv = advantages.unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    
    pg_loss = -torch.min(surr1, surr2)
    
    #相对于参考策略的KL散度（K3估计器）
    log_ratio = ref_logps - new_logps
    kl = torch.exp(log_ratio) - log_ratio - 1.0

    
    per_token_loss = pg_loss + kl_coef * kl
    denom = completion_mask.sum().clamp(min=1.0) #防止分母变成0
    loss = (per_token_loss * completion_mask).sum() / denom
    mean_kl = (kl * completion_mask).sum() / denom

    return loss, mean_kl
```

## 5. 实验结果分析

### 全量 `ScreenSpot-v2`（1,272 样本）主对比表

| 模型版本 | 训练 / 评测条件 | 格式率 | Desktop | Mobile | Web | Text | Icon | **Overall** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base (Fast)` | 零样本, 4-bit | 97.64% | 81.74% (273/334) | 89.42% (448/501) | 76.43% (334/437) | 89.69% (644/718) | 74.19% (411/554) | **82.94% (1055/1272)** |
| `SFT-only` | 250 steps, BF16 | **100.00%** | **83.53% (279/334)** | 89.22% (447/501) | 81.92% (358/437) | 90.25% (648/718) | **78.70% (436/554)** | **85.22% (1084/1272)** |
| `SFT + GRPO (Shaped)` | +200 steps, BF16 | **100.00%** | 83.23% (278/334) | 89.42% (448/501) | **82.15% (359/437)** | 90.67% (651/718) | 78.34% (434/554) | **85.30% (1085/1272)** |
| `Zero-RL (Shaped)` | 200 steps, 4-bit | 99.69% | 82.04% (274/334) | **90.42% (453/501)** | 81.46% (356/437) | **92.34% (663/718)** | 75.81% (420/554) | **85.14% (1083/1272)** |

#### 细分平台 × 元素类型准确率（Text vs Icon 分化）

| 模型版本 | Desktop Text | Desktop Icon | Mobile Text | Mobile Icon | Web Text | Web Icon |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base (Fast)` | **92.27% (179/194)** | 67.14% (94/140) | 95.17% (276/290) | 81.52% (172/211) | 80.77% (189/234) | 71.43% (145/203) |
| `SFT-only` | 90.72% (176/194) | **73.57% (103/140)** | 93.79% (272/290) | **82.94% (175/211)** | 85.47% (200/234) | **77.83% (158/203)** |
| `SFT + GRPO (Shaped)` | 90.72% (176/194) | 72.86% (102/140) | 94.48% (274/290) | 82.46% (174/211) | 85.90% (201/234) | **77.83% (158/203)** |
| `Zero-RL (Shaped)` | **92.27% (179/194)** | 67.86% (95/140) | **96.90% (281/290)** | 81.52% (172/211) | **86.75% (203/234)** | 75.37% (153/203) |

**核心观察**：

**1.SFT擅长快速补齐 Icon 短板**

**2.Zero-RL擅长无损放大 Text 优势**

### 逐样本翻转矩阵（灾难性遗忘 vs On-Policy 保真）

对全量 1,272 条样本做逐题配对统计：

| 对比组 (`A → B`) | 均正确 (`Both`) | **B 新修对 (`B_only`)** | **B 改错原对样本 (`A_only`)** | 均错误 (`Neither`) | 净变化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base → SFT` | 985 | +99 | **-70** | 118 | +29 |
| `Base → Zero-RL` | 1,050 | +33 | **-5** | 184 | +28 |
| `SFT → SFT + GRPO` | 1,079 | +6 | -5 | 182 | +1 |
| `SFT vs Zero-RL` | 1,009 | `Zero-RL_only = 74` | `SFT_only = 75` | 114 | -1 |

1. **直接验证了“SFT 遗忘 vs RL 保真”假说**：
   - `SFT` 通过离线交叉熵强拟合，虽然新学会 `99` 题（主要是 Icon），但也**覆盖退化了 `70` 条 Base 原先能做对的题**；
   - `Zero-RL` 在 KL 约束下沿原策略分布做 on-policy 探索，几乎零遗忘（**仅改错 `5` 条 Base 正确样本**），稳健地把有效格式与决策边界往高精度区域推进。
2. **揭示 3B 底座的隐藏能力上限（`91.04%`）**：
   - `SFT` 与 `Zero-RL` 总体准确率仅差 `0.08%`，却各自独立答对对方做错的 **`75` 题与 `74` 题**；二者的 **Oracle 并集准确率达到 `1158 / 1272 = 91.04%`**。说明 3B 模型并未在 85% 耗尽表征能力，而是两种单一路线分别卡在了不同子能力的权衡上。

---

### 训练曲线与动态诊断（为何 `SFT + GRPO` 停滞在 `+0.08%`）

从云端真实训练日志 `logging.jsonl` 抽取关键步数对比如下：

#### `SFT`（`outputs/qwen25vl_3b_gui_sft_fast/.../logging.jsonl`）
- `step 1/250`: `loss=0.8165`, `grad_norm=3.2348`
- `step 60/250`: `loss=0.2969`, `grad_norm=0.7643`
- `step 130/250`: `loss=0.2518`, `grad_norm=0.5634`
- `step 250/250`: `loss=0.2064`, `grad_norm=0.5072`（格式率已收敛至 `100.00%`）

#### `SFT + GRPO` vs `Zero-RL`（同样 `G=4, lr=1e-6, beta=0.04, max_steps=200`）

| 训练步数 | `SFT+GRPO` Reward | `SFT+GRPO` Zero-Std 比例 | `SFT+GRPO` KL | `SFT+GRPO` GradNorm | `Zero-RL` Reward | `Zero-RL` Zero-Std 比例 | `Zero-RL` KL | `Zero-RL` GradNorm |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1/200` | 0.9135 | **0.75** | 0.00000 | 0.2291 | 0.4467 | 0.25 | 0.00000 | 0.9442 |
| `50/200` | 0.9362 | **0.70** | 0.00032 | 0.4796 | 0.5567 | 0.10 | 0.00136 | 0.6678 |
| `100/200` | 0.8347 | **0.55** | 0.00026 | 0.2237 | 0.5784 | **0.05** | 0.00742 | 0.8426 |
| `150/200` | 0.8746 | **0.60** | 0.00029 | 0.4934 | **0.7087** | 0.30 | **0.00925** | 1.0548 |
| `200/200` | 0.9435 | **0.75** | 0.00017 | 0.2474 | 0.6514 | 0.20 | 0.00725 | 0.7581 |

*(注：`SFT+GRPO` 在第 200 步验证集 eval 上同样测得 `eval_kl = 0.00043`、`eval_reward = 0.6625`、`eval_frac_reward_zero_std = 0.2788`。)*

**归因结论**：
1. **同分布饱和引发高比例零方差组（Zero-Variance Advantage）**：SFT 与 GRPO 复用了同一份 `GUI-R1-3K` 数据，SFT 起点在训练集上起步 `reward` 即达 `0.9135`，导致 **`55%~75%` 的采样组内 4 个回答得分几乎一致（`frac_reward_zero_std`）**，GRPO 归一化优势退化为 0，没有有效梯度。
2. **KL 几乎未移动、格式红利已被 SFT 吃满**：200 步训练后 `SFT+GRPO` 相对 SFT 参考策略的 `kl` 仅在 `0.00017 ~ 0.00043` 量级（比 `Zero-RL` 小约 20 倍），权重几乎停在 SFT 原点；且 SFT 格式率已达 `100%`，不再存在从格式修复中获益的空间。

---

### 剩余错题误差拆解与下一步策略推导

统计各模型在 `ScreenSpot-v2` 上剩余未命中样本的空间误差与目标尺寸特征：

| 模型版本 | 总错题数 | 格式错误 (`!valid_format`) | 极近偏 (`dist < 0.05`) | 中距离 (`0.05 <= dist < 0.15`) | **远距离语义错 (`dist >= 0.15`)** | 归一化距离中位数 | **极小框 (`area < 0.2%`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base (Fast)` | 217 | 27 (30无坐标) | 16 | 68 | 103 | 0.1710 | 66 |
| `SFT-only` | 188 | **0** | 18 | 66 | 104 | 0.1855 | 61 |
| `SFT + GRPO` | 187 | **0** | 16 | 67 | 104 | 0.1849 | 60 |
| `Zero-RL` | 189 | 1 (4无坐标) | 16 | 68 | 101 | 0.1668 | 67 |

1. **格式错误已被彻底解决**：从 Base 的 `27` 例非法格式（主要为网页端 HTML `<points>` 泄漏）降至 SFT 系列 `0` 例、Zero-RL `1` 例。
2. **当前硬瓶颈集中在“语义级 Icon 识别”与“极小目标分辨率”**：
   - 在 `SFT` 与 `Zero-RL` **共同错掉的 `114` 道硬难例**中，**`81` 题（`71.1%`）为 Icon 类型**（`web/icon=33`, `mobile/icon=25`, `desktop/icon=23`），而 Text 仅 `33` 题（`web/text=21`, `desktop/text=7`, `mobile/text=5`）；
   - 约 **`32%~35%`（`60~67` 题）** 的错题对应目标面积不足整图的 `0.2%`，在 `MAX_PIXELS = 1003520` 下极小图标特征被过度压缩；
   - 超过半数错题归一化中心距 `>= 0.15`（跨区域认错目标而非单纯边缘擦边）。

### 策略

**数据配比与 RL 选样**：在 SFT 阶段混入通用 OCR / Text Grounding Replay 数据防止遗忘那 `70` 条 Base 正确样本；在 SFT 后执行 GRPO 前先做 **Pass@K 难样本过滤**（剔除全对与全错组）并增大 `G=8`，消除 `zero_std` 瓶颈。

**专攻 Icon 与小目标**：扩充带功能语义描述的桌面/网页 Icon 数据，并引入 **两阶段 `Crop & Zoom-in`（粗定位裁剪放大后再精点）**，突破单轮全局分辨率与单步动作空间的限制。







