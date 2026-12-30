# 从空间特征到出血事件

对照论文里的五个检测头，先看三个问题。每个时间步的 16 个区域怎样变成一个向量？这个向量能不能读取其他时刻？最后两个输出分别代表什么？

![三种检测头的前向流程](decoders.png)

## 1. 两次空间聚合发生在不同位置

在 1 fps 下，一个 64 秒窗口含四个连续的 16 帧 clip。视频编码器独立处理每个 clip，输出 8 个时间步，每步包含 196 个 1024 维 patch token。DINOv3 的输入按帧编码，然后将相邻两帧的特征取平均。下面省略 batch 维。

| 位置 | 特征形状 | 改变的维度 |
|---|---|---|
| 一个视频 clip 的编码器输出 | 8 × 196 × 1024 | 每个时间步代表两秒 |
| 四个 clip 按时间拼接 | 32 × 196 × 1024 | 仅拼接时间轴 |
| 写入缓存前的空间平均 | 32 × 16 × 1024 | 14 × 14 压到 4 × 4 |
| Local 或 RoPE 的池化器输出 | 32 × 1024 | 每个输出时刻对应一个向量 |
| Gate、TCN 或 AF 的门控聚合输出 | 32 × 128 | 先降维再按区域加权 |

[缓存池化](../svs_decoders/features.py) 把每张 14 × 14 特征图的空间维送进 `adaptive_avg_pool2d`。沿单轴取零起点半开区间 [0,4)、[3,7)、[7,11)、[10,14)。相邻输出区域可能共享边缘 patch。每个输出区域平均 16 个向量。时间步和通道不变，原实验以 FP32 求平均，再存 FP16。

如果只有一个 patch 多了一个局部信号 Δ，那么包含该 patch 的一个区域平均值只多出 Δ/16。真实编码器可能把信息分散到多个 patch。这个算例说明均值操作的性质，无法单独证明漏检原因。当前缓存已经是 4 × 4，用插值放大无法恢复原始 token。

## 2. Local 与 V-JEPA 2 的 attentive probe

[LocalAttentivePooler](../svs_decoders/attention.py#L92) 为整个模型训练一个共享的 query。对每个时间步，独立地让这个 query 查询当前 16 个区域。代码把 [B,32,16,1024] 变为 [B×32,16,1024]，把时间步暂时放进 batch 维，因此不在时间步之间交换信息。

在一个注意力头内，查询来自同一个可学习向量，键和值来自当前步归一化后的区域向量。每个头的维度是 1024/16 = 64。

$$
A_t = \mathrm{softmax}\left(QK_t^\top/\sqrt{64}\right),\qquad
V'_t=A_t V_t.
$$

每个头各自给 16 个区域分配权重。拼接各头并做输出投影后，加回 query。然后经过带残差的两层 MLP。

$$
u_t=q+\mathrm{MHA}(q,\mathrm{LN}(X_t),\mathrm{LN}(X_t)),\qquad
h_t=u_t+\mathrm{MLP}(\mathrm{LN}(u_t)).
$$

MLP 是 Linear 1024→4096、GELU、Linear 4096→1024。后面的分类器才是 LayerNorm 加 Linear 1024→2。两类分别是背景和出血。softmax 后取出血概率，两秒使用同一个分数。

官方 V-JEPA 2 的 [AttentivePooler](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/attentive_pooler.py#L16-L58) 默认 depth=1 且 complete_block=True。[交叉注意力模块](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/utils/modules.py#L602-L615) 内含残差 MLP，[AttentiveClassifier](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/attentive_pooler.py#L103-L137) 再做线性分类。Local 的结构与这个默认配置最接近。我们逐时间步读出，采用 PyTorch 多头注意力的输出投影，最后还有分类前归一化。官方部分配置还在交叉注意力前插入自注意力层，例如 [SSv2 的四层设置](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/configs/eval/vitl/ssv2.yaml#L10-L14)。

## 3. RoPE 有两个不同的时间处理步骤

**先在池化器中做旋转交叉注意力。** [RoPECrossAttention](../svs_decoders/attention.py#L50) 使用共享查询，产生 32 个 query。所有时间步的区域提供 32×16 = 512 个 key 和 value。每个 key 的位置取所属的时间步。同一步的 16 个区域使用相同角度。仅旋转 Q 和 K，V 保持原有表示。

$$
\mathrm{score}(t,s,r)=\frac{(R_t Q)^\top(R_s K_{s,r})}{\sqrt{64}},\quad s\le t.
$$

例如从 1 开始数的第 5 步，可访问第 1 至第 5 步的 80 个区域。对允许访问的所有区域统一做 softmax。第 6 至第 32 步被 mask 掉。输出和 Local 一样经过 query 残差以及 MLP 残差。旋转修正让每对相邻通道使用同一角度，代码用 `repeat_interleave(2)`。这个修正只作用于 decoder 的池化器。

**再让时间向量通过六层 Transformer。** [FullTokenTemporalPredictorClassifier](../svs_decoders/attention.py#L153) 把每步的 1024 维向量先做 LayerNorm，再投影到 384 维，加上可学习的绝对时间位置向量。接下来是 6 层因果自注意力，每层 8 个头，前馈层宽度 1536，GELU，dropout 0.1，pre-LN。这里没有再次旋转 Q/K。最后 LayerNorm 加 Linear 384→2，分类和时间展开与 Local 相同。用于辅助特征预测的投影层保留在 checkpoint 内，这轮分类训练未调用它。

两处布尔 mask 的约定相反。池化器的 scaled dot product attention 用 True 表示允许，而 TransformerEncoder 用 True 表示禁止。两处都阻断未来的 decoder 时间步。视频编码器仍可能在一个 16 帧 clip 内利用完整上下文，后处理也会读取后续分数。

## 4. Gate 的两个数代表两个时刻

[GatedDetector](../svs_decoders/gated.py#L52) 为每个区域执行无可学习仿射参数的 LayerNorm、Linear 1024→128 和 GELU。另一个 Linear 128→1 生成标量。沿区域维 softmax 后加权求和。

$$
z_{t,r}=\mathrm{GELU}(W\,\mathrm{LN}(x_{t,r})+b),\qquad
a_{t,r}=\frac{\exp(w^\top z_{t,r})}{\sum_j\exp(w^\top z_{t,j})},\qquad
h_t=\sum_r a_{t,r}z_{t,r}.
$$

每步一组权重，通道共用。训练时池化后有 0.2 dropout。分类器用 LayerNorm、Linear 128→2，两个 logit 都减去 2，再对每个数单独做 sigmoid。相邻两秒可有不同概率。比如两个输出 logit 均为 1，Gate 的两秒概率都是 0.731，Local 的两类 softmax 则使出血概率为 0.5，重复两次。这里的 1 指进入激活函数前的最终 logit。

## 5. TCN 和 AF 在 Gate 上增加了什么

**TCN** 在分类前增加四个残差时间卷积块。卷积核宽 3，dilation 依次为 1、2、4、8，采用对称 padding，可看前后时间。理论感受野为 1+2×(1+2+4+8)=31 步。靠近窗口边界时一部分是补零。逐秒输出与 Gate 相同。

**AF** 是本项目的 anchor-free 检测头。将 32 个时间步串行处理为 32、16、8 步，后两级各进行一次时间平均池化。每级有半径 5 步的四头局部自注意力及残差卷积。每步输出两组三元组，每组含一个二元分类 logit 和左右两个正距离。三个尺度分别生成 64、32、16 个预测。训练中按事件持续时间分为小于 8 秒、8 至不足 20 秒、至少 20 秒。距离来自完整事件边界，按秒中心计算。距离预测参与训练和原始选模。统一事件评估只取分类分数，按 1、2、4 倍展开，逐秒取跨尺度最大值。

## 6. 训练、比较与后处理

[损失函数](../svs_decoders/losses.py) 接受已经二值化的逐秒标签。训练窗口全部可评分。Local 与 RoPE 将相邻两秒标签取最大值，采用 softmax focal loss，γ=2，类别权重用整个采样计划的时间步频率计算。Gate、TCN 和 AF 用 sigmoid focal loss，γ=2，正例权重 5。AF 每级再加 0.05 倍正例的区间 IoU 损失，最后对尺度等权平均。跨这两组头比较时，输出粒度和训练目标也发生变化。

| 模型名 | 池化阶段 | 池化后的预测网络 |
|---|---|---|
| local | 当前步空间注意力和 MLP | Linear |
| rotary0 | 带旋转的因果时空注意力和 MLP | Linear |
| local6 | 当前步空间注意力和 MLP | 绝对时间位置加六层因果 Transformer |
| rope | 带旋转的因果时空注意力和 MLP | 绝对时间位置加六层因果 Transformer |

另外，point6 与 local6 的差异仅在六层注意力能否看历史。plain6 与 rope 的差异仅在池化器中是否旋转 Q/K。比较 local 与 local6 时，还改变了投影维度、位置编码和深度。这个对照不能单独归因于注意力。

[事件解码](../svs_decoders/events.py) 要在同一视频内拼接窗口、裁掉补齐秒后进行。每段可评分时段独立平滑，中心权重 0.5，相邻权重各 0.25，端点复制。峰值要求严格大于左侧且不小于右侧。向左右各延伸至低于峰值 70% 的前一秒、可评分区间边缘或单侧 64 秒上限。Soft-NMS 按区间重叠衰减其他候选的置信度，保留至多 ceil(秒数/20) 个候选。区间右端为开区间。

平滑消融可以对同一组分数调用 `decode_events(scores, mask, smooth=True)` 和 `decode_events(scores, mask, smooth=False)`。两次都进行峰值检测、70% 定界和 Soft-NMS。AP 使用完整排序，报警阈值则对每组实验在验证集单独确定。
