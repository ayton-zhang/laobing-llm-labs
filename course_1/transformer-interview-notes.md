# Transformer 面试题笔记

题目来源：`course_1/Transformer Interview.docx`（共 20 题）。本文档记录陪练过程中逐题核对确认的要点，语言为书面整理版，随进度更新；未练到的题目先保留题面，答案待补充。

---

## Q1. 你对 Transformer 有了解吗？

Transformer 是 2017 年论文《Attention Is All You Need》提出的序列建模架构，核心主张是完全抛弃 RNN 和 CNN，只用注意力机制做序列转导。

它解决两个问题。一是长距离依赖：任意两个 token 通过一层注意力直接相连，信息路径长度为常数；RNN 必须逐步传递，距离越远越容易遗忘。二是并行训练：所有位置可以同时计算；RNN 必须等前一步算完才能算下一步，无法并行。

代价是注意力对序列长度为二次复杂度 O(n²·d)，序列越长计算越贵。

后来它分化出三条路线：Encoder-only（如 BERT，擅长理解）、Decoder-only（如 GPT、LLaMA，擅长生成，是当前大模型主流）、Encoder-Decoder（如 T5 和原版翻译模型）。

易错点：只讲好处不讲代价；一上来只讲 GPT/大模型，不讲原版 Encoder-Decoder；把 Encoder 输出说成「压成一个固定长度向量」——那是旧 seq2seq 的做法，Transformer 的 Encoder 输出是每个源位置一个向量组成的序列。

---

## Q2. 谈谈你对 Transformer 架构的理解？

原版是 Encoder-Decoder 结构，两边各堆 N=6 层，d_model=512、h=8 个头、d_k=d_v=64、FFN 中间维 d_ff=2048。输入先做 embedding 并乘 √d_model，再加位置编码。

Encoder 每层两个子层：多头自注意力（双向，每个位置可见全句）+ 前馈网络 FFN，每个子层外包残差连接和 LayerNorm。Decoder 每层三个子层：带掩码的多头自注意力（只能看已生成部分）、Encoder-Decoder 注意力（cross-attention）、FFN，同样带残差和 LayerNorm。最后过线性层加 softmax，输出词表上的概率分布。原版的输入 embedding、输出 embedding 和输出投影共享同一份权重。

Cross-attention 的分工：Q 来自 Decoder，K、V 来自 Encoder 的最终输出。即 Decoder 拿自己的 Q 去「查」Encoder 的 K、V，这是两个模块交互的方式。

多头注意力的形状变换链：X 为 (B, T, d_model)，先乘 W_Q、W_K、W_V 得到 Q、K、V，仍为 (B, T, d_model)；每个 reshape 成 (B, T, h, d_head)，转置为 (B, h, T, d_head)，各头独立计算 (T, T) 注意力矩阵，输出 (B, h, T, d_head)；转置回 (B, T, h, d_head)，拼接为 (B, T, d_model)；最后乘输出投影矩阵 W_O（d_model × d_model）融合各头信息，再送入残差。注意拆分发生在 Q、K、V 投影之后，每个头有自己的一份 W_Q、W_K、W_V 切片，学的是不同的关注方式，而不是把 X 平均切开分给各头。

W_O 与词表投影的区别：W_O 位于每处多头注意力内部（Encoder 自注意力、Decoder masked 注意力、cross-attention 各有一份），作用是融合各头输出，维度不变；词表投影位于整个模型最后，Decoder 最后一层输出过 final LayerNorm 后，乘 (d_model × 词表大小) 矩阵得到每个词的分数，再 softmax，原版该矩阵与输入 embedding 共享权重。

易错点：Decoder 第三个子层是 FFN，不是又一个多头注意力；cross-attention 的 Q、K、V 来源记反；忘了拼接后的 W_O；把 W_O 与词表投影混为一谈。

---

## Q3. 什么是 positional encoding？有哪些计算公式？意义和优缺点？（含 RoPE）

自注意力本身对输入顺序不敏感：打乱 token 顺序，输出只是跟着打乱（置换等变），因此必须额外注入位置信息，这就是位置编码。

原版用正弦编码，加在 embedding 上：

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

偶数维用 sin，奇数维用 cos。注意两个公式分母的指数同为 2i：第 2i 维与第 2i+1 维是一对，共享同一频率 ω_i = 1/10000^(2i/d_model)，合起来是 (sin(pos·ω_i), cos(pos·ω_i))，如同一个二维指针随位置旋转。位置每增加 1，指针转过的角度恰为 ω_i（弧度）；i 越大，分母 10000^(2i/d_model) 越大，ω_i 越小，即每步转角越小、转满一圈（2π）所需的位置数越多（周期为 2π/ω_i），这就是「转得慢」。以 d_model=512 为例：i=0 时 ω=1，周期约 6.28 个位置；i=128 时 ω=0.01，周期约 628 个位置；最大的 i 周期约 6 万个位置。低维如秒针、高维如时针，合起来每个位置的编码互不相同。

共享频率保证 PE(pos+k) 可由 PE(pos) 经线性变换得到，其来源是正弦、余弦的和角公式：

sin((pos+k)ω) = sin(posω)cos(kω) + cos(posω)sin(kω)
cos((pos+k)ω) = cos(posω)cos(kω) − sin(posω)sin(kω)

写成矩阵形式，[sin((pos+k)ω); cos((pos+k)ω)] = [[cos(kω), sin(kω)], [−sin(kω), cos(kω)]] · [sin(posω); cos(posω)]。变换矩阵只依赖偏移量 k、不依赖绝对位置 pos，即固定的相对偏移对应固定的线性变换，模型由此能学到相对位置。该矩阵与 RoPE 的旋转矩阵同属一类。

优点：不用训练，值域有界于 [-1, 1]，相对位置可由线性变换表示。缺点：公式对任意长的位置都有定义，但训练时未见过的位置上层参数未必泛化得好，实际外推仍会掉点。另一种是可学习位置编码（BERT、GPT-2），简单但被最大长度硬性限制。

现代主流是 RoPE（旋转位置编码，LLaMA、Qwen 等在用）。它不往 embedding 上加向量，而是作用于每层注意力的 Q、K：将 Q、K 维度两两分组，每组为二维向量，对位置 m 的向量旋转角度 m·θ_i，其中 θ_i = 10000^(-2i/d)，旋转矩阵为：

R(mθ) = [[cos(mθ), -sin(mθ)],
         [sin(mθ),  cos(mθ)]]

Q 与 K 都做此旋转，V 不动。注意被旋转的向量是 Q（或 K）自身的一对分量 (q_2i, q_2i+1)，其长度与初始角度由内容决定，旋转是在初始角度上再加 m·θ_i，最终角度 = 内容角度 + m·θ_i。这与正弦编码不同：正弦编码的 (sin(posω), cos(posω)) 本身是单位圆上的单位向量，夹角恰为 posω，sin(posω) 是向量的分量、不是角度。位置 m 的 Q 旋转 mθ、位置 n 的 K 旋转 nθ，两者内积中角度相减，结果只依赖相对距离 m−n，与绝对位置无关——用绝对位置的旋转得到相对位置的效果。内积推导：q_m = R(mθ)q，k_n = R(nθ)k，则 q_m·k_n = q^T R(mθ)^T R(nθ) k = q^T R((n−m)θ) k，其中用到 R(α)^T = R(−α) 与旋转复合时角度相加。高维时 d 维分成 d/2 组、每组频率 θ_i 不同，整体为块对角旋转矩阵，内积为各组内积之和，每组只依赖相对距离。频率沿用正弦编码的几何级数：低维组转得快、感知近距离，高维组转得慢、感知远距离。远程衰减指 |m−n| 越大时各频率的 cos 项越相互抵消、内积在平均意义上越小，是统计趋势而非严格单调。只旋转 Q、K 不旋转 V，因为位置只需影响注意力权重（谁关注谁），V 是被聚合的内容本身，旋转会污染内容表示。实现上不构造大矩阵，用逐元素公式 x·cos + rotate_half(x)·sin，其中 rotate_half 将每对 (x_2i, x_2i+1) 变为 (−x_2i+1, x_2i)，cos/sin 按位置与频率预计算缓存。RoPE 出自 RoFormer（Su 等，2021），是 LLaMA、Qwen、Mistral 等主流 decoder-only 模型的标配；DeepSeek 的 MLA 仅对一小部分维度做 RoPE（decoupled RoPE），其余维度不带位置编码以便压缩 KV cache。RoPE 不保证无限外推，长上下文还需位置插值、NTK-aware scaling、YaRN 等扩展手段。另一条路线是 ALiBi：直接给注意力分数加与距离成正比的惩罚偏置。

易错点：说 RoPE 作用在 V 上；说 RoPE 天然支持无限长上下文；正弦公式第二个指数误写为 2i+1。

---

## Q4. 什么是 self-attention？

（待补充）

## Q5. Transformer 为何使用多头 multi-head attention？

（待补充）

## Q6. Transformer 为什么 Q 和 K 使用不同的权重矩阵生成？

（待补充）

---

## Q7. 为什么在进行 softmax 之前需要对 attention 进行 scaled（为什么除以 √d_k）？

为了防止点积过大导致 softmax 饱和、梯度消失。

推导：假设 q、k 的每个分量（向量中的单个数字，d_k 为分量个数）独立、均值 0、方差 1。每一项 q_i k_i 的均值为 E[q_i]·E[k_i] = 0；方差为 E[(q_i k_i)²] − (E[q_i k_i])²，其中 E[q_i²] = Var(q_i) + (E[q_i])² = 1，同理 E[k_i²] = 1，由独立性 E[q_i²k_i²] = E[q_i²]·E[k_i²] = 1，故 Var(q_i k_i) = 1。点积 q·k 是 d_k 个这样的乘积之和，独立随机量求和方差相加，故点积均值 0、方差 d_k，典型量级为标准差 √d_k。d_k=64 时典型大小 ±8，出现 ±16、±24 并不罕见。

不缩放的后果：分数过大时 softmax 分布极端尖锐、近似 one-hot。例如分数 [2, 0, 0] 的权重约为 [0.79, 0.11, 0.11]，分布较软；分数 [24, 0, 0] 的权重约为 [1.0, 0, 0]，分布定死。此时分数微小变化几乎不改变权重，梯度约等于 0，Q、K 收不到调整信号，注意力模式冻结在初始化状态，训练不动。

除以 √d_k 后方差回到 1，分数落在 ±3 以内的合理区间，softmax 处于梯度健康的区域；且分数量级与维度脱钩，换模型规模或头宽时训练保持稳定。

补充说明：推导中的「分量均值 0、方差 1」是原论文脚注的假设。实际直接初始化的是权重矩阵 W_Q、W_K 而非 q、k 本身；Xavier 等初始化方法以保持各层激活方差约为 1 为设计目标，配合 LayerNorm，训练开始时 q、k 分量近似满足该假设。

追问点：是防 softmax 饱和导致的梯度消失，不是防梯度爆炸；模型无法靠自己把 W_Q、W_K 学小来补偿，因为初始化时梯度已接近 0，必须在结构上先缩放；缩放不是唯一办法，初始化时把 Q/K 投影方差多除一个 d 也可达到同样效果，T5 即不做此缩放。

---

## Q8. 在计算 attention score 的时候如何对 padding 做 mask 操作？

（待补充）

## Q9. 为什么在进行多头注意力的时候需要对每个 head 进行降维？

（待补充）

## Q10. 大概讲一下 Transformer 的 Encoder 模块？

（待补充）

## Q11. 为何在获取输入词向量之后需要对矩阵乘以 embedding size 的开方？意义是什么？

（待补充）

## Q12. 简单讲一下 Transformer 中的残差结构以及意义。

（待补充）

## Q13. 为什么 Transformer 块使用 LayerNorm 而不是 BatchNorm？LayerNorm 在 Transformer 的位置是哪里？

（待补充）

## Q14. 简答讲一下 BatchNorm 技术，以及它的优缺点。

（待补充）

## Q15. 简单描述一下 Transformer 中的前馈神经网络？使用了什么激活函数？相关优缺点？

（待补充）

## Q16. Encoder 端和 Decoder 端是如何进行交互的？

（待补充）

## Q17. Decoder 阶段的多头自注意力和 Encoder 的多头自注意力有什么区别？（为什么 Decoder 自注意力需要进行 sequence mask）

（待补充）

## Q18. Transformer 的并行化体现在哪个地方？Decoder 端可以做并行化吗？

（待补充）

## Q19. Transformer 训练的时候学习率是如何设定的？Dropout 是如何设定的，位置在哪里？

（待补充）

## Q20. 为什么使用 KV cache？

（待补充）
