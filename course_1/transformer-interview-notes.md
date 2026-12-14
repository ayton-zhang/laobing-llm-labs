# Transformer 面试题笔记

题目来源：`course_1/Transformer Interview.docx`（共 20 题）。每题练完后，将讨论中确认的得分点与疑难点结构化整理于此（核心答案 / 细节与推导 / 疑难点 / 易错点），语言为书面整理版；未练到的题目先保留题面，答案待补充。

---

## Q1. 你对 Transformer 有了解吗？

### 核心答案

Transformer 是 2017 年论文《Attention Is All You Need》提出的序列建模架构，核心主张是完全抛弃 RNN 和 CNN，只用注意力机制做序列转导。

它解决两个问题。一是长距离依赖：任意两个 token 通过一层注意力直接相连，信息路径长度为常数；RNN 必须逐步传递，距离越远越容易遗忘。二是并行训练：所有位置可以同时计算；RNN 必须等前一步算完才能算下一步，无法并行。

代价是注意力对序列长度为二次复杂度 O(n²·d)，序列越长计算越贵。

后来它分化出三条路线：Encoder-only（如 BERT，擅长理解）、Decoder-only（如 GPT、LLaMA，擅长生成，是当前大模型主流）、Encoder-Decoder（如 T5 和原版翻译模型）。

### 疑难点

- 本题得分点不在结构细节（那是 Q2），在「解决了什么问题、代价是什么、后来分化成什么」：出处、长距离依赖与并行、二次复杂度代价、三条路线，四块缺一不可。

### 易错点

- 只讲好处不讲代价。
- 一上来只讲 GPT/大模型，不讲原版 Encoder-Decoder。
- 把 Encoder 输出说成「压成一个固定长度向量」——那是旧 seq2seq 的做法，Transformer 的 Encoder 输出是每个源位置一个向量组成的序列。

---

## Q2. 谈谈你对 Transformer 架构的理解？

### 核心答案

原版是 Encoder-Decoder 结构，两边各堆 N=6 层，d_model=512、h=8 个头、d_k=d_v=64、FFN 中间维 d_ff=2048。输入先做 embedding 并乘 √d_model，再加位置编码。

Encoder 每层两个子层：多头自注意力（双向，每个位置可见全句）+ 前馈网络 FFN，每个子层外包残差连接和 LayerNorm。Decoder 每层三个子层：带掩码的多头自注意力（只能看已生成部分）、Encoder-Decoder 注意力（cross-attention）、FFN，同样带残差和 LayerNorm。最后过线性层加 softmax，输出词表上的概率分布。原版的输入 embedding、输出 embedding 和输出投影共享同一份权重。

Cross-attention 的分工：Q 来自 Decoder，K、V 来自 Encoder 的最终输出。即 Decoder 拿自己的 Q 去「查」Encoder 的 K、V，这是两个模块交互的方式。

### 细节：多头形状链与 W_O

X 为 (B, T, d_model)，先乘 W_Q、W_K、W_V 得到 Q、K、V，仍为 (B, T, d_model)；每个 reshape 成 (B, T, h, d_head)，转置为 (B, h, T, d_head)，各头独立计算 (T, T) 注意力矩阵，输出 (B, h, T, d_head)；转置回 (B, T, h, d_head)，拼接为 (B, T, d_model)；最后乘输出投影矩阵 W_O（d_model × d_model）融合各头信息，再送入残差。拆分发生在 Q、K、V 投影之后，每个头有自己的一份 W_Q、W_K、W_V 切片，学的是不同的关注方式，而不是把 X 平均切开分给各头。

W_O 与词表投影的区别：W_O 位于每处多头注意力内部（Encoder 自注意力、Decoder masked 注意力、cross-attention 各有一份），作用是融合各头输出，维度不变；词表投影位于整个模型最后，Decoder 最后一层输出过 final LayerNorm 后，乘 (d_model × 词表大小) 矩阵得到每个词的分数，再 softmax，原版该矩阵与输入 embedding 共享权重。

### 疑难点

- Decoder 第三个子层是 FFN，不是又一个多头注意力（讨论中说错过，已纠正）。
- Cross-attention 的 Q 来自 Decoder、K/V 来自 Encoder，不要记反（讨论中记反过，已纠正）。
- 拼接之后还有 W_O 融合各头，容易漏掉；W_O 与最后的词表投影是两个不同的矩阵。

### 易错点

- Decoder 子层数记错（三个：masked 注意力、cross-attention、FFN）。
- Cross-attention 的 Q、K、V 来源记反。
- 忘了拼接后的 W_O，或把 W_O 与词表投影混为一谈。

---

## Q3. 什么是 positional encoding？有哪些计算公式？意义和优缺点？（含 RoPE）

### 核心答案：为什么需要位置编码

自注意力本身对输入顺序不敏感：打乱 token 顺序，输出只是跟着打乱（置换等变），因此必须额外注入位置信息，这就是位置编码。

### 正弦位置编码（原版）

给每个位置 pos 生成固定向量，加到 embedding 上：

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

结构要点：

- 维度两两分组，i 是对的编号：第 i 对为维度 2i（偶数维，写 sin）与 2i+1（奇数维，写 cos）。sin 放偶数维、cos 放奇数维只是原论文约定，互换等价（相位差四分之一圈，后续线性层可适应）；关键是成对、共享频率、一个 sin 一个 cos。
- 两个公式分母的指数同为 2i：第 2i 维与第 2i+1 维共享同一频率 ω_i = 1/10000^(2i/d_model)，合起来是 (sin(pos·ω_i), cos(pos·ω_i))，如同一个二维指针随位置旋转。若第二个指数写成 2i+1，这一对频率对不上，指针散架，相对位置的线性变换性质也不成立。
- 旋转速度：位置每增加 1，指针转过的角度恰为 ω_i（弧度）。i 越大，分母越大，ω_i 越小，即每步转角越小、转满一圈（2π）所需位置数越多（周期 2π/ω_i），这就是「转得慢」。以 d_model=512 为例：i=0 时 ω=1，周期约 6.28 个位置；i=128 时 ω=0.01，周期约 628 个位置；最大的 i 周期约 6 万个位置。低维如秒针、高维如时针，合起来每个位置的编码互不相同。
- 相对位置可由线性变换表示，来源是和角公式：sin((pos+k)ω) = sin(posω)cos(kω) + cos(posω)sin(kω)，cos((pos+k)ω) = cos(posω)cos(kω) − sin(posω)sin(kω)。写成矩阵，[sin((pos+k)ω); cos((pos+k)ω)] = [[cos(kω), sin(kω)], [−sin(kω), cos(kω)]] · [sin(posω); cos(posω)]。变换矩阵只依赖偏移量 k、不依赖绝对位置 pos，模型由此能学到相对位置。该矩阵与 RoPE 的旋转矩阵同属一类。

优点：不用训练，值域有界于 [-1, 1]，相对位置可由线性变换表示。缺点：公式对任意长的位置都有定义，但训练时未见过的位置上层参数未必泛化得好，实际外推仍会掉点。另一种是可学习位置编码（BERT、GPT-2），简单但被最大长度硬性限制。

### RoPE（旋转位置编码，现代主流）

出自 RoFormer（Su 等，2021），是 LLaMA、Qwen、Mistral 等主流 decoder-only 模型的标配。它不往 embedding 上加向量，而是作用于每层注意力的 Q、K：将 Q、K 维度两两分组（i 仍是对的编号），每组为二维向量，对位置 m 的向量旋转角度 m·θ_i，其中 θ_i = 10000^(−2i/d)，旋转矩阵为：

R(mθ) = [[cos(mθ), −sin(mθ)],
         [sin(mθ),  cos(mθ)]]

机制要点：

- 被旋转的向量是 Q（或 K）自身的一对分量 (q_2i, q_2i+1)，其长度与初始角度由内容决定，旋转是在初始角度上再加 m·θ_i，最终角度 = 内容角度 + m·θ_i。这与正弦编码不同：正弦编码的 (sin(posω), cos(posω)) 本身是单位圆上的单位向量，夹角恰为 posω，sin(posω) 是向量的分量、不是角度。
- 内积只依赖相对距离。推导（二维一组，q 在位置 m、k 在位置 n、频率 θ）：q_m = R(mθ)q，k_n = R(nθ)k；内积写成矩阵形式 q_m·k_n = (R(mθ)q)^T(R(nθ)k) = q^T R(mθ)^T R(nθ) k；由 cos 偶、sin 奇得 R(mθ)^T = R(−mθ)；由旋转复合角度相加（R(a)R(b) = R(a+b)，可用和角公式逐元素验证）得 R(−mθ)R(nθ) = R((n−m)θ)。故 q_m·k_n = q^T R((n−m)θ) k，m 与 n 单独消失，只剩相对距离 n−m——用绝对位置的旋转得到相对位置的效果。高维时 d 维分成 d/2 组、每组频率 θ_i 不同，整体为块对角旋转矩阵，内积为各组内积之和，每组只依赖相对距离。
- 为什么必须分对：旋转是二维操作，标量无法旋转；把位置编码成旋转角度，必须把 d 维拆成 d/2 个二维子空间，每对独立旋转，这是几何决定的。相邻配对 (0,1)、(2,3)… 只是约定（沿用正弦编码排布）；前半后半对应配对 (0, d/2)、(1, d/2+1)…（GPT-NeoX、HuggingFace 实现）数学等价，维度无天然顺序，全程一致即可。
- 频率沿用正弦编码的几何级数：低维组转得快、感知近距离，高维组转得慢、感知远距离；同频则转满一圈的位置与起点不可区分。远程衰减指 |m−n| 越大时各频率的 cos 项越相互抵消、内积在平均意义上越小，是统计趋势而非严格单调。
- 只旋转 Q、K 不旋转 V：位置只需影响注意力权重（谁关注谁），V 是被聚合的内容本身，旋转会污染内容表示。
- 实现：预先算好 cos、sin 两张表（cos_cached、sin_cached），形状均为（最大位置数，d/2），第 m 行第 i 列存 cos(mθ_i) / sin(mθ_i)，所有层共用，序列更长时再补算。表的列对应的是「对」，不是奇偶维度；每对的两个分量同时用到 cos 与 sin 两个值（如新 x0 = x0·cos(mθ) − x1·sin(mθ)，新 x1 = x0·sin(mθ) + x1·cos(mθ)），不存在「cos 管奇数维、sin 管偶数维」。逐元素公式为 x·cos + rotate_half(x)·sin，其中 rotate_half 将每对 (x_2i, x_2i+1) 变为 (−x_2i+1, x_2i)。HuggingFace 实现把表复制拼成 d_head 宽以配合其配对方式，信息量仍是 d/2。
- 边界：RoPE 不保证无限外推，长上下文还需位置插值、NTK-aware scaling、YaRN 等扩展手段。DeepSeek 的 MLA 仅对一小部分维度做 RoPE（decoupled RoPE），其余维度不带位置编码以便压缩 KV cache。另一条路线是 ALiBi：直接给注意力分数加与距离成正比的惩罚偏置。

实例（d=8，四对频率）：θ_0 = 1（约 6.28 个位置一圈）、θ_1 = 0.1（约 62.8）、θ_2 = 0.01（约 628）、θ_3 = 0.001（约 6283）。位置 1 时 cos 行 ≈ [0.540, 0.995, 0.99995, 1.00000]，sin 行 ≈ [0.841, 0.0998, 0.0100, 0.0010]；位置 10 时第 1 对角度为 1 弧度，与位置 1 时第 0 对相同——同一套角度在不同对上以不同速度重演，即多尺度。内容向量 (3, 4) 在位置 1：第 0 对旋转后约 (−1.75, 4.69)，方向大幅改变；第 3 对旋转后约 (2.996, 4.003)，几乎没动。

### 疑难点

- 两公式指数同为 2i 不是笔误：一对共享频率是设计核心。
- i 在正弦编码与 RoPE 中都是对的编号；区别在 sin/cos 的用法（写进向量 vs 作旋转系数）。
- cos/sin 表为 d/2 列是因每对共用一个 cos 与一个 sin 值，不是奇偶分组。
- 被旋转向量是内容分量对，不是 sin(pos)；sin(posω) 是分量不是角度。

### 易错点

- 正弦公式第二个指数误写为 2i+1；奇偶与 sin/cos 对应记反（偶数维 sin、奇数维 cos）。
- 说 RoPE 作用在 V 上；说 RoPE 天然支持无限长上下文。
- 把远程衰减说成严格单调递减。

---

## Q4. 什么是 self-attention？

### 核心答案

Self-attention 是 Q、K、V 全部来自同一个序列的注意力机制；与之相对，cross-attention 的 Q 与 K、V 来自不同序列（如 Decoder 查 Encoder）。

Q、K、V 的分工：Q 是「我在找什么」，K 是「我能提供什么、拿来与别人的 Q 匹配」，V 是「匹配上之后实际传递的内容」。同一词向量乘三个不同的权重矩阵 W_Q、W_K、W_V，得到这三个角色。

公式：Attention(Q, K, V) = softmax(QK^T / √d_k) V。步骤为：Q 与 K 内积得到相关性分数；除以 √d_k 缩放（见 Q7）；softmax 归一化为和为 1 的权重；按权重对所有位置的 V 加权求和，得到每个位置融合全句信息的新向量。

性质：任意两个位置直接相连，长距离依赖路径为常数；代价是对序列长度二次复杂度 O(n²·d)；本身对顺序不敏感（置换等变），因此需要位置编码（见 Q3）。

### 疑难点

- 权重算出后不是放大或缩小自身向量，而是按权重把所有位置的 V 向量加权求和；自身 V 只是其中一项（权重 α_ii）。若只是缩放自身向量，信息不在词间流动，注意力即失去意义（讨论中原答有此误，已纠正）。

### 易错点

- 把输出说成对自身向量的缩放。
- Q、K、V 分工说反（Q 找、K 供匹配、V 传内容）。
- 漏掉缩放或 softmax 步骤。

## Q5. Transformer 为何使用多头 multi-head attention？

### 核心答案

每个头学一种不同的关注模式，即词与词之间一种不同类型的关系，多个头并行表达多种关系。

单头不够的原因：一个头只有一个 softmax 权重分布（和为 1），只能表达一种关注方式。若一个词同时需要关注主语、前一个词与句末标点，单头只能把权重摊薄分给多处，信号互相稀释、表达不干净。

多头的做法：h 个头并行，每个头有自己的一套 W_Q、W_K、W_V 投影，把输入投到不同的低维子空间各自算注意力。研究可视化显示头确有功能分化：有的学句法关系（主谓搭配），有的学位置关系（盯前一个词），有的学指代关系（代词找先行词）。各头输出拼接后乘 W_O 融合（形状链见 Q2）。

### 细节

- 计算量不增加：每头维度降为 d_k = d_model/h，h 个头总计算量与一个全维度单头相当（降维原因详见 Q9）。
- 多头相当于集成，训练更稳定，个别头学废了还有其他头兜底。

### 疑难点

- 「学习不同特点」的说法太泛；准确表述是每个头学一种关注模式/关系类型，根源在单头只有一个 softmax 分布。

### 易错点

- 只说「多头效果更好」不讲单头的表达瓶颈。
- 以为多头计算量是单头的 h 倍（忽略每头降维）。

## Q6. Transformer 为什么 Q 和 K 使用不同的权重矩阵生成？

### 核心答案

三个理由：注意力不对称性、Q/K 角色分离、避免自关注偏置。

一、不对称性。「A 关注 B」不等于「B 关注 A」：如「小明把书给了他」，「他」需回头找「小明」，「他→小明」分数应高；「小明→他」分数可以很低。若 W_Q = W_K = W，则每个词 q_i = k_i，分数 S_ij = q_i·k_j = k_i·q_j = S_ji，分数矩阵被锁死为对称（S = X·W^T·W·X^T），模型无法表达方向性。用两个不同矩阵，S = X·W_Q^T·W_K·X^T 一般不对称。

二、角色分离。Q 是「我在找什么」，K 是「被查时我亮出的名片」，V 是「匹配成功后真正递过去的内容」。同一词作为查询者与被查者是两种身份，两个投影矩阵让模型分开学习，各自投到适合匹配的子空间。

三、自关注偏置。若 Q、K 同源同矩阵，词与自己的分数为 ||W·x_i||²，恒正且由柯西-施瓦茨不等式保证量级不小于与他人分数的几何平均，注意力天然偏向自身。分开投影后 q_i 与 k_i 是不同向量，自关注强度由模型自己决定。

工程上，cross-attention 的 Q 来自 Decoder、K 来自 Encoder，来源不同，本就必须分开投影。

### 疑难点

- 数学版表述（对称矩阵、柯西-施瓦茨）不易懂时，用方向例子讲：同一矩阵使 Q1·K2 = K1·Q2，两个方向分数被迫相等。
- K 与 V 易混：K 决定「要不要关注我」（匹配用），V 决定「关注我之后你拿到什么」（内容用）。讨论中曾把 K 的角色误标为 V，已纠正。

### 易错点

- 只答「论文这么做的」。
- 把 K、V 角色说反或混为一谈。

---

## Q7. 为什么在进行 softmax 之前需要对 attention 进行 scaled（为什么除以 √d_k）？

### 核心答案

为了防止点积过大导致 softmax 饱和、梯度消失。除以 √d_k 后点积方差回到 1，分数落在合理区间，softmax 处于梯度健康的区域；且分数量级与维度脱钩，换模型规模或头宽时训练保持稳定。

### 推导

假设 q、k 的每个分量（向量中的单个数字，d_k 为分量个数）独立、均值 0、方差 1。每一项 q_i k_i 的均值为 E[q_i]·E[k_i] = 0；方差为 E[(q_i k_i)²] − (E[q_i k_i])²，其中 E[q_i²] = Var(q_i) + (E[q_i])² = 1，同理 E[k_i²] = 1，由独立性 E[q_i²k_i²] = E[q_i²]·E[k_i²] = 1，故 Var(q_i k_i) = 1。点积 q·k 是 d_k 个这样的乘积之和，独立随机量求和方差相加，故点积均值 0、方差 d_k，典型量级为标准差 √d_k。d_k=64 时典型大小 ±8，出现 ±16、±24 并不罕见。

不缩放的后果：分数过大时 softmax 分布极端尖锐、近似 one-hot。例如分数 [2, 0, 0] 的权重约为 [0.79, 0.11, 0.11]，分布较软；分数 [24, 0, 0] 的权重约为 [1.0, 0, 0]，分布定死。此时分数微小变化几乎不改变权重，梯度约等于 0，Q、K 收不到调整信号，注意力模式冻结在初始化状态，训练不动。

### 疑难点

- 「分量」即向量中的单个数字，d_k 是分量个数；点积是对应分量相乘再求和。
- 推导中「分量均值 0、方差 1」是原论文脚注的假设。实际直接初始化的是权重矩阵 W_Q、W_K 而非 q、k 本身；Xavier 等初始化方法以保持各层激活方差约为 1 为设计目标，配合 LayerNorm，训练开始时 q、k 分量近似满足该假设。
- 缩放除的是 √d_k（每头维度），不是 √d_model；Transformer 永远是多头，d_k=64。

### 追问点 / 易错点

- 是防 softmax 饱和导致的梯度消失，不是防梯度爆炸。
- 模型无法靠自己把 W_Q、W_K 学小来补偿，因为初始化时梯度已接近 0，必须在结构上先缩放。
- 缩放不是唯一办法：初始化时把 Q/K 投影方差多除一个 d 也可达到同样效果，T5 即不做此缩放。

### 后续复习：为什么方差可以相加，缩放时为何要平方？

学习 Q12 后回顾 Q7 时，学生追问独立随机量的方差为何能直接相加，以及缩放对方差的影响。将均值与方差的运算规则区分开：

- 期望具有线性性：E[X+Y]=E[X]+E[Y]，不要求独立。
- 方差的一般求和公式为 Var(X+Y)=Var(X)+Var(Y)+2Cov(X,Y)。独立意味着协方差为零（假设二阶矩存在），因此此时方差可以直接相加；零协方差已经足够，不一定必须独立。
- Var(aX)=a²Var(X)，因为方差是随机量相对其均值的偏差平方的期望，乘常数 a 后偏差也乘 a，平方后因子变为 a²。

回到 Attention Score，令 Z 为 d_k 个独立乘积之和，在各乘积均值 0、方差 1 的简化假设下，Var(Z)=d_k。若乘缩放系数 a=1/sqrt(d_k)，则 Var(aZ)=a²d_k=1。因此除以平方根而不是直接除以 d_k，是为了将方差归一到 1，而不是使均值归一。学生在复习推导后表示理解。

补充准确性说明：上述单位方差结论是基于简化统计假设的解释，并不保证实际模型每个头的 score 方差严格为 1；d_k 是实际 Key/Query 单头维度，64 只是原版 Transformer Base 的配置，并非所有 Transformer 的固定头维度，也存在单头注意力。

---

## Q8. 在计算 attention score 的时候如何对 padding 做 mask 操作？

### 核心答案

Batch 中不同长度的序列通常需要 padding 至统一长度。tokenizer 通常返回 attention_mask，形状为 (B, T)，其中 1 表示真实 token，0 表示 PAD。注意力计算时，必须防止真实 Query 将权重分配给 PAD Key，否则 PAD 对应的 V 会参与加权聚合，同时占用 softmax 的概率质量。

设 self-attention 的 scores = QK^T / √d_k，形状为 (B, H, T, T)，倒数第二维为 Query 位置（行），最后一维为 Key 位置（列）。先构造 is_pad = (attention_mask == 0)，True 表示需屏蔽，再扩展为 (B, 1, 1, T)，广播至所有 head 和 Query。softmax 前，将 PAD Key 对应的 scores 整列填为 −∞；沿最后一维做 softmax 后，在存在有效 Key 的行中，PAD Key 权重为 0。注意不能仅将被屏蔽的 scores 填成 0，因为 exp(0)=1，仍会分到权重。最终注意力输出为 weights @ V。

Encoder 的自注意力使用源序列的 Key padding mask；Decoder 的自注意力同时使用目标序列的 Key padding mask 和 causal mask，后者屏蔽主对角线上方的未来位置；cross-attention 则根据 Encoder 源序列的 PAD 位置屏蔽 Key，Query 和 Key 的长度可以不同。

### 细节：矩阵示例与 PyTorch 实现

以右侧 padding 的序列 [我, 爱, 猫, PAD1, PAD2] 为例，以下矩阵中 1 表示屏蔽，0 表示允许，行表示 Query、列表示 Key。

```text
Key padding mask          Causal mask               合并后的 mask（OR）
0 0 0 1 1                 0 1 1 1 1                 0 1 1 1 1
0 0 0 1 1                 0 0 1 1 1                 0 0 1 1 1
0 0 0 1 1                 0 0 0 1 1                 0 0 0 1 1
0 0 0 1 1                 0 0 0 0 1                 0 0 0 1 1
0 0 0 1 1                 0 0 0 0 0                 0 0 0 1 1
```

Key padding mask 屏蔽 PAD 所在的整列：同一个样本中的所有 Query 都不能读取相同的 PAD Key。Causal mask 才是随 Query 行的位置变化的：第 i 个 Query 只能看到不晚于自身的位置。

```python
import torch

# 右侧 padding 的教学示例；Q/K/V 已经完成多头投影。
# Q, K: [B, H, T, d_k]；V: [B, H, T, d_v]
attention_mask = torch.tensor([[1, 1, 1, 0, 0]], device=Q.device)
T = Q.shape[-2]
scores = Q @ K.transpose(-2, -1) / (Q.shape[-1] ** 0.5)
# scores: [B, H, T, T]，行是 Query，列是 Key

is_pad = attention_mask == 0  # [B, T]，True 表示 PAD
key_mask = is_pad[:, None, None, :]  # [B, 1, 1, T]

# Decoder causal mask：屏蔽上三角，不包含主对角线。
# 若为 Encoder 双向自注意力，则只使用 key_mask。
causal_mask = torch.ones(T, T, dtype=torch.bool, device=Q.device).triu(1)
causal_mask = causal_mask[None, None, :, :]  # [1, 1, T, T]
combined_mask = key_mask | causal_mask  # [B, 1, T, T]

# softmax 前屏蔽 scores；mask 自动广播至所有 head。
masked_scores = scores.masked_fill(combined_mask, float('-inf'))

# 示例中的右侧 PAD 且存在真实 token，各行都有有效 Key。
# 通用实现额外处理全屏蔽行（如左侧 PAD + causal mask）：
# 先为全屏蔽行临时提供有限分数，避免普通 softmax 产生 NaN；
# softmax 后把这些行恢复为全零权重。
all_masked = combined_mask.all(dim=-1, keepdim=True)
safe_scores = masked_scores.masked_fill(all_masked, 0.0)
weights = torch.softmax(safe_scores, dim=-1)
weights = weights.masked_fill(all_masked, 0.0)

# 可选：清零 PAD Query 对应的整行权重。
# 通常可以省略，只要后续各层和下游均正确处理 PAD。
query_mask = is_pad[:, None, :, None]  # [B, 1, T, 1]
# weights = weights.masked_fill(query_mask, 0.0)

out = weights @ V  # [B, H, T, d_v]
```

例如 softmax 后的最后两行可以是 [0.3333, 0.3333, 0.3333, 0, 0] 和 [0.6652, 0.0900, 0.2447, 0, 0]。这说明 PAD Query 自己还可能读取真实 token，但 PAD Key 已经没有任何权重。若选择 Query 行清零，则这两行都变成 [0, 0, 0, 0, 0]，乘 V 后的本次注意力加权输出为零（不代表经过输出投影、残差等后整个 token 隐状态必为零）。

### 疑难点：本次陪练中实际卡住的地方（按理解过程记录）

#### 1. 同一个 PAD token 在 Q 和 K 中都是假的，为什么只 mask Key？

最初已能正确写出 `is_pad = attention_mask == 0`、`is_pad[:, None, None, :]`，也知道最后一维是 Key。但真正没有想通的是：「只要这个 token 是被 padding 的，那它就是个假的呀。那 Query 和 Key 的相对应的位置应该都处理掉才对啊。」因此反复追问为什么不同时屏蔽倒数第二维和最后一维。这里不是不会写代码，而是默认了同一个 PAD 位置作为 Q、K 时应该对称处理。

突破点是把「无效位置」和「影响其他有效位置的计算」区分开。scores[i, j] 是第 i 个 Query 读取第 j 个 Key 的分数；softmax 沿 j 逐行独立计算，out[i] = Σ_j weights[i, j]·V[j]。屏蔽第 j 列，是切断所有 Query 读取 PAD 内容的路径；屏蔽第 i 行，是取消 PAD Query 自身的聚合。两个操作不是同一件事。

一个具体反例：暂不考虑 causal mask，tokens = [我, 来了, PAD]，假设 V 分别是 10、20、999（标量仅用于简化演示，真实 V 是向量）。Key mask 后的三行权重分别为 [0.8, 0.2, 0]、[0.3, 0.7, 0]、[0.5, 0.5, 0]，乘 V 得到 12、17、15。第三行虽然是假的 Query 却得到非零结果 15，但删除第三行后，前两个结果仍为 12、17。反过来，如果没有屏蔽第三列，则 999 可能进入前两个有效 Query 的输出。无效的信息提供者必须被隔离，无效的信息接收者自身的输出则可忽略。

#### 2. 为什么 padding mask 是整列，而不是每个 Query 自己独有的 mask？

学生已经知道 causal mask 屏蔽不含对角线的上三角、padding mask 屏蔽 PAD 列，但随后仍追问：「应该是某个 Query 它自己独有的 mask 掉，对吧？」实际是将 causal mask 的逐行变化逻辑套用到了 padding mask 上。这也是用文字反复解释后依然不直观的原因。

真正理解的节点是把上面的「我、爱、猫、PAD1、PAD2」矩阵画出来，对比 Key padding mask 的五行完全相同、causal mask 的每行可见范围逐步扩大。PAD1 是不是 PAD 与谁在查询无关，所以所有 Query 都禁止读取第 4、5 列；但「猫」是不是未来位置，与当前 Query 是「我」还是「猫」有关。也就是说，padding mask 是样本的 Key 位置属性，causal mask 是 Query-Key 之间的位置关系。两者 OR 后，每行的最终可见范围才会不同。

这也解释两个 `None` 的真实含义：`is_pad[:, None, None, :]` 的 Query 维长度为 1，不是只处理一个 Query，而是在广播时把同一份 PAD 列列表应用到所有 Query 行；`is_pad[:, None, :, None]` 则沿 Key 维广播，选中 PAD Query 的整行。学生在看到行列矩阵后明确表示理解了这个区别。

#### 3. 为什么 causal mask 能在 softmax 前做，而 PAD Query 的行清零却放在 softmax 后？

学生明确知道 causal mask 在 softmax 前发挥作用，因此追问：「这个不能也在 softmax 计算之前算吗？」疑问是为什么不能将 Query mask 与 Key padding mask、causal mask 一起施加到 scores 上。

对照两种情况：普通 softmax([2, 1, −∞]) ≈ [0.7311, 0.2689, 0]，尚有有效 Key 可分配权重；普通 softmax([−∞, −∞, −∞]) 则得到 NaN，因为归一化分母无有效概率质量。若将一整行 score 填 0，反而会得到均匀权重 [1/3, 1/3, 1/3]。真正的矛盾是普通 softmax 要求输出权重和为 1，而丢弃 PAD Query 的目标是整行权重和为 0。

因此教学代码先做 Key/causal score mask，再做 softmax，最后可选地将 PAD Query 的 weights 整行填 0，也可在乘 V 后清零对应的加权输出。并非 Query mask 在原理上只能放在 softmax 后；可在计算前跳过无效 Query，或使用能处理全屏蔽行的安全 softmax。若左侧 padding 与 causal mask 结合产生全屏蔽行，或样本全为 PAD，则还需像上方代码那样避免 NaN，不能单靠事后忽略输出。

#### 4. 完整代码第 8 步是可选的，为什么实际甚至不清零 PAD Query？

最后一个专门追问：「一般来说其实不进行第八步的操作，那为什么就可以不做呢？……Padding 的 Query 其实不处理是为什么？」这与第 3 点不同：已经理解如何在 softmax 后清零，现在要理解为何清零本身可以省略，而不是寻找另一种清零方法。

在单层中，PAD Query 的非零输出只对应它自身的行，不会改变真实 Query 的加权求和。到了下一层，该 PAD 隐状态的确会重新参与 Q/K/V 投影，但其 Key 列再次被 mask，真实 Query 无法读取该位置对应的 V。标准 LayerNorm、FFN 和残差连接均逐 token 处理，故不会额外把 PAD 信息混入真实位置。只要每层均正确屏蔽 PAD Key，最终 loss 忽略无效监督目标，pooling 等下游聚合也排除 PAD（且没有其他未受 mask 约束的跨 token 运算），就不要求 PAD 隐状态本身为零。

本题最终应掌握的判断原则：无效 token 不一定必须是零向量；真正需要保证的是切断它对有效计算结果的影响。Key mask 是为保护真实 Query 的信息聚合；Query 清零是额外清理无效输出。前者是必要的，后者在上述条件下可选。

#### 术语澄清（不是学生的知识性错误）

讨论中学生指出 Value 与 score 的表述容易产生歧义，并确认究竟指哪个张量。记录时明确区分：scores 是缩放后的 QK^T（每个 Query-Key 对一个标量）；weights 是 softmax 后的权重；V 是每个 Key 对应的内容向量。上面的 10、20、999 是为演示独立行计算而使用的一维 V，不是 score。

### 易错点

- 把 padding mask 施加在 Query 维度而遗漏 Key 维度，或认为标准 padding mask 会自动清零 PAD Query 输出。
- 把 causal mask 的方向说反：保留下三角及对角线，屏蔽不含主对角线的上三角。
- 把 score 填为 0 误认为 attention weight 会变为 0；把普通 softmax 的全 −∞ 行误认为全零行。
- 混淆布尔 mask 的约定：本例 tokenizer 1=有效，而 masked_fill 的 True=屏蔽。不同 API 的布尔 mask 语义可能相反（如 PyTorch scaled_dot_product_attention 的布尔 attn_mask 为 True=允许参与注意力），需按接口核对。
- 认为只要 mask 过一次就足够；后续层仍需防止有效 Query 读取 PAD Key。Attention mask 也不能替代 loss mask 或 pooling mask。

---

## Q9. 为什么在进行多头注意力的时候需要对每个 head 进行降维？

### 核心答案

在标准多头注意力中，通常取 d_k = d_v = d_model/h（原版 Transformer：512/8=64）。各头利用独立的投影参数和注意力分布学习不同的低维表示，拼接后总宽度仍为 d_model，再经 W_O 融合并与输入进行残差连接。这样在获得多头表达能力的同时，将主要矩阵乘法的计算量及投影参数量控制在与全维度单头相近的水平。每头都取完整的 d_model 并非数学上不可行，但会增加计算与参数开销。

### 细节：计算量、参数量及形状

以 d_model=d=512、h=8、序列长度 T 为例，忽略 batch、偏置及常数因子，且设每头 Q/K/V 维度相同：

| 比较项 | 全维单头 | 标准多头 | 每头均为全维的多头 |
| --- | --- | --- | --- |
| head 数量 | 1 | 8 | 8 |
| 每头维度 | 512 | 64 | 512 |
| 拼接宽度 | 512 | 512 | 4096 |
| QK^T 点积计算量级 | 512T² | 8×64T²=512T² | 4096T² |
| weights @ V 计算量级 | 512T² | 512T² | 4096T² |
| Q/K/V 投影参数量 | 3d² | 3d² | 3hd² |
| W_O 参数量（恢复到 d 维） | d² | d² | hd² |
| 注意力分数元素数 | T² | 8T² | 8T² |

主要矩阵乘法：标准多头的注意力计算量为 O(h·T²·(d/h))=O(T²d)，投影计算量为 O(Td²)，投影参数量合计 4d²（不含偏置）。若每个 head 都为 d 维，拼接宽度是 hd，以上主要矩阵乘法与投影参数量均增至原来的 h 倍。注意：标准多头仍然有 h 份 T×T 分数矩阵，显式存储和 softmax 开销与单头不完全相同，不能将「主要矩阵乘法量相当」误说成所有计算和显存都完全相同。实际实现也可能通过融合算子避免显式物化分数矩阵。

### 疑难点：本次陪练中的实际理解与纠正

#### 1. 一开始把「降维」理解为除以 √d_head，误以为与 Q7 重复

学生看到题目后首先问：「降维是说的是除以根号下 D head 的这个操作吗？……是不是意味着和第七题其实是一个题？」需要区分 scaling 与每头低维投影：Q7 是在 QK^T 得到的 score 上除以 √d_k，改变数值尺度，不改变任何张量的形状；Q9 是在 Q/K/V 投影时将各头的输出宽度设计为 d/h，而不是每头使用 d 维。例：512 维输入、8 个 head、每头 64 维，随后各头 scores 除以 √64=8，而每个头的 scores 形状仍为 [B,T,T]。两者目的分别是数值稳定和资源开销控制。

#### 2. 误认为每个 head 都用 512 维，就必然学到相同的特征并重复计算

学生能正确联系 Q5，说出各头可能学习位置、句法、语义等不同关系，并指出计算资源问题；但进一步推断如果每头都用完整 512 维，就会学类似的东西、没有区分。关键纠正：不同 head 即使都为 512 维，只要拥有独立的 W_Q、W_K、W_V，仍然可以学习不同的映射和注意力分布。全维多头不必然冗余，降维也不保证各头一定形成明确或互不重叠的语义分工。真正可量化的代价是主要矩阵乘法和投影参数量增加 h 倍，而不是各头必然重复。用上表中 8×64 与 8×512 的对照即可解释为什么常采用低维设计。

#### 3. 把个别 head 的梯度问题与降维理由联系在一起

学生认为个别 head 学习失败或梯度出问题时，其余 head 仍可学习一些特征。这可以作为多头结构可能具有冗余性或鲁棒性的直觉，但不是降维的依据，也不保证个别 head 的梯度问题一定不影响其他 head（共享输入、输出投影和训练目标）。应优先回答计算与参数预算，以及拼接后宽度维持 d_model。多头的潜在鲁棒性与每头取多少维是两个不同问题。

#### 4. 追问验证：每个 head 是否只能读取原始 embedding 中对应的 64 个分量？

这部分学生回答正确：先通过 W_Q/W_K/W_V 进行投影，再 reshape/view 拆头，而非直接切原始 embedding。以 Q 为例，按行向量约定，X 为 [B,T,512]，W_Q 为 [512,512]，Q = X @ W_Q 仍为 [B,T,512]。将 W_Q 按输出列分为 8 个 [512,64] 的参数块，各头相当于 Q_i = X @ W_Q_i；第一头的每个输出分量都可以依赖 X 的全部 512 个输入分量，而不是只依赖原始 embedding 的前 64 个分量。

```python
# X: [B, T, 512]，W_Q/W_K/W_V: [512, 512]
B, T, d_model = X.shape
h = 8
d_head = d_model // h
assert d_model % h == 0

Q = X @ W_Q
K = X @ W_K
V = X @ W_V

# [B,T,512] -> [B,T,8,64] -> [B,8,T,64]
Q = Q.reshape(B, T, h, d_head).transpose(1, 2)
K = K.reshape(B, T, h, d_head).transpose(1, 2)
V = V.reshape(B, T, h, d_head).transpose(1, 2)

# 各 head 独立完成注意力；此处省略 mask。
scores = Q @ K.transpose(-2, -1) / (d_head ** 0.5)
weights = scores.softmax(dim=-1)
heads = weights @ V  # [B,8,T,64]

# 拼接并用 W_O 融合；W_O: [512,512]
concat = heads.transpose(1, 2).reshape(B, T, d_model)
out = concat @ W_O  # [B,T,512]，与 X 的维度匹配
```

需要记住，view/reshape 只重新组织已有元素，不丢弃数据；真正的低维投影是各头对应的 512×64 权重块所完成的线性映射。整个融合投影仍是 512→512，并非把整体输入压缩成 64 维。

#### 5. 最后补充：不降维的多头也可以通过 W_O 做残差连接

标准设计下，8×64=512，拼接后 W_O 为 512×512；若每头均为 512 维，拼接后宽度为 4096，可通过 4096×512 的 W_O 恢复到模型维度，并非因为不能进行残差连接所以必须降维，而是更大的输出投影会进一步增加参数量和计算量。

### 易错点

- 将每头降维与除以 √d_k 的数值缩放混为一谈。
- 把每头低维投影说成直接切割原始 embedding，或认为 view/reshape 本身执行了信息压缩。
- 把不同头的功能分化归因于降维，或者断言不降维时各头必然重复。
- 认为多头一定能解决梯度问题，或把鲁棒性当作降维的核心原因。
- 忽略 W_O 的参数与输出维度，或说标准多头的所有计算量和显存与单头完全相同。

---

## Q10. 大概讲一下 Transformer 的 Encoder 模块？

### 核心答案

原版 Transformer 的 Encoder 接收 token embedding（乘 √d_model）与 positional encoding 相加后的输入，堆叠 N=6 个结构相同、参数通常独立的 Encoder layer。每层由 Multi-Head Self-Attention（双向注意力，按需要屏蔽 PAD Key，而非使用 causal mask）和 Position-wise Feed-Forward Network（FFN）两个子层组成。原版每个子层采用 Post-LN：先将子层输出与该子层输入做残差相加，再 LayerNorm（训练时残差分支上还有 dropout）。原版 d_model=512、h=8、每头 64 维、d_ff=2048。最终输出 [B,T_src,d_model] 的上下文隐藏状态序列，供 Decoder cross-attention 生成 K/V，不直接做词表投影。

### 细节：Post-LN 残差及 FFN

忽略 dropout，设 X 为当前 Encoder layer 的输入（第一层来自 embedding 与位置编码，后续层来自上一层输出）：

X₁ = LayerNorm(X + MHA(X))

X₂ = LayerNorm(X₁ + FFN(X₁))

三者形状均为 [B,T,d_model]。FFN(x) = ReLU(xW₁+b₁)W₂+b₂，W₁ 为 [512,2048]，W₂ 为 [2048,512]（按行向量约定）。升维、激活、降维均逐 token 执行。同一层的所有位置和样本共享一套 FFN 参数，但不同层通常独立。

```python
import torch.nn as nn

# 原版 Post-LN Encoder layer 的简化计算（省略 dropout）
# x: [B, T, 512]，mha 此处表示返回注意力输出的模块
x1 = norm1(x + mha(x))
ffn = nn.Sequential(
    nn.Linear(512, 2048),
    nn.ReLU(),
    nn.Linear(2048, 512),
)
x2 = norm2(x1 + ffn(x1))
# nn.Linear 对最后一维处理，所有 token 共享权重且可并行计算。
# 示例仅展示计算顺序；实际 ffn/norm/mha 在模块初始化时定义，
# 不在每次 forward 时重新创建。
```

### 疑难点：本次陪练中的实际理解与纠正

#### 1. Encoder 的最后到底要不要做词表投影？

学生准确描述了输入 embedding 与位置编码、Multi-Head Self-Attention → Add & Norm → FFN → Add & Norm 的顺序，但在最后犹豫：「最后再接一个对于投影的词表。不会接……还是应该还会计算出来一个投影词表吧。」这是 Encoder 与 Decoder 输出功能的混淆，不是对子层顺序的错误。

区分依据：Encoder 的任务是编码源序列，最终得到每个位置的上下文表示 [B,T_src,d_model]；Decoder 的 cross-attention 从这些表示投影出 K 和 V（Q 来自 Decoder）。原版翻译任务中，词表投影位于整个 Decoder 的输出端，形状从 [B,T_tgt,d_model] 变为 [B,T_tgt,vocab_size] 的 logits，随后可得到词表概率。Encoder-only 模型也可以按任务额外接 MLM 等词表预测头，但这是任务头，不是标准 Encoder layer 自带的结构。

#### 2. 为什么还需要 FFN？误将 Self-Attention 理解为纯线性运算

学生的原始逻辑：「self-attention 主要就是矩阵变换嘛，做的全是矩阵变换。那矩阵变换说白了就是线性运算……语言和语义之间的关系肯定不可能只是线性运算，所以又加了一个 FFN，提供一个非线性变换。」正确的部分是 FFN 的非线性激活增强特征表达能力；错误的是认为没有 FFN 的 Self-Attention 关于输入 X 是线性的。

用公式直接检查：Q=XW_Q，K=XW_K，V=XW_V，Attention(X)=softmax(QK^T/√d_k)V。固定权重矩阵的单次线性投影是线性的，但 QK^T 中两个因子都随 X 改变（双线性于 Q、K，关于 X 一般是二次的）；softmax 也是非线性函数，得到的注意力权重又依赖 X。即便对固定注意力权重 A，AV 关于 V 是线性的，也不能推出输入相关的 A(X)V(X) 关于 X 线性。

真正的分工是 Token Mixing 与 Channel Mixing：Self-Attention 通过随输入变化的权重跨 token 聚合上下文；FFN 则在每个位置内部混合特征通道，并通过中间层升维及激活函数进行非线性特征加工。以「我、爱、猫」为例，Attention 让三个位置互相读取信息，FFN 分别加工三个已经融合上下文的向量，不在它们之间直接传递信息。因此不能把两个子层的分工表述成「Attention 负责线性，FFN 负责非线性」。

#### 3. Add & Norm 中第二次残差究竟加的是哪个张量？

追问时学生答对了两个残差连接的来源：第一处是当前层输入 [B,T,d_model] 与 Attention 输出相加；第二处是第一处 Add & Norm 后的表示与 FFN 输出相加。唯一需明确的表述是 X₁ 必须表示第一次残差相加并经过 LayerNorm 之后的结果，而非只相加尚未归一化的结果。第一处的「原始输入」是当前 layer 的输入，不是所有 Encoder layer 都加最初 embedding。用上方两行 Post-LN 公式即可避免歧义。

#### 4. 追问验证：逐 token 计算是否意味着 FFN 为每个 token 分配独立参数？

学生正确回答使用同一套 W₁、W₂，并没有每个位置独立的参数。nn.Linear(512,2048) 和 nn.Linear(2048,512) 均对最后一维执行相同的映射，因此 [B,T,512] → [B,T,2048] → [B,T,512]，各位置独立计算、共享参数。共享的是同一层的映射，不是说不同 token 的输入/输出值相同，也不是说不同 Encoder layer 必须共享参数。此项是已掌握的验证点，不作为学生错误记录。

### 易错点与遗漏考点

- Encoder 输出上下文隐藏状态，不要把原版 Decoder 的词表投影误接在 Encoder 后面。
- 矩阵乘法不必然意味着整个映射是线性的：两个矩阵同时依赖输入时尤其要注意；Self-Attention 中还有 softmax。
- 原版 Post-LN 每个子层的残差加的是该子层自己的输入；第二处使用第一次 LayerNorm 后的结果。
- 初答遗漏了原版 6 层堆叠、独立层参数、512/8/2048 的维度配置，以及 Encoder 双向注意力和 Key padding mask，可作为面试时的补充得分点。

---

## Q11. 为何在获取输入词向量之后需要对矩阵乘以 embedding size 的开方？意义是什么？

### 核心答案

原版 Transformer 在 Encoder、Decoder 的输入 embedding 查表后、加入位置编码前执行 X=√d_model·E+PE。若 embedding 分量初始均值为 0、方差为 1/d_model，则乘 √d_model 后方差变为 1，与正弦位置编码的量级相近，避免训练初期较小的 token 内容表示被位置编码主导。权重共享时，这也允许输入端放大 embedding，而输出词表投影继续使用未经放大的共享权重。注意：论文第 3.4 节明确写出这一操作及权重共享，但未详细解释其动机；上述尺度平衡与输出 logits 控制是结合初始化方式得到的解释，并非作者在原文明确给出的推导。

### 细节：实际初始化依据与方差推导

Google Tensor2Tensor 的公开代码 `tensor2tensor/layers/modalities.py` 中可见 `tf.random_normal_initializer(0.0, hidden_dim**-0.5)`，即均值 0、标准差 1/√d 的正态初始化。本次核对的是公开实现，未核实 2017 年实验所使用的确切历史版本。记 d=d_model，则 E_ij~N(0,1/d)（这里 N 的第二个参数是方差，而非标准差）。

Var(√d·E_ij)=d·Var(E_ij)=d·(1/d)=1。

原版 d=512 时，初始 embedding 单分量标准差约 0.0442，乘 √512≈22.63 后为 1。正弦位置编码每对分量 sin²+cos²=1，所以其单分量的整体均方根为 1/√2≈0.707；两者缩放后量级接近。这里的 0.707 是均方根，不必然等同于对任意位置或频率分布计算的标准差。

```python
# 示意：按公开实现的初始化尺度进行 embedding scaling
import math
import torch.nn as nn

embedding = nn.Embedding(vocab_size, d_model)
nn.init.normal_(embedding.weight, mean=0.0, std=d_model**-0.5)
x = embedding(input_ids) * math.sqrt(d_model)
x = x + positional_encoding
# [B,T,d_model] -> [B,T,d_model]，仅改变数值尺度
```

### 疑难点：本次陪练中实际卡住的地方

#### 1. 首次接触该操作，不知道为什么要在 embedding 端乘 √d

学生初答明确表示完全不知道这个处理。需要先定位操作：不是 Q7 中对 attention score 除 √d_k，也不是 Q9 中每头低维投影，而是查表得到 E 后、加 PE 前放大 E。举例：若 E=[0.02,-0.04,0.03,0.01]，PE=[0.8,0.6,0.1,0.995]，不缩放时相加结果几乎由 PE 主导。注意这一数值例子只说明相对尺度现象，不表示实际初始化下所有 embedding 都必然小于 PE。

#### 2. 为什么能够假设 E 的初始化分布为 N(0,1/d)？

这是学生最重要的追问：「为什么假设它是这样的一个概率分布呢？为什么可以假设呢？原版在初始化的时候应该有说吧，但是怎么能假设成这个呢？」不能为了得到方差为 1 的结果反过来随意假定初始方差。必须区分论文事实、代码事实和理论解释：论文第 3.4 节给出 √d 缩放；Tensor2Tensor 公开代码的 normal initializer 给出 std=d**(-0.5)；从而方差为 1/d，后续方差推导成立。论文当年的确切实验代码版本未核实。正态分布本身并非必要条件；只要均值为 0、方差为 1/d，例如 U(-√(3/d),√(3/d))，同样能进行这一推导。PyTorch 的 nn.Embedding 默认初始化也未必符合此假设，不能不看实际初始化就套用公式。

#### 3. 为什么方差设为 1/d 能控制 embedding 的初始长度？

学生对平方范数的几行推导没有理解，因此单独拆解。L2 范数是向量长度：||e||₂=√(e₁²+…+e_d²)，平方后 ||e||₂²=Σ_i e_i²。根据方差定义 Var(e_i)=E[e_i²]−(E[e_i])²，由零均值及方差 1/d 得 E[e_i²]=1/d。再用期望的线性性质，E[||e||₂²]=E[Σ_i e_i²]=Σ_i E[e_i²]=d×(1/d)=1。此处不需要各分量独立，也不是说每次随机采样出的向量范数一定等于 1，更不是直接证明 E[||e||₂]=1。

直觉：向量维度从 64 增到 512、1024 时，每个分量平方的期望相应从 1/64 降为 1/512、1/1024，所有分量平方相加的期望保持为 1。该推导是初始化尺度的补充理解，不是 Q11 必答考点；学生在拆解后表示理解。

当日复习时，学生再次指出：理解方差 1/d 随维度增加而减小，但不理解为什么整个向量长度不会增长。补充对照：对零均值分量，E[e_i²]=σ²；若固定 σ²=1，则 E[||e||₂²]=d，4 维为 4、16 维为 16，长度的均方根分别为 2 和 4；若 σ²=1/d，则同样 d 项求和恰好为 1，长度的均方根始终为 1。学生还追问期望为何能逐项相加，通过方差定义与期望的线性性质 E[A+B]=E[A]+E[B] 解释（不要求独立）。最后学生明确理解：平方范数就是向量模长的平方，控制它的期望即控制初始长度量级。注意 E[||e||₂²]=1 不等于每次采样的长度为 1，也不直接等于 E[||e||₂]=1。

### 追问点 / 易错点

- 区分 embedding 缩放（乘 √d_model）与 QK^T 缩放（除 √d_k）；二者都不改变张量形状，但目的不同。
- 不能把 N(0,1/d) 当作所有 Transformer 或所有 Embedding 层的默认初始化；关键是方差，正态分布不是必需的。
- 原论文明确了缩放操作，但没有详细给出上述尺度平衡的原因；不要将理论解释误称为论文原话。
- 权重共享时，直接增大共享权重初始化尺度也会改变输出词表 logits 的尺度；只在输入端乘系数可以将两种使用场景区分开。
- 不保证所有现代 Transformer 都需要 embedding scaling；采用 RoPE、不直接相加绝对位置编码或不同初始化方案时，设计可能不同。

---

## Q12. 简单讲一下 Transformer 中的残差结构以及意义。

### 核心答案

残差连接（Residual Connection / Skip Connection）将当前子层输入 x 与计算结果 F(x) 相加，得到 y=x+F(x)。Transformer 的 Attention（包括 Decoder cross-attention）及 FFN 子层均使用残差连接。三个作用：提供输入特征的直接传递路径；改善梯度传播、缓解梯度消失；在现有表示上学习增量修正，尤其当目标映射接近恒等映射时，可降低优化难度并缓解深层网络退化。

### 细节与推导

原版 Post-LN（忽略 dropout）：y=LayerNorm(x+F(x))；现代常见 Pre-LN：y=x+F(LayerNorm(x))。x 是当前子层输入而不是模型最初的 embedding；残差两侧通常都是 [B,T,d_model]。

暂时忽略 LayerNorm。无残差时 y=F(x)，Jacobian 为 J_F；有残差时 y=x+F(x)，Jacobian 为 I+J_F。以列梯度记法，∇_x L=(I+J_F)^T∇_y L=∇_y L+J_F^T∇_y L。即使 F 分支梯度小，恒等分支仍有直接传递上游梯度的路径；不能保证梯度一定不消失或爆炸。Post-LN 的完整梯度还要经过 LayerNorm 的 Jacobian；Pre-LN 保留更直接的外部残差路径。

### 疑难点：本次陪练中的实际理解与纠正

#### 1. 初答只讲保留原始特征，遗漏了梯度传播和优化难度

学生准确指出 Attention、FFN 子层之后都存在残差连接，并理解将输入加回来与处理后的特征融合。注意这里是当前子层的输入，而不是每个子层都加最初 embedding；FFN 也不直接跨 token 聚合信息。直接传递路径不意味着信息必然无损。学生理解 I+J_F 推导后用「避免梯度归零」概括，需修正为缓解梯度消失，不能保证完全避免。

#### 2. 为什么学习 F(x)=H(x)-x 可以降低优化难度？

学生没看懂原始公式，要求用通俗例子讲解。H(x) 是希望实现的理想映射，并不是给每个子层设置显式监督标签。普通网络须学习 F(x)=H(x)；残差网络输出 x+F(x)，故 F(x)=H(x)-x。例：x=[10,20,30]，理想 H(x)=[11,18,33]，普通网络需输出 [11,18,33]，残差分支只需输出 [1,-2,3] 再加 x。数值较小不自动意味着函数更容易学习；关键是当 H(x)=x 时，普通网络必须主动学习恒等映射，残差分支只需 F(x)=0 即可利用结构提供的恒等路径。当理想映射接近恒等映射时，这种参数化尤其有利。此例暂不考虑 LayerNorm。

#### 3. 普通网络是不是认为 x 和 H(x) 无关？

学生理解残差分支学习调整量后推断：普通网络重新构造 H(x)，似乎认为 x 和 H(x) 无关。纠正：普通网络仍然依赖 x，也能学习保留原始特征，只是没有结构自带的显式恒等路径。学生最终正确概括降低优化难度和适用于接近恒等映射的情况；需要注意是目标本身接近恒等映射时残差形式尤其有利，不是残差强制令目标接近恒等映射。

### 易错点

- 残差加回当前子层的输入，不是拼接，也不是无损保存最初 embedding。
- 缓解梯度消失而非保证梯度不归零。
- 不要把普通网络理解成认为输入和输出无关；也不能保证所有残差映射都更容易学习。
- 区分残差相加本身的恒等路径和 Post-LN 完整子层。

---

## Q13. 为什么 Transformer 块使用 LayerNorm 而不是 BatchNorm？LayerNorm 在 Transformer 的位置是哪里？

### 核心答案

Transformer 通常对每个 token 的隐藏特征维度独立进行 LayerNorm（LN），不依赖其他序列或 token 的统计量。相比通常沿 batch 和时间维度计算每个通道统计量的 BatchNorm（BN），LN 不受其他位置的 Padding 值干扰，不依赖 batch size，训练与推理的归一化规则一致。标准 BN 则在训练时使用当前 batch 的统计量，推理时通常使用累积的 running mean / running variance。

原版 Transformer 采用 Post-LN，即每个 Attention 或 FFN 子层先计算、再残差相加、最后归一化。现代深层 Transformer 常采用 Pre-LN 或类似的 Pre-Norm 结构，使残差路径不必经过归一化层，有助于梯度传播和训练稳定性。

### 归一化维度与计算

设输入 X 的形状为 [B,T,D]，其中 D=d_model。Transformer 的 LN 对固定的样本 b 和 token 位置 t，沿 D 个特征计算：

$
\mu_{bt}=\frac1D\sum_{j=1}^D X_{btj},\qquad
v_{bt}=\frac1D\sum_{j=1}^D(X_{btj}-\mu_{bt})^2
$

$
Y_{btj}=\gamma_j\frac{X_{btj}-\mu_{bt}}{\sqrt{v_{bt}+\epsilon}}+\beta_j.
$

常见的序列 BN（例如 PyTorch BatchNorm1d 接收 [B,D,T]）对固定特征 j，沿 B、T 计算：

$
\mu_j=\frac1{BT}\sum_{b=1}^B\sum_{t=1}^T X_{btj},\qquad
v_j=\frac1{BT}\sum_{b=1}^B\sum_{t=1}^T(X_{btj}-\mu_j)^2.
$

两者均可有逐特征的可学习仿射参数 gamma、beta，且输出形状不变。

~~~python
# X.shape = [B, T, D]
ln = nn.LayerNorm(D)
out_ln = ln(X)

bn = nn.BatchNorm1d(D)
out_bn = bn(X.transpose(1, 2)).transpose(1, 2)
~~~

### 疑难点：本次陪练中的实际答题与纠正

#### 1. 不同有效序列长度为什么是 BN 的问题？

学生初答指出同一 batch 中的有效 token 数不一致，即使 Padding 后形状相同，真实长度仍然不同。这一观察是正确的。初答进一步认为 BN 要求样本长度相同，因此只能用 LN，这一因果关系不准确：Padding 后的张量形状已经满足 BN 的计算要求，实际问题是普通 BN 不会自动排除无效位置，它们可能参与均值和方差计算，从而影响真实 token 的归一化。Masked BN 可以排除 Padding，因此不能说 BN 无法用于变长序列。LN 即使处理 PAD 位置，也不会让该位置的归一化统计量影响其他 token。

学生初答说 LN 在一条样本之内归一化，随后澄清其原意确实是对单个 token 的 d_model 个特征归一化，而不是整条序列；这一理解是正确的。初答遗漏的另一理由是 LN 不依赖 batch 统计量，训练、推理的计算规则一致；标准 BN 的训练和推理规则通常不同。

#### 2. 每组统计量与整个张量的统计量组数不要混淆

在 [32,100,512] 的例子中，学生正确识别 32 为 batch size，100 为每条序列的 token 位置数，512 为 d_model，并正确说明 LN 沿最后一维计算。追问整个张量需要多少组均值和方差时，学生回答「一组」，需要明确这是单个 token 的组数，而非整个张量的组数。

| 方法 | 每组参与统计的数值 | 均值、方差的组数 |
| --- | ---: | ---: |
| LayerNorm | 512 | 32×100=3200 |
| BatchNorm1d（沿 B,T） | 32×100=3200 | 512 |

可以将输入概念上展平为 [3200,512] 的矩阵：LN 横向逐行归一化，BN 纵向逐列归一化。学生也正确回忆出此处 BN 沿 batch 和 sequence 两维计算。

#### 3. LayerNorm 的位置：原版 Post-LN 回答正确

学生准确说出 Attention 后先 Add（残差连接），再 LayerNorm；FFN 也相同。这就是原版 Post-LN，位置部分回答完整。补充 Pre-LN：先对当前子层输入进行 LN，再通过 Attention / FFN，最后将结果与未归一化的原始子层输入相加。

#### 4. 利用 Q12 的梯度推导理解 Pre-LN 的优势

学生主动观察到 Post-LN 中 x+F(x) 整体经过非线性的 LN，所以求导时不再有未经 LN 的直接恒等路径；而 Pre-LN 中外部 x 的导数直接是单位矩阵。这个推理正确。需精确区分：Pre-LN 的整个 Jacobian 并非 I，而是包含独立的 I 项。

忽略 dropout，采用列向量 Jacobian 约定：

Post-LN：

$
y=\operatorname{LN}(x+F(x)),\qquad
J_{y,x}=J_{\operatorname{LN}}(I+J_F)
$

其中 J_LN 在 x+F(x) 处求值，J_F 在 x 处求值。展开后，原来的恒等路径也需要乘 J_LN。

Pre-LN：

$
y=x+F(\operatorname{LN}(x)),\qquad
J_{y,x}=I+J_FJ_{\operatorname{LN}}
$

其中 J_LN 在 x 处求值，J_F 在 LN(x) 处求值。外部残差分支的 I 被直接保留，因此梯度无需经过 LN 或子层 Jacobian 便有直接传播路径。反向传播时用相应 Jacobian 的转置乘上游列梯度。这通常有利于深层网络训练稳定性，但不能保证完全避免梯度消失、爆炸或抵消。学生已掌握该区别，能将 Q12 的残差梯度知识迁移到 Q13。

### 易错点与补充

- 不要说 BN 数学上无法处理 Padding 后的变长序列；问题在普通 BN 的统计范围。
- Transformer 的 LN 是逐 token、沿隐藏特征维度归一化，而不是对整条序列所有数值共同归一化。
- LN 的统计量不依赖其他 token，并不意味着其输入表示本身没有上下文信息。
- 标准 BN 若沿时间维统计，在自回归训练中还可能引入未来位置的信息；这是额外的适用性问题，并非本次学生主动答出的考点。
- 原版是 Post-LN；现代架构常用 Pre-Norm，但不代表所有 Transformer 都使用 Pre-LN。
- Pre-LN 的总 Jacobian 包含 I，而非等于 I。

---

## Q14. 简答讲一下 BatchNorm 技术，以及它的优缺点。

### 核心答案

Batch Normalization（BN）通过一组样本的统计量对每个通道进行标准化，再使用可学习的缩放参数 gamma 和平移参数 beta 恢复表达灵活性。对于序列输入 [B,T,D]，常见 BatchNorm1d 实现固定特征维度 j，沿 batch 和时间位置计算统计量（将张量转置为 [B,D,T]）；对于一般二维输入 [B,D]，沿 batch 维度计算；CNN 的 BatchNorm2d 则按通道沿 batch 与空间维度计算。

训练时使用当前 batch 的均值和方差，并通常更新 running mean 和 running variance；推理时默认使用已保存的统计量。

优点：改善优化条件与训练稳定性，通常加快收敛、允许较大学习率；随机 batch 的统计量波动还可带来一定隐式正则化效果。缺点：依赖 batch 统计量，小 batch 或高度相关样本的统计量可能不可靠；训练与推理的统计量来源不同；普通序列 BN 可能受到 Padding 的影响。在自回归模型中，沿整个时间维统计还可能泄露未来位置的信息。

### 数学公式

对于一个通道，记参与计算的数值为 x_i（标准序列 BN 中 N=B×T）：

$
\mu=\frac1N\sum_{i=1}^{N}x_i,\qquad
v=\frac1N\sum_{i=1}^{N}(x_i-\mu)^2
$

$
\hat{x}_i=\frac{x_i-\mu}{\sqrt{v+\epsilon}},\qquad
y_i=\gamma\hat{x}_i+\beta
$

epsilon 用于数值稳定性；gamma、beta 是逐特征的可训练参数，通常分别初始化为 1 和 0。标准化的方差实际为 v/(v+epsilon)，通常接近 1。训练前向计算使用的方差与具体框架更新 running variance 的估计方式可能不同（例如 PyTorch BatchNorm1d 的前向使用有偏估计，running variance 更新使用无偏估计）。

### 疑难点：本次陪练中的实际答题与纠正

#### 1. BN 是否只对不同样本中相同 token 位置进行归一化？

学生初答认为应固定 sequence 中的位置，跨 batch 中不同 token 进行归一化。这个说法对本题讨论的标准序列 BN 不准确：它固定的是特征维度，而不是 token 位置。以 [B=2,T=3,D=4] 为例，假设第 2 个特征在两个样本的三个位置分别为 [1,3,5]、[7,9,11]，这六个值共同计算一组均值和方差，均值为 6，而不是按相同位置两两计算。BN 共计算 D=4 组统计量；LN 则计算 B×T=6 组，每组使用一个 token 的 D 个特征。

学生随后准确复述：LN 固定 batch 索引和 token 位置，对该 token 的所有特征归一化；BN 固定一个特征，对所有 batch 样本、所有 token 位置的该特征归一化。此前的维度混淆已经纠正。

#### 2. 训练和推理的区别不等于推理计算冗余

学生正确指出变长序列的 Padding 可能需要 Masked BN，以及推理需要训练期间的均值和方差；但进一步推断推理计算量较大、存在大量冗余，这不准确。标准 BN 推理直接读取保存的 running mean / running variance，并不需要重新统计当前 batch；某些架构中还可将推理时的 BN 仿射变换融合进前置线性层或卷积层。核心缺点是依赖训练统计量及 train/eval 差异，而非必然产生很大的推理开销。Padding 后的序列也不是数学上无法使用 BN；若不排除 PAD，其数值可能污染统计量。

#### 3. 为什么标准化后还要学习 gamma 和 beta？

学生记得减均值、计算方差的基本思路，但没有提到仿射变换，也明确表示不理解为什么需要可学习的缩放和平移。课堂用 [-1,1] 作为标准化后的例子：若 gamma=2、beta=3，输出变成 [1,5]，均值从 0 变为 3，方差从 1 变为 4。

对于 BN 的同一特征，若 E[x_hat]=0、Var(x_hat)≈1，则 E[y]=beta，Var(y)=gamma² Var(x_hat)≈gamma²。这正好复用了 Q7 的期望和方差缩放性质。上述均值和方差关系是针对固定同一通道的仿射参数而言，不能直接套用到 LN 的所有特征上，因为 LN 的各特征可以具有不同 gamma、beta。

为什么要改变刚获得的零均值和近似单位方差？标准化主要服务于优化，并不意味着后续网络最合适的输入分布一定是零均值、单位方差。例如下一层为 ReLU，[-1,1] 直接经过 ReLU 得 [0,1]；若先学习 gamma=2、beta=3，再经过 ReLU 则得到 [1,5]。可学习的缩放和平移可以调整激活状态和特征尺度，保留表达灵活性。它们不能一般性地恢复每个 batch 被标准化去掉的全部信息。此部分已讲解，学生未单独复述验证。

#### 4. 四个优点如何联系起来？

学生初答没有列出 BN 的优点，追问四个优点为什么成立，希望理解而非直接背诵。讲解时将前三个合并为优化层面的效果：例如特征 A=[1,2,3]、特征 B=[100,200,300]，标准化后两者约为 [-1.225,0,1.225]，说明 BN 可控制不同通道中间激活的相对量级，从而通常改善优化条件、稳定参数更新，进而有机会加快收敛、采用较大的学习率。这些是经验上常见、相互关联的优势，并非绝对保证；数值尺度的例子是直观解释，不是对收敛速度或最大学习率的严格证明。

第四个优点为隐式正则化。学生起初不理解「正则化效果」这个概念。例子：同一个特征值 4，在 Batch A=[2,4,6] 中标准化为 0，在 Batch B=[4,6,8] 中标准化约为 -1.225。尽管该输入本身未变，但其所在 batch 的均值和方差随样本组成变化，所以训练期间归一化后的数值可能发生变化（暂设 gamma=1、beta=0）。学生能够正确复述这个过程，并确认这是由不同 batch 组成引入的扰动。

最终明确区分：随机扰动是机制，正则化是潜在结果，即一定程度上减少过拟合、改善对未见数据的泛化能力。它与 Dropout 引入训练噪声的思想有相似性，但机制不同；也并非扰动越大越好。学生表示已理解并结束本题。

### 易错点

- 序列 BN 固定通道而不是固定 token 位置；二维、卷积、序列输入的统计轴需要结合实际实现判断。
- 标准化之后还有可学习的仿射变换，最终输出不必保持零均值或单位方差。
- running mean / running variance 不是通过反向传播学习的 gamma / beta；标准推理通常读取统计量而不是重新计算。
- BN 的优势不是无条件成立；随机统计量带来的扰动也不保证一定改善泛化。
- 面试可将优点归纳为「改善优化条件」和「一定的隐式正则化效果」。

---

## Q15. 简单描述一下 Transformer 中的前馈神经网络？使用了什么激活函数？相关优缺点？

### 核心答案

Transformer 的前馈神经网络（Position-wise Feed-Forward Network, FFN）对每个 token 的隐藏表示独立执行相同的非线性特征变换。Attention 主要负责跨 token 的信息交互，FFN 主要负责 token 内部的特征融合与非线性变换。原版 Transformer 的 FFN 包含两个带偏置的线性层和一个 ReLU 激活函数：

$
\operatorname{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2.
$

设输入形状为 [B,T,D]，中间隐藏维度为 H，则 W1 的形状为 [D,H]，W2 为 [H,D]。原版 base Transformer 中 D=512，H=2048，即先升维、激活、再降维。各 token 共享同一套 FFN 参数，同一 FFN 内不会沿 token 轴混合信息。不同 Transformer 层通常具有各自的 FFN 参数。

### 疑难点：本次陪练中的实际答题与纠正

#### 1. FFN 处理的对象与 ReLU 的值域

学生初答正确指出 FFN 对 Attention 输出进一步执行非线性变换，并准确记得原论文使用 ReLU。初答的「单个 token 之间」表述容易被理解为跨 token 的关系；学生随后澄清其原意是单个 token 内部不同特征之间的非线性变化，因此概念本身正确。

学生将 ReLU 的输出范围误记为 0 到 1，这是与 Sigmoid 混淆。ReLU(x)=max(0,x)，负数归零，正数保持原值，值域为 [0,+∞)，正区间导数为 1，负区间为 0；Sigmoid(x)=1/(1+exp(-x))，有限输入的值域为 (0,1)，其导数为 sigmoid(x)(1-sigmoid(x))，两端饱和时梯度很小。例如输入 5 时，ReLU 输出 5，Sigmoid 约为 0.9933。

#### 2. 为什么两个线性层之间需要激活函数？

学生认为去掉 ReLU 后只能等比例放大或缩小，特征相对比例不会变。其关于失去非线性能力的方向正确，但一般线性变换不只进行统一缩放：可以混合特征、改变方向及特征间比例，带偏置时还可平移。

真正的问题在于两个仿射变换可合并：

$
y=(xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2)=xW'+b'.
$

即使升到 H=2048 再降到 D=512，去掉激活仍不能增加该子层的非线性表达能力。引入 ReLU 等非线性激活后通常无法如此合并，网络可以学习复杂的非线性映射。这里讨论的是 FFN 本身，而不是说去掉 FFN 激活后的整个 Transformer 会变成线性网络；Attention 本身仍具有非线性。

### 常见激活函数及优缺点

| 函数 | 定义与性质 | 优点 | 局限 |
| --- | --- | --- | --- |
| ReLU | max(0,x) | 简单高效，正区间梯度恒为 1 | 负区间梯度为零，可能出现 dying ReLU |
| Sigmoid | σ(x)=1/(1+exp(-x)) | 平滑，输出在 (0,1) 内 | 两端饱和、梯度小，不常作为现代 Transformer FFN 的主激活 |
| GELU | xΦ(x)，Φ 为标准正态分布 CDF | 平滑，允许部分负值通过 | 相比 ReLU 计算更复杂 |
| SiLU / Swish（β=1） | xσ(x) | 平滑，保留部分负值，输入决定衰减程度 | 相比 ReLU 计算更复杂，负区间仍可能有很小梯度，且非单调 |

原版 Transformer 使用 ReLU，BERT、GPT-2 使用 GELU。现代大模型常采用门控前馈网络，例如 LLaMA、Qwen3 的 SwiGLU，Gemma / Gemma 2 的 GeGLU。并非所有现代模型都采用 SwiGLU，也不应把它仅仅描述成一种激活函数。

### 扩展：现代 Transformer 的 SwiGLU FFN

学生主动要求深入理解 LLaMA 的 FFN 结构，认为仅记忆名称和优缺点不足以应对面试。因此本题额外学习了 SiLU、门控交互及参数量设计。

#### 3. SiLU 与 SwiGLU 的区别

SiLU 是单输入激活函数：

$
\operatorname{SiLU}(z)=z\sigma(z).
$

例如 z=-2,0,2 时，SiLU 分别约为 -0.238,0,1.762。它不是将输出限制在 [0,1]，而是用 sigmoid(z) 调节 z 本身。相比 ReLU，负区间不再整体归零，曲线平滑。但不能保证处处梯度非零或完全避免梯度消失。

SwiGLU 是具有两个并行升维投影和一个降维投影的门控 FFN。省略偏置：

$
u=xW_u,\qquad g=\operatorname{SiLU}(xW_g),\qquad h=g\odot u,\qquad y=hW_d.
$

Gate Projection 与 Up Projection 的矩阵形状均为 [D,H]，Down Projection 为 [H,D]；两个并行分支的输出为 [B,T,H]，逐元素相乘后仍为 [B,T,H]，最后恢复为 [B,T,D]。注意 Hadamard product 是对应元素相乘，不是矩阵乘法。

课堂例子：Up 分支 u=[5,5,5]，Gate 分支激活前为 [-2,0,2]，SiLU 后约为 [-0.238,0,1.762]，逐元素相乘后 h≈[-1.19,0,8.81]。即使 Up 分支的三个特征值相同，Gate 分支也能按当前输入分别抑制、置零、放大或改变符号。SwiGLU 的门控值不局限于 0 到 1，不应把它理解为概率或单纯的开关。

#### 4. 删除 Up Projection 后究竟失去了什么？

追问只保留 y=SiLU(xW_g)W_d 时，与 SwiGLU 有何区别。学生准确回答：它基本上变成了普通两层 FFN，仅将 ReLU 换为 SiLU，失去了显式的门控乘法结构。学生还正确指出 Gate 分支产生可放大或缩小特征的系数。需精确说明这些系数作用于 Up Projection 生成的特征，而不是直接作用于原始输入 x。

核心区别在于两个独立学习、同时依赖当前输入的投影分支之间的逐元素乘法交互。普通 SiLU FFN 仍有非线性表达能力，但没有这条独立的乘法门控分支。GLU 变体的优势有实验支持，不代表数学上保证所有任务都优于传统 FFN。

#### 5. 为什么 SwiGLU 的隐藏维度常取普通 FFN 的 2/3？

普通 FFN（忽略偏置）的权重参数量为 P=2DH；SwiGLU 的权重参数量为 P'=3DH'。为了保持相近参数预算：

$
3DH'=2DH\quad\Rightarrow\quad H'=\frac23H.
$

若普通 FFN 的 H=4D，则 SwiGLU 的 H'=(8/3)D。实际模型还可根据配置、计算效率及硬件对齐要求调整和取整，并不一定严格使用这个比例。

课堂计算题：D=768，普通 FFN 的 H=3072，保持权重参数量相同，则 SwiGLU 的 H'=3072×2/3=2048。学生正确给出计算结果及 2/3 比例，但起初将 2 和 3 说成隐藏层数。准确说法是普通 FFN 有两个权重矩阵，SwiGLU 有三个权重矩阵（Gate、Up、Down），其中两个升维投影并行，而非三个串联隐藏层。两种结构均有 4,718,592 个权重参数（忽略偏置）。

### 易错点与复习提示

- FFN 的 token 内特征交互不等于跨 token 信息交换。
- ReLU 的正值无上界；(0,1) 是 Sigmoid 的值域。
- 线性变换不仅是等比例缩放；无激活的连续仿射层可以合并。
- SiLU 是激活函数，SwiGLU 是使用 SiLU 的双分支门控结构。
- 门控作用于 Up Projection 的输出，系数可为负，也可大于 1。
- 2/3 比例来源于匹配权重参数量，不是隐藏层数量，也不是所有模型的强制配置。

### 延伸阅读

- 原版 Transformer: https://arxiv.org/abs/1706.03762
- GLU Variants Improve Transformer: https://arxiv.org/abs/2002.05202
- LLaMA 原论文: https://arxiv.org/abs/2302.13971
- LLaMA 官方实现: https://github.com/meta-llama/llama/blob/main/llama/model.py

---

## Q16. Encoder 端和 Decoder 端是如何进行交互的？

### 核心答案

原版 Encoder-Decoder Transformer 通过 Decoder 中的 Encoder-Decoder Attention（Cross-Attention）实现交互。Encoder 最后一层输出源序列的上下文隐藏表示 H_enc；每个 Decoder 层中的 Cross-Attention 使用本层自身的投影参数，由 Encoder 最终隐藏表示生成 K、V，由 Decoder 当前子层输入生成 Q。

$
Q=H_{\mathrm{dec}}W_Q,\qquad K=H_{\mathrm{enc}}W_K,\qquad V=H_{\mathrm{enc}}W_V.
$

$
O=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$

其中 M 为可选的源序列 Padding Mask，softmax 沿 Key 位置执行。在通常的翻译任务中，Cross-Attention 不对源序列使用目标序列的 causal mask；每个目标位置可以查询全部有效源 token。Decoder 自身的 Masked Self-Attention 与 Cross-Attention 是两个不同的子层，前者的 Q、K、V 都来自 Decoder，并用 causal mask 防止查看未来目标位置。

### 疑难点：本次陪练中的实际答题与纠正

#### 1. 交互模块名称和 K、V 的准确来源

学生初答抓住了关键：Decoder 使用自己的 Q 查询 Encoder 提供的 K、V，根据注意力权重对 V 加权，并认为 Encoder 与 Decoder 主要通过这一机制交互。但误将负责交互的模块称为 Masked Multi-Head Attention。实际应为 Cross-Attention；Masked Self-Attention 处理 Decoder 内部的目标序列关系。

同时，Encoder 并不是把其内部 Self-Attention 中的 K、V 直接送给 Decoder。它提供的是最终上下文隐藏表示 H_enc，每个 Decoder 层的 Cross-Attention 使用该层自己的 W_K、W_V 对 H_enc 进行投影。Q 来自该 Cross-Attention 的 Decoder 侧输入。在原版结构中，这个输入是 Masked Self-Attention 经残差与归一化后的结果。

#### 2. Cross-Attention 的 Score 为什么不一定是方阵？

课堂追问设定 B=1、Encoder 序列长度 10、Decoder 输入长度 6、8 个 Head，每头 d_k=d_v=64，因此 d_model=512。学生先认为 Encoder 和 Decoder 的序列长度应一致，随后把 Q 理解为单个生成 token，把 K、V 理解为 Decoder 已有的 6 个 token，最后因误以为 Attention Score 必须为方阵而倾向于 10×10。

这混淆了 Cross-Attention 与 Decoder Self-Attention，以及完整序列计算与逐 token 缓存解码。Cross-Attention 的 Q 长度取决于目标侧输入，K、V 长度取决于源侧输入，两者无需相同。矩阵相乘只要求内部特征维度相容，并不要求结果为方阵。

| 单头张量 | 完整 Decoder 序列计算 | 使用 KV Cache 的单 token 解码 |
| --- | --- | --- |
| Q | [1,6,64] | [1,1,64] |
| K | [1,10,64] | [1,10,64] |
| V | [1,10,64] | [1,10,64] |
| K^T（最后两维转置） | [1,64,10] | [1,64,10] |
| Score / Attention weights | [1,6,10] | [1,1,10] |
| Head output | [1,6,64] | [1,1,64] |

完整序列下，6 个目标 Query 分别查询 10 个源 Key，故 QK^T 为 6×10。逐 token 缓存解码时，当前 Q 可仅有一个位置，但 Cross-Attention 的 K、V 仍对应 10 个源 token；Decoder 自注意力的 K、V 才随目标前缀增长。源侧 Cross-Attention 的 K、V 在同一次生成中通常可以预计算并缓存，但各 Decoder 层的投影参数不同，缓存应按层区分。64 是单头特征维度，不是 d_model。

#### 3. 为什么输出 token 数由 Decoder 决定？

学生在纠正前面的维度混淆后，独立正确推导出 A:[1,6,10] 与 V:[1,10,64] 相乘，10 这一源序列维度被求和消去，得到 O:[1,6,64]。并主动纠正了最后一维为单头维度而不是 d_model。

$
o_i=\sum_{j=1}^{10}a_{ij}v_j,\qquad i=1,\ldots,6.
$

每个目标 Query 对全部源 Value 执行一次加权聚合，因此 Attention 输出序列长度由 Q 决定，单头输出特征维度由 V 决定。多头情况下，标准布局下的输出为 [B,h,T_dec,d_v]，转置并拼接各头后得到 [B,T_dec,h*d_v]，再经 W_O 投影回 d_model。本例形状依次是 [1,8,6,64]、[1,6,512]、[1,6,512]。该多头拼接步骤此前已多次练习，学生要求跳过重复确认，因此只保留参考结果，不将其记为本次新验证的答题表现。

### 易错点

- Encoder 与 Decoder 的交互模块是 Cross-Attention，而非 Masked Self-Attention。
- Encoder 输出最终隐藏表示，不是直接复用 Encoder 内部自注意力的 K、V。
- Cross-Attention 的源序列和目标序列长度可以不同，Score 不必为方阵。
- 区分完整目标序列计算、逐 token 缓存解码，以及 Decoder Self-Attention 和 Cross-Attention 的 K、V 来源。
- 输出序列长度由 Q 决定，单头输出特征维度由 V 决定。

---

## Q17. Decoder 阶段的多头自注意力和 Encoder 的多头自注意力有什么区别？（为什么 Decoder 自注意力需要进行 sequence mask）

### 核心答案

原版 Transformer 的 Encoder Self-Attention 为双向自注意力，每个有效源 token 可以关注同一序列中前后所有有效 token；Decoder Self-Attention 为因果自注意力（Masked Multi-Head Self-Attention），每个目标输入位置只能关注自己及其之前的有效 token，以防止预测时利用未来目标信息，满足自回归建模要求。两者的 Q、K、V 都来自各自子层的输入，而 Decoder 中另一个独立的 Cross-Attention 子层的 Q 来自 Decoder，K、V 则由 Encoder 输出投影得到。

设完整序列长度为 T，单头的原始 Score 为 [T,T]，行索引 i 对应 Query，列索引 j 对应 Key。因果掩码为：

$
M_{ij}=\begin{cases}0,&j\le i\\-\infty,&j>i.\end{cases}
$

$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right).
$

沿 Key 维度计算 softmax 后，严格上三角的权重为 0，对角线及其下方允许参与注意力。不是把 softmax 前的未来位置直接设为 0，因为 exp(0)=1，仍会分配权重。若存在 Padding，还需结合 Padding Mask；Encoder 通常不需要 causal mask，但仍可能需要 Padding Mask。使用 KV Cache 的单步解码中 Q、K 的序列长度可能不同，此时 Score 不必为方阵。

### 疑难点：本次陪练中的实际答题与纠正

#### 1. Causal Mask 的方向与目的：初答基本正确

学生准确说出 Decoder 使用 Masked Multi-Head Attention，在 softmax 之前屏蔽上三角，保留下三角及对角线，从而让每个位置只看到自己与之前已知的 token。学生还主动联系 Q16，先想到 Cross-Attention 的矩形 Score，随后自行区分 Cross-Attention 与当前讨论的 Self-Attention，并确认完整序列自注意力的 Score 为方阵。这部分已掌握，无需重新练习矩阵维度。

补充两点：严格上三角是 softmax 前设为负无穷，softmax 后权重为零；Encoder 仍可使用 Padding Mask，不应概括为 Encoder 完全没有 Mask。因果掩码在 teacher forcing 的训练阶段尤其重要，因为训练时整条目标输入序列通常同时送入 Decoder，各位置的预测可以并行计算，必须屏蔽未来位置以防止标签信息泄露。生成时若只计算最新 Query，且 K、V 中没有未来 token，则天然不存在可访问的未来位置，但仍需根据实际实现处理正确的 mask。

#### 2. 为什么保留对角线不会泄露答案？

课堂追问：既然模型要预测下一个 token，为什么允许当前位置关注自身？学生回答「得学习到起点是什么，如果连对角线都没有，第一个位置相当于空序列」。这抓住了一个实际问题：若所有位置都禁止关注自己，首行没有有效 Key，直接对全负无穷进行 softmax 还可能产生 NaN。但这不是保留对角线的根本理由。

关键在于自回归训练的输入与预测目标错开一个位置。课堂例子：

| 位置 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Decoder 输入 | BOS | 我 | 爱 | 猫 |
| 预测目标 | 我 | 爱 | 猫 | EOS |
| 可见输入 | BOS | BOS、我 | BOS、我、爱 | BOS、我、爱、猫 |

第三个位置可以看到当前已知输入「爱」，但是该位置的预测目标为下一个 token「猫」，并不是「爱」自身。保留对角线使模型充分利用当前位置的已知信息，不会泄露下一 token 的答案。其训练目标为：

$
P(x_{t+1}\mid x_1,\ldots,x_t).
$

对于 Encoder-Decoder 任务，还需要条件化于源序列。学生听完该例子后明确表示理解，并结束本题。

### 易错点

- Encoder 的双向注意力不等于完全没有 mask，Padding Mask 仍然适用。
- softmax 前的禁止位置用负无穷屏蔽，而不是仅把 Score 置零。
- 训练时整条目标输入可并行处理，但必须用 causal mask 防止查看未来位置。
- 当前输入 token 与当前位置预测的目标 token 错开一位，保留对角线不会泄露待预测答案。
- 区分完整序列 Self-Attention、单步缓存解码和 Cross-Attention 的 Score 形状。

---

## Q18. Transformer 的并行化体现在哪个地方？Decoder 端可以做并行化吗？

### 核心答案

Transformer 在同一层内可以通过矩阵运算并行计算所有已知输入位置的 Q、K、V 投影、Attention 和 FFN，LayerNorm 也可逐 token 并行执行。相比之下，RNN 存在沿时间步的隐藏状态依赖：

$
h_t=f(x_t,h_{t-1}).
$

因此必须先得到 h_(t-1)，再计算 h_t。Transformer 的同层位置间不存在这种串行递归依赖，但并不意味着各 token 的信息相互独立：Attention 输出依赖本层输入中允许关注的其他位置。不同 Transformer 层之间仍有前后计算依赖。标准全注意力的计算复杂度随序列长度呈二次增长（Attention 核心为 O(T²D)，不含投影与 FFN 等）。

Decoder 能否并行需要区分训练与推理：

- 训练：Teacher Forcing 提供已知的真实目标输入序列（与预测目标错开一位），通过 causal mask 防止查看未来目标位置。同一层可以并行计算所有位置的预测表示，不必等前一位置生成预测结果。
- 标准自回归推理：下一个 token 依赖已生成的前缀，未知的未来 token 尚未产生，因此生成步骤之间存在串行依赖。不过每一步内部的矩阵运算、多头 Attention、FFN，以及不同请求或 batch 元素仍可并行。

### 本次陪练中的实际答题与补充

#### 1. 初答已经覆盖主要得分点

学生正确指出 Encoder 和 Decoder 的 Attention 均可对已知序列中的 token 并行处理；Decoder 训练时整条目标输入可以同时送入，通过 mask 保证各位置只看到自身和之前的 token，而推理阶段要逐 token 自回归生成。

学生进一步主动解释了累积的 K、V 矩阵及新 Query 对已有 K、V 的查询，意识到训练时的 causal mask 与推理时只能访问已知前缀具有一致的因果约束。这已经涉及 Q20 的 KV Cache。需要精确区分：缓存存储的是每一层的投影后 Key、Value（也包括已处理的 prompt 位置及当前已处理的新 token），不是直接存储预测得到的 token 本身。新生成的 token 会作为后续模型调用的输入，再计算其各层 K、V。

#### 2. 补充原题漏掉的得分点

初答着重描述 Attention，补充 Q/K/V 投影、FFN、LayerNorm 等也能够对各已知位置并行执行。与 RNN 对比时强调不存在同层逐时间步的递归计算依赖，而层与层之间仍然存在计算依赖。训练时并行的原因不仅是有 mask，还在于 Teacher Forcing 已提供真实目标输入；mask 负责约束可见性，不负责生成输入。

核心区分：信息可见性的限制不等于计算顺序的限制。训练时虽然每个位置只允许看到过去和自身，但这些已知输入可同时参与矩阵运算。

#### 3. Prefill 与 Decode 是原题必答内容吗？

学生询问这两个术语是否需要深入掌握。核对 examiner 标准答案，Q18 的必答内容是训练和自回归推理的并行性区别、Teacher Forcing 和 causal mask，以及与 RNN 的计算依赖对比；Prefill、Decode 两个术语属于扩展，并非该题明确要求。

- Prefill：并行处理已经知道的输入前缀，计算各层 K、V 并建立缓存，通常还得到首个待生成 token 的预测分布。
- Decode：标准自回归生成时，逐步处理新 token，复用历史 KV Cache，并预测后续 token。

学生已经在初答中掌握逐 token 生成及历史 K、V 复用的基本思想，因此本题不重复深挖，具体缓存机制留到 Q20。

### 易错点

- 不要笼统回答 Decoder 能或不能并行，必须区分训练和自回归推理。
- 训练时完整目标输入已知，因果掩码约束信息可见性，但不强制位置间串行计算。
- 推理中未知 token 的生成步骤具有串行依赖，不代表每一步内部计算或已知 prompt 的处理无法并行。
- Attention 的并行性不等于 token 表示之间相互独立，也不等于线性计算复杂度。
- KV Cache 存储每层的投影后 K、V，不是 token ID 或预测结果本身。

---

## Q19. Transformer 训练的时候学习率是如何设定的？Dropout 是如何设定的，位置在哪里？

### 核心答案

原版 Transformer 使用 Adam（β1=0.9、β2=0.98、ε=10^-9）和动态学习率调度，而不是固定学习率。设 t 为优化器更新步数（t≥1），w 为 warmup 步数：

$
\eta(t)=d_{\mathrm{model}}^{-1/2}\min(t^{-1/2},t w^{-3/2}).
$

原论文 w=4000。前 w 步线性增大学习率，之后按 t 的平方根倒数衰减；两段在 t=w 相交，峰值为 1/sqrt(d_model*w)。当 d_model=512 时，峰值约为 0.000699。Warmup 有助于缓解初始化阶段参数和优化器统计尚不稳定的问题，尤其是原版 Post-LN 结构的训练稳定性；衰减则逐步减小更新幅度，利于后期收敛。具体线性、反平方根曲线是调度设计选择，不是所有 Transformer 必须遵循的数学规律；现代实践也常用 warmup + cosine decay。

原论文 Transformer Base 的 dropout 概率 p=0.1，明确规定在 embedding 与 positional encoding 相加之后，以及每个 Attention/FFN 子层输出与残差输入相加之前进行 Dropout。经典 Harvard Annotated Transformer 代码还在 Attention 的 softmax 权重及 FFN 中间激活之后使用 Dropout。区分论文明确记载与具体代码实现；不同模型和训练配置的 dropout 位置、概率可以不同。

现代 PyTorch 等框架采用 inverted dropout。训练时对每个元素按保留概率 1-p 采样掩码 m（0 或 1），令 y=m*x/(1-p)，其中 0≤p<1；推理时关闭随机丢弃和缩放，直接输出 x。其目的是在给定输入 x 的条件下保持输出期望 E[y|x]=x，同时通过随机扰动发挥正则化作用。

### 本次陪练中的实际答题与补充

#### 1. 学习率：从固定值的误解到动态调度

学生初答认为原论文采用固定的默认学习率，这一点错误。结合学习率曲线和分段公式，解释了 warmup 阶段从较小值线性升至峰值，之后按 1/sqrt(t) 衰减。学生随后表示已理解先小后大再逐渐降低的过程，但追问为什么要采用这两种具体曲线、这道题需要掌握多深。

将 min 公式拆成两个阶段：t≤w 时选择 t*w^(-3/2)，t>w 时选择 t^(-1/2)，两部分均乘 d_model^(-1/2)。重点理解训练初期为何不宜直接采用较大学习率、后期为何逐步缩小更新幅度，以及具体函数形式是经验性调度选择，并非只能如此。原题得分点为 warmup + decay、线性增长与反平方根衰减、训练稳定性的原因；4000 步及原式建议熟悉，Adam 参数不必死背。本轮没有让学生独立重推整个 schedule，不能视为已完成公式默写测试。

#### 2. Dropout 的作用和位置

学生初答正确指出 Dropout 是为了防止过拟合，并猜到 FFN 内部以及 Attention 输出附近可使用 Dropout；但没有准确列出原论文的 embedding + positional encoding 之后、各子层输出与 residual 相加之前的位置。补充了 Attention 权重上的 dropout（softmax 之后）与 FFN 中间激活后的 dropout，说明它们在 Harvard 经典实现中存在，不应一概描述为所有 Transformer 的固定要求。

#### 3. 为什么 inverted dropout 要除以 1-p？

课堂追问后，学生明确表示没有理解原先的期望计算和缩放公式。因此先不直接给通式，而回到具体随机结果的频率平均。

固定输入 x=9，丢弃概率 p=0.1。不缩放时，90% 的概率输出 9，10% 的概率输出 0。假设独立重复执行 100 次，约有 90 次输出 9，10 次输出 0（并非每次重复实验都恰好如此），则平均输出约为：

(90×9 + 10×0)/100 = 0.9×9 + 0.1×0 = 8.1。

这就是离散随机变量期望为各可能结果乘以对应概率再求和的直观解释。它说明随机置零后，若不缩放，平均数值会减小。为了把平均输出恢复为原来的 9，需要让保留时的数值变成 10，因为 0.9×10+0.1×0=9。课堂用可调保留值的示意图帮助学生理解。

学生表示基本理解后，再推广到一般公式：设保留时的值为 a，为使期望不变，要求

$
(1-p)a+p\cdot0=x
\quad\Longrightarrow\quad
a=\frac{x}{1-p}.
$

因此 y=m*x/(1-p) 的缩放因子来自保持期望不变的目标，而不是随意选择。

最后用新例子验证：x=8、p=0.5。学生独立正确回答保留时的数值为 16，数学期望仍为 8。验证 E[y|x=8]=0.5×16+0.5×0=8。强调严格不变的是条件期望，而非每次随机输出；也不意味着整个非线性网络的输出期望必然不变。采用 inverted dropout 后，推理阶段直接关闭 Dropout，无需再乘保留概率。

### 易错点

- 原版 Transformer 使用动态学习率调度，而不是固定学习率。
- Warmup 指的是学习率由小到大预热，不是从较大学习率直接衰减；原版采用 4000 步线性 warmup，随后反平方根衰减。
- 记清 Dropout 的具体位置，区分原论文的明确规定、经典代码实现和现代模型的其他配置。
- Dropout 概率 p 指丢弃概率，缩放时应除以保留概率 1-p，而不是 p。
- Inverted Dropout 保持给定输入的条件期望，不保持每次实际输出；eval 阶段无需额外缩放。

参考：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) §5.3、§5.4；[Harvard Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)；[PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)。

---

## Q20. 为什么使用 KV cache？

### 核心答案

KV Cache 是标准自回归 Transformer 推理中复用历史 Key、Value 的机制。对于因果自注意力，追加新 token 不改变已有位置的隐藏表示，因此每层历史 K、V 无需重新计算。在标准逐 token 解码中，每层只需对当前输入 token 的隐藏表示 h_t 计算新的 Q、K、V：

$$
q_t=h_tW_Q,\qquad k_t=h_tW_K,\qquad v_t=h_tW_V.
$$

将新的 k_t、v_t 追加到各层缓存：

$$
K_{1:t}=\operatorname{Concat}(K_{1:t-1},k_t),\qquad V_{1:t}=\operatorname{Concat}(V_{1:t-1},v_t).
$$

然后用当前 Query 查询包含当前位置及历史位置的 Key，并对 Value 加权：

$$
o_t=\operatorname{softmax}\left(\frac{q_tK_{1:t}^{\top}}{\sqrt{d_k}}\right)V_{1:t}.
$$

此处假设所有缓存位置均为当前 Query 可见的有效位置；实际实现仍需正确处理 padding、位置及其他 mask。历史 Q 不再需要，因为未来每一步只需用自己的 Q 查询已有 K，而不需要重新计算历史位置的输出。缓存的是各层投影后的 K、V 张量，而非 token ID、预测结果或注意力分数矩阵。

### 本次陪练中的实际答题与补充

#### 1. 初答：已掌握缓存对象和复用机制

学生结合 Q18 的自回归生成过程，正确指出 Decoder 的 Masked Multi-Head Self-Attention 每次使用当前 Query 查询之前的 K、V；新的 K、V 逐步计算并追加，历史 K、V 与之前的结果相同，因此直接复用，不必重新投影。也正确解释了 Q 无需保留，因为每轮只使用当前新的 Q。

初答末尾把每轮计算表述为只需要计算 Q，需补充完整过程：当前 token 的 Q、K、V 三者均需要计算，省掉的是历史位置的重复投影与计算；Q 应由当前层的隐藏表示乘 W_Q 产生，而不是已有 Q 再乘 W_Q。历史 K、V 与当前新增的 K、V 一起参与注意力。模型预测出的新 token 在下一次前向计算中作为输入，再产生其各层 K、V，而非在刚采样出 token ID 时就已有对应缓存。

#### 2. 为什么历史 K、V 不会改变？

课堂追问：Attention 会让 token 之间进行信息交互，为什么加入新的 token 后，旧 token 的隐藏表示和 K、V 不会变化？学生回答自回归模型只能关注自己及之前的 token，而不关注之后的 token，并联系 Causal Mask。这抓住了核心原因。

课堂示例从三个 token 扩展至四个 token：

加入前的可见关系：
~~~text
1 0 0
1 1 0
1 1 1
~~~

加入后的可见关系：
~~~text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
~~~

前三行仅增加了不可见的第四列，原有有效注意力项不变。固定模型参数、前缀及位置编码，且关闭训练随机性时，由因果注意力和逐位置 FFN/LayerNorm 的性质逐层可知，已有位置的隐藏表示不受新增 token 影响（忽略数值舍入差异），所以它们经各层 W_K、W_V 得到的结果也不变，可以缓存。普通双向 Encoder 的历史表示则可能随新增输入变化，不能对逐步扩展的输入直接套用这种机制。不过 Encoder-Decoder 结构中已固定的 Encoder 输出仍可预先计算并缓存各 Decoder 层 Cross-Attention 的源侧 K、V（见 Q16）。

#### 3. 计算复杂度与代价

令 t 为当前完整前缀长度、d 为标准多头注意力的总隐藏维度，仅讨论注意力核心矩阵运算：

| | 不使用 KV Cache，重算完整前缀 | 使用 KV Cache，单步 Decode |
| --- | --- | --- |
| 单头 Score 形状 | [t,t] | [1,t] |
| 单步 Attention 计算 | O(t²d) | O(td) |
| 投影计算 | 重算所有 t 个位置的投影 | 只计算当前输入位置的投影 |
| 历史隐藏计算 | 重算整个前缀 | 无需重算历史位置 |

若从短前缀连续生成 N 个 token，标准全注意力的累计注意力核心计算由 O(N³d) 降至 O(N²d)。如果另有长度为 P 的 prompt，缓存后的生成阶段为 O((PN+N²)d)，另外还需计入 prefill 的注意力计算及各层投影、FFN 等。以上只针对标准全注意力及给定的重算基线，不代表所有模型的全部推理耗时。

KV Cache 本质上是以空间换时间。每步仍然需要与可见的历史 K、V 做注意力计算，并非缓存后整个生成过程为 O(N)。

#### 4. 现代推理扩展（原题标准答案补充，不作为本次独立答题成绩）

常规未压缩的 KV Cache 理论数据大小（假设 K、V 单头维度相同、各 batch 元素缓存长度一致，不含分页碎片与元数据）：

$$
\mathrm{Bytes}=2\,L\,T\,h_{\mathrm{KV}}\,d_{\mathrm{head}}\,B\,s.
$$

L 为层数，T 为缓存序列长度，h_KV 为 KV 头数，d_head 为单头维度，B 为 batch 大小，s 为每元素字节数，系数 2 表示 K 与 V。缓存空间随长度线性增长。

- Prefill：并行处理已知 prompt，建立各层 KV Cache，并得到首个待生成 token 的预测分布。
- Decode：逐步处理新输入 token 并追加其 K、V，查询历史缓存，得到后续 token 的预测分布。
- Decode 阶段尤其在较小 batch 或长上下文时，常受读取模型权重和 KV Cache 的显存带宽限制（memory-bound），具体瓶颈取决于硬件、batch、上下文和实现。
- MQA/GQA 通过减少 KV 头数降低缓存大小与读写开销；KV Cache 量化减少每元素字节数；PagedAttention 通过分页管理改善缓存分配与碎片问题（并不必然改变每个 token 的理论 KV 数据量）。

学生在此前 Q18 已掌握 prefill 与逐步 decode 的基本思想。本题结束时核对 examiner 标准答案，补充显存占用公式、访存瓶颈及优化方向，作为复习和现代推理面试加分点，不额外要求展开实现或独立推导。

### 易错点

- KV Cache 缓存的是逐层投影后的 K、V，不是 Attention Score 或注意力权重。
- 不是只计算新 Q；当前输入 token 的 K、V 仍需要计算并追加。
- 历史 K、V 可复用的根本原因是因果约束下历史隐藏表示不依赖未来 token。
- 单步标准 Attention 降至 O(td)，累计生成注意力计算仍为二次量级。
- 缓存增加显存消耗，且长缓存可能带来显存带宽瓶颈。
