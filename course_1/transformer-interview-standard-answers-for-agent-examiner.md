# 给 Agent 考官对答案用：Transformer 面试题标准答案

> 本文件供辅导 agent（考官）备课、核对得分点使用，学生本人不直接看。配套文件 `transformer-interview-notes.md` 是已练题目的结构化笔记（核心答案/细节与推导/疑难点/易错点），供学生复习。

## 陪练规矩（学生定的）

- 按题单顺序带练。学生先用自己的话回答，考官不中途打断、不提前补后续内容；答完后按得分点逐项核对，拿到的确认、漏掉的指出补上、说错的纠正。
- 很多题是开放性的，考官负责确保学生回答时得分点拿到，答案正确性由考官保证。
- 讲公式时尽量把公式渲染出来再讲解；数学推导保持正式的分步推导风格，不要换成 ±1 抛硬币式过度简化例子。数学版没懂时，换大白话加具体例子重讲。
- 机制类问题（如 mask）结合 Python 代码讲解。
- 学生说某题结束时，把该题讨论过的疑难点结构化总结进 `transformer-interview-notes.md` 并推送到本仓库。

## 进度（截至 2026-12-12）

- Q1–Q7 已过。Q3 位置编码含 RoPE 内积完整推导，学生已确认彻底看懂；Q4 纠正过「权重缩放自身向量」误解；Q6 数学版没懂、大白话版讲懂，K/V 标签纠正过。
- Q8 padding mask 进行中：已懂 causal mask（torch.triu diagonal=1 + masked_fill 填 -inf）；padding 在组 batch 时由 tokenizer 添加、attention_mask 广播成整列 True 的机制刚结合代码讲完，待学生确认后收尾。
- Q9 起未开始。

---

# Transformer 面试题标准答案（20 题）

- 题目来源：用户仓库 `ayton-zhang/laobing-llm-labs` 的 `course_1/Transformer Interview.docx`
- 资料来源范围（2026-12-11 核对，全部经用户 VPN 访问）：
  - **小红书**：MediaCrawler 专用号搜索「Transformer 面试题」「Transformer 八股」，共 40 条笔记，取高收藏的八股整理与面经核对考点与流行答法（正文多在图片里，笔记描述只作考点核对）。
  - **X**：twifork 搜索 6 次 + x-post-reader 读长文，取考点清单、RoPE/KV cache/Pre-LN 机制帖核对现代讲法。
  - **GitHub**：wdndev/llm_interview_note（中文主口径）、harvardnlp/annotated-transformer（原论文实现，核对公式）、Devinterview-io/llms-interview-questions（英文现代口径）、aceliuchanghong/FAQ_Of_LLM_Interview（第二中文对照，其中多处错误已剔除，见各题易错点）。
- 用法：每题「标准答案」是面试时能直接说出口的版本；「追问点/易错点」是面试官大概率追问的方向和网上流传的错误答法。答题原则：先讲 2017 原版，再补现代变体（Pre-RMSNorm、RoPE、SwiGLU、GQA、decoder-only），这是目前最经得起追问的口径。

---

## Q1. 你对 Transformer 有了解吗？

**标准答案**：Transformer 是 2017 年论文《Attention Is All You Need》提出的序列建模架构，核心是完全抛弃 RNN 和 CNN，只用注意力机制做序列转导。它解决两个问题：一是长距离依赖——任意两个 token 通过一层注意力直接相连，路径长度是常数，不像 RNN 要逐步传递、容易遗忘；二是并行训练——所有位置可以同时计算，不像 RNN 必须等前一步。代价是注意力对序列长度是二次复杂度 O(n²·d)。后来它分化出三条路线：Encoder-only（如 BERT，擅长理解）、Decoder-only（如 GPT、LLaMA，擅长生成，现在大模型主流）、Encoder-Decoder（如 T5 和原版翻译模型）。

**追问点/易错点**：
- 追问「为什么比 RNN 好」：并行 + 长依赖路径短 + 梯度传播路径短；但也要提代价（二次复杂度、位置信息要额外注入）。
- 易错：一上来只讲 GPT/大模型，不讲原版 Encoder-Decoder；或把 Encoder 输出说成「压成一个固定长度向量」——那是旧 seq2seq 的毛病，Transformer 的 Encoder 输出是每个源位置一个向量组成的序列。

**来源**：小红书《面试官问：Transformer 是啥？》（note_id 6a053551000000003502abea，5 层拆解）；X @amitiitbhu 长文《Decoding Transformer Architecture》；GitHub wdndev/llm_interview_note。

## Q2. 谈谈你对 Transformer 架构的理解？

**标准答案**：原版是 Encoder-Decoder 结构，两边各堆 N=6 层，d_model=512、h=8 个头、d_k=d_v=64、FFN 中间维 d_ff=2048。输入先做 embedding 并乘 √d_model，再加位置编码。Encoder 每层两个子层：多头自注意力 + 前馈网络 FFN，每个子层外面包残差连接和 LayerNorm。Decoder 每层三个子层：带掩码的多头自注意力（只能看已生成部分）、Encoder-Decoder 注意力（Q 来自 Decoder，K、V 来自 Encoder 输出）、FFN，同样带残差和 LayerNorm。最后过线性层加 softmax 输出词表上的概率分布。原版的输入 embedding、输出 embedding 和输出投影共享同一份权重。

**追问点/易错点**：
- 追问各维度数字（512/8/64/2048/6 层）要能随口报出。
- 易错：Decoder 子层顺序说错（FFN 是第三个子层）；忘了权重共享；把现代 decoder-only 结构当成原版讲。

**来源**：小红书《Transformer 基础知识》（69aed061000000002603e980，收藏 3888）；X @amitiitbhu 长文；GitHub harvardnlp/annotated-transformer、wdndev。

## Q3. 什么是 positional encoding？有哪些计算公式？意义和优缺点？（含 RoPE）

**标准答案**：自注意力本身对输入顺序不敏感——打乱 token 顺序，输出只是跟着打乱（置换等变），所以必须额外注入位置信息，这就是位置编码。原版用正弦编码，加在 embedding 上：PE(pos, 2i) = sin(pos / 10000^(2i/d_model))，PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))。每个维度一个不同频率，低维变化快、高维变化慢。优点：不用训练、值域有界在 [-1,1]、固定偏移的位置编码可以由线性变换互相表示，所以模型能学到相对位置。缺点：公式对任意长的位置都有定义，但训练时没见过的位置上层参数未必泛化得好，实际外推仍会掉点。另一种是可学习位置编码（BERT、GPT-2），简单但被最大长度硬性限制。

现代主流是 RoPE（旋转位置编码，LLaMA、Qwen 等在用）：它不加到 embedding 上，而是把每层注意力里的 Q、K 按二维分对，按位置 m 乘一个旋转矩阵，旋转角 m·θ_i，θ_i = 10000^(-2i/d)。这样 Q_m 与 K_n 的内积只依赖相对距离 m−n，天然带相对位置信息，并有远程衰减倾向。注意 RoPE 只旋转 Q、K，不动 V。RoPE 也不保证无限外推，长上下文还要靠位置插值、NTK-aware scaling、YaRN 等扩展手段。另一条路线是 ALiBi：直接给注意力分数加一个与距离成正比的惩罚偏置。

**追问点/易错点**：
- 追问「正弦编码能外推吗」：标准答法是「公式可定义到任意长，但实际泛化有限」，不要把「有一定外推性」和「没有外推性」说死任何一边（网上两种说法都有，wdndev 仓库里甚至自相矛盾）。
- 追问 RoPE 与绝对编码的区别：注入点不同（改 Q/K vs 改输入 embedding）；X 上流行的分类法是按注入点分五类：learned absolute / sinusoidal 改输入，relative bias / ALiBi 改注意力分数，RoPE 改 Q/K。
- 易错：说 RoPE 作用在 V 上；说 RoPE 天然支持无限长上下文。

**来源**：X @techNmak 位置编码五法对比帖（2131275289850233058）、@KailiHG RoPE 四要点（2130138380201759218）；GitHub wdndev 位置编码章、aceliuchanghong（RoPE 公式）；小红书《Transformer面试常见八股》（67cefcf80000000009014703）。

## Q4. 什么是 self-attention？

**标准答案**：Self-attention 是让序列中每个位置都去「看」其他所有位置、按相关性加权汇总信息的机制。做法：输入 X 分别乘三个不同的投影矩阵得到 Q=XW_Q、K=XW_K、V=XW_V，然后 Attention(Q,K,V) = softmax(QK^T/√d_k)·V。直觉上 Q 是「我在找什么」，K 是「每个位置挂出的索引标签」，Q 和 K 点积算匹配程度，softmax 变成权重，再对 V（真正要取走的内容）加权求和。叫 self 是因为 Q、K、V 来自同一个序列。

**追问点/易错点**：
- 易错（网上真有）：说 self-attention 里 Q=K=V、K 和 V 的参数矩阵相同——「同源」不等于「相等」，三者经过不同投影矩阵，这正是 Q6 要考的点。
- 追问复杂度：O(n²·d)，序列越长越贵，引出 FlashAttention、稀疏注意力、GQA 等优化。

**来源**：小红书《Transformer面试八股》（679f1ba0000000001701f70e，收藏 2423）；X @amitiitbhu 长文、@kmeanskaran 注意力变体帖（2130656488352039298）；GitHub wdndev attention 章。

## Q5. Transformer 为何使用多头 multi-head attention？

**标准答案**：单个注意力头只能学一种「关注模式」，加权平均会把不同关系混在一起。多头是把 Q、K、V 投影到 h 个不同的低维子空间，每个头独立做注意力，可以同时关注不同类型的关系（比如句法依存、指代、位置邻近），最后把 h 个头的输出拼接、再乘 W_O 融合。类比 CNN 的多个卷积核。总维度不变时（d_k = d_model/h），多头的总参数量和计算量与单头大体相当，不是靠堆参数取胜。

**追问点/易错点**：
- 现代答法补一句更严谨：单个头的功能其实难以干净解释（individual heads resist clean interpretation），不要把「这个头管主谓、那个头管形容词」说死，面试官懂行的话会追问。
- 追问头数怎么选：原版 8 头；现代模型头数随规模增大，另有 MQA/GQA 减少 KV 头数（见 Q20）。

**来源**：小红书《19个问题再也不怕面试被问Transformer》（680399dd000000001d02e7a7）；X @techNmak 25 题清单（2089427314048405734）；GitHub wdndev、Devinterview。

## Q6. Transformer 为什么 Q 和 K 使用不同的权重矩阵生成？

**标准答案**：因为 Q 和 K 扮演不同角色：Q 表示「我这个位置想找什么」，K 表示「我这个位置能被什么查询匹配到」。用不同投影矩阵，两个角色落在不同子空间，表达能力更强；更重要的是注意力分数可以不对称——A 关注 B 不必等于 B 关注 A，语言里这种不对称关系很常见（比如代词关注它的先行词，反过来不成立）。如果 Q 和 K 共用一个矩阵，分数矩阵被迫对称，对角线（自己关注自己）往往偏大，模型很难学出有方向的关注模式。

**追问点/易错点**：
- 易错（网上流传版）：「Q=K 时注意力矩阵退化成单位阵」——说过头了。准确说法是分数矩阵对称、对角线常较大，但不必然是 one-hot。讲「不对称性 + 不同子空间」就够，单位阵别说成必然。
- 这题 X 上没有正文级答法，小红书题单里有（《19个问题》第 2 题），靠 GitHub 口径。

**来源**：GitHub wdndev（方向对、程度需修正）；小红书《19个问题再也不怕面试被问Transformer》。

## Q7. 为什么在进行 softmax 之前需要对 attention 进行 scaled（为什么除以 √d_k）？

**标准答案**：为了防止点积过大导致 softmax 饱和、梯度消失。推导：假设 q、k 的每个分量独立、均值 0、方差 1，那么点积 q·k 是 d_k 个乘积之和，均值 0、方差 d_k。d_k 越大（比如 64），点积的量级越大，送进 softmax 后分布会变得极端尖锐、近似 one-hot，落在梯度几乎为零的饱和区，训练不动。除以 √d_k 正好把方差拉回 1，量级与维度无关。

**追问点/易错点**：
- 易错：说成「防梯度爆炸」——主要是防 softmax 饱和导致的梯度消失。
- 加分追问：缩放不是唯一办法，初始化时把 Q/K 投影的方差多除一个 d 也能达到同样效果，T5 就不做这个缩放。

**来源**：GitHub wdndev（这题讲得最完整，含 T5 替代方案）；小红书《19个问题》（第 3 题问点乘与缩放）；X 只有题目清单、无推导正文。

## Q8. 在计算 attention score 的时候如何对 padding 做 mask 操作？

**标准答案**：在 softmax 之前，把 key 侧 padding 位置的注意力分数加上 −∞（实现里常用 −1e9 这类大负数），softmax 后这些位置的权重就是 0，等于完全不看 padding。Mask 要广播到 batch、head、query 三个维度。Decoder 侧要把 padding mask 和 causal mask 合并（取并集）；cross-attention 里要 mask 掉 Encoder 输入的 padding。关键是不能填 0，因为 e^0=1，填 0 的位置照样分到权重。

**追问点/易错点**：
- 追问「填多大的负数」：看精度，fp16 下大负数要谨慎处理，别背死 −1000 之类的数字；有些实现直接用 torch 的 masked_fill 填 finfo.min。
- 这题小红书和 X 上都没有好来源（X 上 mask 几乎全讲 causal mask），靠 GitHub wdndev 的正面回答。

**来源**：GitHub wdndev attention 章（唯一正面答此题的仓库）。

## Q9. 为什么在进行多头注意力的时候需要对每个 head 进行降维？

**标准答案**：原版 d_model=512、h=8，每头维度 d_k=d_v=64=512/8，h 个头拼接后正好回到 512。这样总计算量和参数量与一个 512 维的单头大体相当，同时拿到多子空间表达的好处；如果每个头都用满 512 维，计算和参数大约放大 h 倍，收益却不成比例。降维本质是「把总维度切成 h 份分给各头」，而不是信息压缩。

**追问点/易错点**：
- 复杂度要分开说：投影部分约 O(n·d_model²)，注意力分数每头 O(n²·d_k)；网上把复杂度一句话写成 O(d²)→O(h·d̂²) 的说法比较粗糙。
- 追问现代变体：GQA 让多个 Q 头共享一组 KV 头，是在 KV 侧进一步「降维」省显存。

**来源**：GitHub wdndev（复杂度说法已按严谨版修正）；X @techNmak 清单提到 tensor shapes 但无正文解释。

## Q10. 大概讲一下 Transformer 的 Encoder 模块？

**标准答案**：Encoder 由 N=6 层相同的层堆叠而成。输入是 embedding 加位置编码。每层两个子层：第一个是多头自注意力，双向的，每个位置能看到全句所有位置（没有 causal mask）；第二个是位置wise 的前馈网络 FFN。每个子层外面包残差连接和 LayerNorm。输出是与输入等长的上下文表示序列——每个源 token 一个融合了全句信息的向量，供 Decoder 的 cross-attention 使用。BERT 就是只取 Encoder 部分。

**追问点/易错点**：
- 易错：说 Encoder 把输入「压缩成一个固定长度向量」（旧 seq2seq 的说法）。
- 追问 LN 位置：原版 Post-LN，现代 Pre-LN，见 Q13。

**来源**：X @amitiitbhu 长文；GitHub wdndev；小红书《面试官：写一下 Transformer Encoder》（67ff3910000000000b01e8bf，阿里通义一面手撕题，收藏 3936）——提醒：这题也可能以手撕代码形式考。

## Q11. 为何在获取输入词向量之后需要对矩阵乘以 embedding size 的开方？意义是什么？

**标准答案**：先声明：原论文只写了「乘以 √d_model」，没有明说理由，下面是通行解释。一是量级匹配：embedding 初始化后每个分量量级较小，位置编码的分量在 [−1,1] 之间，如果不缩放，位置编码会淹没词义信息；乘 √d_model 把 embedding 拉到与位置编码可比的量级。二是与初始化方差匹配：Xavier 初始化下 embedding 分量方差约为 1/d_model，乘 √d_model 后方差回到 1，更利于收敛。补充一句现代情况：很多用 RoPE、没有加性位置编码的模型已经不再做这个缩放。

**追问点/易错点**：
- 这是 GitHub 整理里答得最弱的一题，各仓库只给一种解释；答时主动标注「原论文未明说、这是通行解释」，反而显功底。
- X 和小红书均无此题好来源。

**来源**：GitHub harvardnlp/annotated-transformer（只复述原论文）、wdndev（Xavier 方差解释）。

## Q12. 简单讲一下 Transformer 中的残差结构以及意义。

**标准答案**：每个子层的输出是 x + Sublayer(x)，即输入绕过子层直接加到子层输出上（再接 LayerNorm，位置见 Q13）。意义有三层：一是梯度保底，反向传播时梯度里恒有一项「1」，深层网络不容易梯度消失；二是优化变易，子层只需学「修正量」Δ，学不到东西时 Δ≈0 就退化为恒等映射，不会比浅层更差；三是信息直达，底层表示可以一路传到高层不被覆盖。现代讲法把这条通路叫 residual stream——每个 token 一条「只加不覆写」的高速公路，各层往里写入增量。

**追问点/易错点**：
- 易错（网上真有）：「残差解决退化现象（过拟合）」——退化指深层网络训练误差反而更高，不是过拟合，两回事。
- 追问 Pre-LN 下残差流的代价：信号逐层累积，可能出现 massive activations、深层贡献变弱。

**来源**：GitHub wdndev（梯度 1+f′(x) 版答法）；X @amitiitbhu 长文及 residual stream 现代讲法。

## Q13. 为什么 Transformer 块使用 LayerNorm 而不是 BatchNorm？LayerNorm 在 Transformer 的位置是哪里？

**标准答案**：LayerNorm 对每个 token 在 d_model 特征维上归一化，不依赖 batch 大小和序列长度，训练和推理行为一致，适合变长序列、小 batch 和自回归逐 token 推理。BatchNorm 按通道跨 batch 统计，依赖 batch 大小、推理时要用 running statistics，padding 还会污染统计量，在序列任务里不合适。

位置要分两代讲：原版是 Post-LN，形式是 LN(x + Sublayer(x))，LN 在残差相加之后；现代 LLM 主流是 Pre-LN，形式是 x + Sublayer(LN(x))，LN 挪到子层内部、残差通路保持干净，堆叠末尾再加一个 final LN。Pre-LN 深层更易训练、对 warmup 不那么敏感，所以现代模型几乎全用它。更进一步，很多现代模型用 RMSNorm 代替 LayerNorm：去掉减均值和偏置 β，只按均方根缩放（LLaMA 等）。

**追问点/易错点**：
- 这是与旧标准答案最大的出入点：只答「LN 在残差之后」是 2017 版答案，必须补 Pre-LN 现代版。
- 有争议说法别当定论：wdndev 称「Pre-LN 更易训但最终效果通常不如 Post-LN」（引苏神博客），学界有争议，面试时提了要标注是观点。
- Harvard Annotated Transformer 代码里写的是 Pre-LN 形式并注明与论文不同，引用时别搞混。

**来源**：X @qaisdotai（2130255127344975984，Post/Pre-LN 之辨）、@nevera_m（Pre-LN 代价）；GitHub wdndev、Devinterview（Pre-RMSNorm）、harvardnlp。

## Q14. 简答讲一下 BatchNorm 技术，以及它的优缺点。

**标准答案**：BatchNorm 对每个通道在 batch 维度（图像任务还含空间维）上计算均值和方差，把激活归一化到均值 0、方差 1，再用可学习的 γ、β 做缩放和平移，恢复表达能力。优点：允许更大学习率、减弱对初始化的依赖、加速收敛，还带一点正则化噪声。缺点：batch 小时统计量不准；训练用 batch 统计、推理用 running mean/var，行为不一致；样本之间引入依赖；不适合 RNN 和变长序列。

**追问点/易错点**：
- 加分点：BN 原论文用「内部协变量偏移（ICS）」解释其作用，后续工作质疑了这一解释，BN 的收益更可能与损失曲面平滑有关——提一句显功底。
- 这题 X 只有专篇标题、小红书无正文，靠 GitHub wdndev。

**来源**：GitHub wdndev（ICS 质疑点）；X @pallavishekhar_ 系列目录（BatchNorm vs LayerNorm 专篇标题）。

## Q15. 简单描述一下 Transformer 中的前馈神经网络？使用了什么激活函数？相关优缺点？

**标准答案**：FFN 是逐位置的两层全连接网络：FFN(x) = 激活(xW1+b1)W2+b2，中间维通常是 4×d_model（原版 512→2048），所有位置共享同一组参数。分工上注意力负责 token 之间的信息混合，FFN 负责每个 token 独立的非线性变换，它占了模型参数的大头。原版激活用 ReLU；BERT、GPT 用 GELU；LLaMA 等现代模型用 SwiGLU。优缺点：ReLU 简单、产生稀疏激活，但负半轴梯度为 0，有神经元死亡问题；GELU 平滑、负区保留小梯度，效果常更好，代价是计算更贵；SwiGLU 是门控结构，(SiLU(xW_gate) ⊙ xW_up)W_down，三组矩阵，为保持总参数量中间维常取约 2/3×4d_model。

**追问点/易错点**：
- 易错：wdndev 的 GLU/SwiGLU 公式写错了，以 Devinterview 的公式为准，别背错版。
- 追问「为什么中间维要扩 4 倍」：给逐 token 变换足够容量；SwiGLU 时为何改 2/3：三组矩阵保参数量。

**来源**：GitHub Devinterview（SwiGLU 公式正确）、wdndev（公式有误已剔除）；X @techNmak 清单（ReLU/GELU vs SwiGLU）、@amitiitbhu 长文（FFN 分工）。

## Q16. Encoder 端和 Decoder 端是如何进行交互的？

**标准答案**：通过 cross-attention（Encoder-Decoder 注意力）交互：Q 来自 Decoder 上一个子层的输出，K、V 来自 Encoder 的最终输出。Decoder 的每一层都做一次 cross-attention，所以 Decoder 在生成每个位置时，都能按需「对齐」到源序列的不同部分，动态决定看源句的哪里。这替代了旧 seq2seq 里把源句压成一个固定向量的做法。

**追问点/易错点**：
- 易错：说 cross-attention 的 K、V 来自 Decoder 自己（那是自注意力）；或含糊描述成「转置维度做两次矩阵乘法」。
- 追问：decoder-only 模型没有 cross-attention，因为没有独立的 Encoder，输入输出在同一序列里靠 causal mask 区分。

**来源**：X @amitiitbhu 长文；GitHub wdndev；小红书《Transformer面试常见八股》（含 Cross Attention 节）。

## Q17. Decoder 阶段的多头自注意力和 Encoder 的多头自注意力有什么区别？（为什么 Decoder 自注意力需要进行 sequence mask）

**标准答案**：区别在可见范围：Encoder 自注意力是双向的，每个位置能看全句；Decoder 自注意力必须 causal，位置 i 只能看 ≤i 的位置，靠下三角的 sequence mask（causal mask）把未来位置的分数置 −∞ 实现。原因：生成是自回归的，训练时用 teacher forcing 一次喂入整段右移的目标序列，如果不 mask，模型能直接看到未来的真实 token，等于泄漏答案，学不到预测能力，且与推理时只能看已生成内容的情况不一致。Mask 保证训练和推理的信息条件一致。

**追问点/易错点**：
- 追问 mask 的两种：padding mask（Q8）和 causal mask 别混；Decoder 里两者要合并。
- 追问 cross-attention 要不要 causal mask：不要，它看的是 Encoder 输出，源句是完整给定的，只需 padding mask。

**来源**：GitHub wdndev、aceliuchanghong（此题口径一致）；X @amitiitbhu 长文（causal masking）；小红书《Transformer面试常见八股》。

## Q18. Transformer 的并行化体现在哪个地方？Decoder 端可以做并行化吗？

**标准答案**：训练时所有位置的 Q/K/V 投影、注意力矩阵、FFN 都是矩阵运算，一次算完整个序列，位置之间没有顺序依赖，不像 RNN 必须等 h_{t−1} 算完才能算 h_t。层与层之间仍是串行的，注意力代价是 O(n²·d)。Decoder 分两种情况：训练时靠 teacher forcing 加 causal mask 一次喂入整段目标序列，可以并行；推理时自回归逐 token 生成，位置之间不能并行（只能在 batch、beam 维度并行），这也是 KV cache 存在的原因。

**追问点/易错点**：
- 答「Decoder 能并行」必须带前提（训练 + teacher forcing + causal mask），只说能并行会被追问打穿；这是 X 上 techNmak 清单的招牌题。
- 严谨说法：位置间无顺序依赖、可并行计算，但每个位置的输出依赖全部输入，需先完成 embedding 和投影，不是「完全独立」。

**来源**：X @techNmak 25 题清单、@amitiitbhu 长文；GitHub wdndev。

## Q19. Transformer 训练的时候学习率是如何设定的？Dropout 是如何设定的，位置在哪里？

**标准答案**：原版用 Adam，β1=0.9、β2=0.98、ε=1e-9。学习率是 warmup 加衰减的 schedule：lrate = d_model^(−0.5) · min(step^(−0.5), step · warmup_steps^(−1.5))，warmup_steps=4000。即先随 step 线性升高，4000 步后按 1/√step 衰减；d_model=512 时峰值约 7.0e-4。Warmup 的理由是训练初期参数随机、梯度方向不稳（Post-LN 尤其敏感），先用小学习率稳住再放大。Dropout 原版 P_drop=0.1，位置有三处：embedding 与位置编码之和之后、每个子层输出在残差相加之前、注意力权重上。现代补充：大模型预训练常把 dropout 设为 0，学习率改用 warmup 加 cosine 衰减。

**追问点/易错点**：
- 易错（网上流传版）：「测试时整体乘 dropout 比率」是老式写法；PyTorch 是 inverted dropout，训练时已除以 (1−p) 缩放，测试时切 eval 模式关掉即可，不要再乘。
- 别混：微调配置里的 warmup_ratio=0.03/0.1 不是原版设定。
- 这题是三来源覆盖最差的一题（小红书、X 均无好来源，中文仓库答错），公式靠 Harvard Annotated Transformer 补齐。

**来源**：GitHub harvardnlp/annotated-transformer（warmup=4000、Dropout 位置）；wdndev 此题有误已剔除。

## Q20. 为什么使用 KV cache？

**标准答案**：KV cache 只用于自回归推理。生成第 t 个 token 时，前面所有 token 在每一层的 K、V 都不会变，如果每步都重算整段前缀，投影和注意力会重复计算 t 次。缓存之后，新 token 只需算自己的 Q（外加新增的一组 K、V 并追加进缓存），再与全部缓存的 K 算分数、对缓存的 V 加权。不缓存 Q 是因为未来 token 只需要拿自己的 Q 去查过去的 K，过去的 Q 不再被用。代价是显存：缓存量约 2 × 层数 × 序列长 × KV 头数 × head_dim × batch × 每元素字节数，而且 decode 阶段每步要把整个 cache 读一遍，推理变成访存受限（memory-bound）。缩小手段：MQA/GQA 减少 KV 头数、量化、PagedAttention 分页管理。

**追问点/易错点**：
- 易错（网上真有）：「KV cache 缓存的是算过的注意力矩阵」——缓存的是 K、V 张量，不是注意力矩阵。
- 不严谨说法：「KV cache 让推理变成 O(n)」——每步注意力仍要扫过 t 个缓存位置，单步 O(t·d)，全程仍是二次量级，省的是重复投影与重复计算。
- 现代答法要带公式和 memory-bound，只答「避免重复计算」是旧版答案。

**来源**：X @say_lee_x KV cache 第一性原理帖（2129892519534055682，含大小公式）、@kmeanskaran 注意力变体帖；GitHub wdndev LLaMA2 章节（MQA/GQA）、Devinterview（O(n) 说法已修正）；小红书《字节大模型Agent 算法一面》（69bfb28a000000001e00fbd3，面经含 KV Cache 题）。

---

## 附：三来源覆盖情况小结

- **小红书**（40 条）：考点与题单最全，面经证明这些题确实在考（如阿里通义手撕 Encoder、字节面经问 KV Cache）；但答案正文多在图片里，文字描述只能核对考点，不能当答案出处逐句引用。
- **X**（6 次搜索）：现代讲法最强（RoPE 五法、KV cache 公式、Pre-LN 之辨、单头不可解释的修正）；但 Q6、Q7、Q8、Q9、Q11、Q14、Q19 无正文级来源，高赞帖营销成分高。
- **GitHub**（4 个仓库核对）：公式与细节口径的主来源；wdndev 覆盖最全但有错误（Q15 公式、Q19 dropout、Q3 外推自相矛盾），aceliuchanghong 错误较多（Q2、Q4、Q12、Q16、Q20），均已在各题易错点标注、未采信错误版本；Q19、Q11 靠 Harvard 原论文实现补齐。
