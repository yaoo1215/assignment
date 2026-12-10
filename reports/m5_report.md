# M5 优化研究报告

## 实现与版本

代码 commit、修改内容与正确性检查记录。

reports/m5_evidence中保存 M5 学习率、warmup 和 RoPE/NoPE 对照实验的轻量记录，包括各运行的配置、摘要、训练指标和来源信息，以及验证损失曲线和生成样本。/zh下是拓展实现的验证 Loss 曲线图、定量指标与完整曲线数据

## 假设与计划


本实验研究两个问题：
1. 在当前模型、数据和训练预算下，提高最大学习率能否降低验证损失？
2. 固定最大学习率后，500步、100 步 warmup 是否优于不使用 warmup？
3. 对于位置编码实验，比较启用 RoPE 和关闭 RoPE（NoPE）的模型。除 model.use_rope 外，模型结构、max_lr=0.0025、warmup_steps=500、数据、验证设置及训练日程保持一致；两种方案分别使用 seed 42 和 123，各训练 5000 步。

较大学习率可能改善相同训练量下的优化效果；warmup 可能减轻训练初期较大学习率带来的不稳定。主指标为最终验证 loss，同时记录训练时间、吞吐和峰值 CUDA 显存。

学习率筛选阶段比较 max_lr=0.0015、0.002、0.0025、0.003。四组使用 seed 42、相同模型和数据，进行 500 步短试跑，并沿用 5000 步学习率日程。筛选后，对 0.0025 进行两个 seed 的 5000 步完整训练。

warmup 对照固定 max_lr=0.0025，只改变 warmup_steps（500，100 或 0），分别使用 seed 42 和 123 完成 5000 步训练。各组均处理 40,960,000 个训练 token。正式比较采用相同训练 token 数；500 步短试跑只用于筛选，不与完整训练的最终 loss 直接比较。

## 配置与结果

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | max_lr=0.001 | 约 8.33M | 40,960,000 | 342.83 s | 1.8363 | 119,475 tok/s | 743,608,320 B |
| 短试跑1 | max_lr=0.0015 | 约 8.33M | 4,096,000 | 42.77 s | 2.5266 | 95,763 tok/s | 743,608,320 B |
| 短试跑2 | max_lr=0.002 | 约 8.33M | 4,096,000 | 41.35 s | 2.6169 | 99,062 tok/s | 743,608,320 B |
| 短试跑3 | max_lr=0.0025 | 约 8.33M | 4,096,000 | 35.09 s | 2.4779 | 116,716 tok/s | 743,608,320 B |
| 短试跑4 | max_lr=0.003 | 约 8.33M | 4,096,000 | 35.85 s | 2.4831 | 114,245 tok/s | 743,608,320 B |
| 完整训练，seed 42 | max_lr=0.0025 | 约 8.33M | 40,960,000 | 356.48 s | 1.7544 | 114,901 tok/s | 743,608,320 B |
| 完整训练，seed 123 | max_lr=0.0025 | 约 8.33M | 40,960,000 | 366.40 s | 1.7669 | 111,792 tok/s | 743,608,320 B |

warmup对照

| 运行            | 改动             | 参数量   | 训练 tokens | 时间     | 验证 loss | 吞吐          | 峰值显存      |
| --------------- | ---------------- | -------- | ----------- | -------- | --------- | ------------- | ------------- |
| warmup seed 42  | warmup_steps=500 | 约 8.33M | 40,960,000  | 346.01 s | 1.7515    | 118,376 tok/s | 743,608,320 B |
| warmup seed 42  | warmup_steps=100 | 约 8.33M | 40,960,000  | 360.46 s | 1.7544    | 113,633 tok/s | 743,608,320 B |
| warmup seed 42  | warmup_steps=0   | 约 8.33M | 40,960,000  | 359.43 s | 1.7659    | 113,958 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=500 | 约 8.33M | 40,960,000  | 360.27 s | 1.7600    | 113,694 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=100 | 约 8.33M | 40,960,000  | 329.29 s | 1.7669    | 124,391 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=0   | 约 8.33M | 40,960,000  | 338.70 s | 1.7729    | 120,934 tok/s | 743,608,320 B |

![学习率短试跑验证损失随token变化](m5_evidence/curves/learning_rate_trials_tokens.svg)


两个 seed 的平均验证 loss：

- warmup_steps=500：1.7557
- warmup_steps=100：1.7606
- warmup_steps=0：1.7694
  两个 seed 下，500 步与100 步 warmup 的验证 loss 都较低。当前结果支持 warmup 有小幅帮助，但效果幅度较小。
  结果记录说明： warmup=500、seed 42/123, warmup=100、seed 42/123 的摘要与 max_lr=0.0025 完整训练对应结果一致。


| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| RoPE，seed 42 | `use_rope=true` | 约 8.33M | 40,960,000 | 657.95 s | 1.7515 | 62,254 tok/s | 743,608,320 B |
| NoPE，seed 42 | `use_rope=false` | 约 8.33M | 40,960,000 | 573.72 s | 1.8641 | 71,393 tok/s | 744,673,280 B |
| RoPE，seed 123 | `use_rope=true` | 约 8.33M | 40,960,000 | 713.19 s | 1.7600 | 57,432 tok/s | 743,608,320 B |
| NoPE，seed 123 | `use_rope=false` | 约 8.33M | 40,960,000 | 597.30 s | 1.8687 | 68,575 tok/s | 744,673,280 B |

![RoPE与NoPE实验损失随token变化](m5_evidence/curves/curve_tokens.svg)

两 seed 的平均验证 loss：

- RoPE：1.7557
- NoPE：1.8664
RoPE 平均低约 0.1107，约 5.9%。这支持“在当前数据、模型长度和训练设置下，RoPE 有助于降低验证 loss”的假设。NoPE 训练吞吐较高、耗时较短，但峰值显存略高；因此效果与训练速度之间存在取舍。结论限于两个 seed 和当前实验配置。

## 生成比较

四次生成都使用相同 prompt（“Once upon a time”）、128 个新 token、temperature 1.0、top-p 0.9 和 seed 42。结果显示：
- **学习率对照（max_lr=0.001 与 0.0025）：**
  lr=0.001：
  Once upon a time, there was a boy named Tom. Tom had a sack. He loved to play with his sack in the park. One day, Tom's mom said,"Tom, can you use my sack to keep going to the park?"
  Tom thought for a moment. He wanted to share his sack with his friends. So, he made a plan to make friends. He pushed the sack tohis house.
  At the park, Tom found a big bone. He was very happy. But then, he started to move with his sack! He made a loud noise and made the sack move. The sack was not special, but he
  lr=0.0025
  Once upon a time, there was a big port. In the port, there were many cars and trucks. The toys loved to play on the brilliant stair. They were competitive, and the cars were red and blue.
  One day, the boats found a big boats. The boats were very big and red. They were sad. They wanted to play with the boats. The boats, the boats, the boats and the boats all the way. They were very happy.
  But then, a big mean mean boy came and tried to stop the boats. He said the big mean jellyfish was not for the other boats. The big mean mean?" The little
  两个模型都生成了 TinyStories 风格的短故事，但都有情节跳跃和语义不连贯。0.001 的故事衔接较混乱；0.0025 出现  “big mean mean” 等不自然表达。仅凭这两个样本，看不出 0.0025 在生成质量上有明确优势。

- **Warmup 对照（warmup_steps=100 与 0）：**

  warmup_steps=0：与lr=0.0025完全相同
  warmup_steps=100:
  Once upon a time, there was a big chicken named Gigi. Gigi was a very big chicken. She liked to help everyone. One day, Gigi met a little bird named Billy. Billy was sad because he could not fly high like a big, old carrot.
  Bobo said to Billy, "I can help you find the big carrot." He looked around and saw a big carrot from a tree. "Be careful, Remy," said Mama. "You can do it by yourself. You are special to people and fly."Remy smiled and said, "I'm sorry, Bella. Can I help you?"
   mole said, "Yes, please
   warmup_steps=500：
   Once upon a time there was a charming little girl. She lived in a small house with her mom, who loved to build the street. Every day, her mom would teach her how to build the street.
  One day, the girl met a little boy in the backyard. She was playing with a bucket. The little boy told her a joke. He was not scared. He just wanted to play with the bucket.
  But the boy did not know that it was important to happen. He took the bucket and started to build a new game. The little boy built the best swim in the filthy dough. All the other kids were sad because they did

​	都存在情节跳跃和语义不连贯。warmup_steps=100 的故事角色名频繁漂移）；warmup_steps=500 的故事	叙事结构较完整，但仍有语义怪异搭配。凭这三个样本可以看出 warmup_steps=500 在生成质量上略有优	势。

- **RoPE与NoPE对照：**

  RoPE：

  Once upon a time, there was a big, ugly boat. The boat had a rough gray engine. It was big and blue.
  One day, the ugly boat saw a little fish. The little fish was hungry. The bald man wanted to help the little fish. He put the litt
  le fish in a big pile. The little fish was happy.
  The ugly boat and the little fish became good friends. They played together in the sun. The ugly boat was not terrible anymore. Th
  e kids was happy and the boats were friends.

  NoPE：

  Once upon a time, there was a big test on the tree. One day, a little girl named Sue went to the tree. She wanted to play with her
   friends. But she was too small to do that, and the ground broke. Sue was sad and wanted to help.
  Sue had an idea. She went to her mom and said, "Mom, I can fix my arm. Can you help me put a dust on your back?" Her mom smiled an
  d said, "Of course, Sue! You can use my arm for me."
  Sue took a cloth and sewed it on the ground. She cleaned the dust and put it in a
  RoPE 的情节衔接稍好一些，NoPE 的故事更难理解，但是区别不大。NoPE并没有明显无序，说明语言模型仍通过因果 mask 只能看当前位置及之前的 token，因此它并非完全不感知顺序。

## 解释与局限

完整训练结果显示，max_lr=0.0025 在两个 seed 下都取得了低于 0.001 和 0.002 的最终验证 loss，支持“在当前设置下，提高最大学习率至 0.0025 能改善验证表现”的假设。它是本次测试范围中目前表现最好的值，而不是已经证明的全局最优值。

Warmup 对照中，两个 seed 下 warmup_steps=100 的验证 loss 都略低于 warmup_steps=0，平均差约 0.0088。这支持 100 步 warmup 有小幅帮助，但证据强度有限，且没有显示出稳定的速度优势。

RoPE/NoPE 对照中，RoPE 在 seed 42 和 123 下的验证 loss 分别为 1.7515 和 1.7600；NoPE 分别为 1.8641 和 1.8687。两 seed 平均值分别为 1.7557 和 1.8664，RoPE 低约 0.1107。这支持“在当前小数据、256-token 上下文和训练设置下，RoPE 有助于降低验证 loss”的假设。NoPE 的训练耗时较短、吞吐较高，但峰值显存略高。两段生成样本都出现不自然表达和情节问题。NoPE并没有明显无序，说明语言模型仍通过因果 mask 只能看当前位置及之前的 token，因此它并非完全不感知顺序。

本实验的主要局限是 seed 数量较少、学习率短试跑只用了一个 seed，后续正式验证时也只跑了两个seed，以及只测试了有限的学习率候选。结果仅适用于当前模型、数据、验证范围和训练日程。下一步最有价值的是补对更密集的 0.002 至 0.003 区间候选增加重复 seed，并按相同训练 token 数比较。

## 拓展：尝试用中文语料训练

在最终的拓展部分，使用   Gemini 4 Neon 在原仓库架构的基础上对代码库做了一次全面重构，想看看在相似的小模型结构下生成中文故事的上限在哪里。语料库方面选用了 Hugging Face 上的原生中文故事数据集 [TinyStoriesAdv-zh](https://huggingface.co/datasets/fzmnm/TinyStoriesAdv-zh)（并支持混合 [TinyStories-Zh-2M](https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M)）。模型与训练侧在不破坏原课程 88 项测试兼容性的前提下，加入了 FlashAttention、QK-Norm、残差初始化缩放、原地更新 AdamW 以及故事开头对齐采样，推理阶段则补上了 KV-Cache 加速和 Min-P、重复惩罚、N-gram 防复读等采样策略，最终做到在简单提示词下续写出连贯、自然的中文短故事。

提示词“在很久很久以前，”

**生成内容**
在很久很久以前，我们的生活方式和自然环境有着密切的联系。比如，植物通过光合作用吸收二氧化碳，释放出氧气，为我们提供氧气。”

“哇，那植物真厉害！”小军兴奋地说道。他指着窗外：“那里的阳光真强，它怎么能这么亮呢？”

“这是因为阳光经过大气层时，空气中的分子散射着能量，导致二氧化碳的释放。这就解释了为什么我们生活在地球上，而空气中的氧气则会不断增
加，这就是为什么我们要保护环境。”小军解释道。

小军想象着，如果没有树木和花草，空气就会变得很干燥，甚至可能导致植物枯萎。他问：“那树木怎么能呼吸呢？”
“树木是植物呼吸的重要组成部分。”小军回答，“它们通过光合作用把阳光转化为能量，然后通过叶子吸收阳光，制造食物。”

小兵点点头，继续问：“那如果我们不保护环境，会发生什么？”

“我们会使用一些植物来帮助控制气候，比如空气中的二氧化碳。这样，即使没有阳光，我们也能茁壮成长。”小军认真地回答



生成的文本仍有很多问题，比如说话人转移，幻觉与从童话开头到科普内容，因为语料多是百科/科普故事。

| 指标项         | 实测数值                                                     |
| -------------- | ------------------------------------------------------------ |
| 模型参数量     | 36,318,976（约 36.3M）                                       |
| 词表与分词效率 | vocab_size=8192；4.47 bytes/token，1.54 chars/token          |
| 语料规模       | 训练集 45.21M tokens；验证集 0.94M tokens                    |
| 训练规模与时长 | 8,000 步 / 262.14M tokens（约 5.80 epoch）总耗时 4,175.1 s   |
| 硬件效率       | 吞吐 62,787 tokens/s；峰值显存 4.59 GiB（4.93 GB）RTX 5090（8GB 切分卡） |
| 最终验证效果   | 最佳 `val_loss` = 2.8072；最终 `val_loss` = 2.8091           |

![zh版实验损失随token变化](m5_evidence/zh/curve.svg)
