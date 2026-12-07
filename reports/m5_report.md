# M5 优化研究报告

## 实现与版本

代码 commit、修改内容与正确性检查记录。

## 假设与计划


本实验研究两个问题：
1. 在当前模型、数据和训练预算下，提高最大学习率能否降低验证损失？
2. 固定最大学习率后，100 步 warmup 是否优于不使用 warmup？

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
| warmup seed 42 | warmup_steps=500 | 约 8.33M | 40,960,000 | 346.01 s | 1.7515 | 118,376 tok/s | 743,608,320 B |
| warmup seed 42 | warmup_steps=100 | 约 8.33M | 40,960,000 | 360.46 s | 1.7544 | 113,633 tok/s | 743,608,320 B |
| warmup seed 42 | warmup_steps=0 | 约 8.33M | 40,960,000 | 359.43 s | 1.7659 | 113,958 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=500 | 约 8.33M | 40,960,000 | 360.27 s | 1.7600 | 113,694 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=100 | 约 8.33M | 40,960,000 | 329.29 s | 1.7669 | 124,391 tok/s | 743,608,320 B |
| warmup seed 123 | warmup_steps=0 | 约 8.33M | 40,960,000 | 338.70 s | 1.7729 | 120,934 tok/s | 743,608,320 B |

两个 seed 的平均验证 loss：
- warmup_steps=100：1.7557
- warmup_steps=100：1.7606
- warmup_steps=0：1.7694
两个 seed 下，500 步与100 步 warmup 的验证 loss 都较低。当前结果支持 warmup 有小幅帮助，但效果幅度较小。
结果记录说明： warmup=500、seed 42/123, warmup=100、seed 42/123 的摘要与 max_lr=0.0025 完整训练对应结果一致。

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

都存在情节跳跃和语义不连贯。warmup_steps=100 的故事角色名频繁漂移）；warmup_steps=500 的故事叙事结构较完整，但仍有语义怪异搭配。凭这三个样本可以看出 warmup_steps=500 在生成质量上略有优势。

## 解释与局限

完整训练结果显示，max_lr=0.0025 在两个 seed 下都取得了低于 0.001 和 0.002 的最终验证 loss，支持“在当前设置下，提高最大学习率至 0.0025 能改善验证表现”的假设。它是本次测试范围中目前表现最好的值，而不是已经证明的全局最优值。

Warmup 对照中，两个 seed 下 warmup_steps=100 的验证 loss 都略低于 warmup_steps=0，平均差约 0.0088。这支持 100 步 warmup 有小幅帮助，但证据强度有限，且没有显示出稳定的速度优势。

本实验的主要局限是 seed 数量较少、学习率短试跑只用了一个 seed，后续正式验证时也只跑了两个seed，以及只测试了有限的学习率候选。结果仅适用于当前模型、数据、验证范围和训练日程。下一步最有价值的是补对更密集的 0.002 至 0.003 区间候选增加重复 seed，并按相同训练 token 数比较。
