# M2 报告

- 姓名/学号 姚天佑 525033910026

## 张量形状

| 环节 | 输入形状 | 输出形状 | 哪个维度的含义发生变化 |
|---|---|---|---|
| Embedding | token_ids [B,T] | x [B,T,D] | 新增D维：[B,T]里的每个整数是词表索引，查表后变成D维向量；B、T不变 |
| Q/K/V 投影与拆头 | x [B,T,D] | [B,H,T,Dh] | D被拆成(H,Dh)，把一个长度为D的向量分成H个头，每个头有Dh个维度 |
| attention 分数和 softmax | q[B,H,T,Dh]、k[B,H,T,Dh] | 分数[B,H,T,T]，softmax后仍是[B,H,T,T] | Dh在点积中被求和消掉，最后两维是[Tq,Tk]：第i行、第j列表示第i个query token对第 j个key token的原始相关性分数。softmax沿最后一维key归一化 |
| 合头、输出投影 | [B,H,T,Dh] | [B,T,D] | H与Dh合并回单个D |
| FFN | [B,T,D] | [B,T,D] | 没有改变 |
| LM head | [B,T,D] | [B,T,V] | D变为V：从隐藏状态特征向量变为词表上每个token的未归一化预测分数 |

## 理解与验证

- Parameter、buffer、ModuleList 各有什么作用？
Parameter：参与训练、需要梯度更新的张量，会被优化器更新。
buffer：不参与梯度更新、但属于模型状态的常量张量。通常会跟着模型移动到 GPU，并保存在模型状态里。
ModuleList：用来登记一组子模块，这样PyTorch才能识别这些层，并正确管理它们的参数、设备迁移和保存加载。

- 为什么因果 mask 包含对角线？为何 softmax 沿 key 维度？
保留对角线：位置t预测下一个token时，可以看到当前及之前的全部信息，只屏蔽未来位置，因此主对角线j=t应保留。
沿key维做softmax：注意力分数形状[B,H,Tq,Tk]。固定的query位置，最后一维对应它对所有key的打分，沿这一维做softmax才能得到和为1的注意力权重分布，再对value加权求和。

- pre-norm 残差的两步数据流；模型为什么返回 logits？
数据流：令输入为x，注意力模块为A，前馈模块为F，归一化层为LN。一个pre-norm Block可以写成：
u = x + A(LN(x))
y = u + F(LN(u))
先归一化输入，再通过子模块处理，最后把结果加回残差主干。残差让原始信息有直接通路，也让梯度更容易传回前面的层。
返回logits：
训练更稳：交叉熵损失内部会用log_softmax合并计算，避免先softmax再取log带来的数值下溢。
推理更灵活：采样前可以直接在logits上做temperature缩放等，无需反复在概率和对数空间转换。

- 修改未来输入后的因果性检查；各参数是否有有限梯度？
因果性检查：保持位置0……t不变，只修改位置t之后的token，再比较模型在位置t的输出logits。如果注意力mask正确，两次logits应相同。若它们不同，则有误
各参数是否有有限梯度：在一个小batch上计算损失并执行反向传播，然后检查每个可训练参数的梯度：
- 梯度存在：param.grad is not None
- 梯度有限：所有元素都是有限值，没有NaN或正负无穷
- 通常还要检查梯度不是全部为零，否则该参数可能没有参与计算或梯度路径断开

## 资源

填写指定配置的参数量，并列出 QKV、QKᵀ、对 V 加权、O 投影、FFN 的矩阵形状与 FLOPs。说明 T 变长时变化最大的部分。无需运行大模型。

参数量：
每个 Transformer Block 包含 Q/K/V/O 投影、SwiGLU 的三个线性层，以及两个 RMSNorm：
部分	参数量
Q/K/V/O：4D^2	262,144
SwiGLU：3DF	540,672
两个 RMSNorm：2D	512
单个 Block	803,328
4 个 Block	3,213,312
输入 embedding：VD	2,560,000
输出 LM head：VD	2,560,000
最终 RMSNorm：D	256
总计	8,333,568，约 8.33M

矩阵形状与 FLOPs
运算	矩阵形状	FLOPs
Q/K/V 投影	3*([T,D]@[D,D]) 134,217,728
QKᵀ 	H*([T,Dh]@[Dh,T])	67,108,864
对V加权	 H*([T,T]@[T,D_h])	 67,108,864
O 投影	 [T,D]@[D,D]	    33,554,432
FFN	 w1,w3: [T,D]@[D,F]；w2: [T,F]@[F,D]  276,824,064

T变长时：
QKV、O投影、SwiGLU和LM head的FLOPs 都与T线性增长；QKᵀ和对V加权都与T^2平方增长。因此T翻倍时，前四项约变为2倍，后两项约变为4倍。序列变长后，注意力计算及其[B,H,T,T]中间结果会越来越显著。