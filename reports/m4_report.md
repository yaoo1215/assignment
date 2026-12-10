# M4 实验报告

## 实现与版本

代码来源 commit、主要修改与排错记录。

reports/m4_submission保存 M4 训练实验的配置、运行曲线、逐步指标、数据与代码来源信息，以及生成样本。补充完成后，该目录还应包含实验报告、提交清单和固定 batch 过拟合/恢复验证结果。训练 checkpoint 不放入提交包。

## 正确性

- 阶段验收结果；输入/目标错一位的例子。
uv run python -m lab_tools.check m4      
→ 86 passed in 2.36s
例子：
data   = [10, 20, 30, 40]
input  = [10, 20, 30]
target = [20, 30, 40]
说明位置t的输入token要预测下一个 token，所以：
x_t=data[s+t],
y_t=data[s+t+1]
如果 input 和 target 没错开一位，模型可能只是在预测当前 token，而不是下一个 token。

- 固定 batch 过拟合初始/最终 loss。
迭代次数	100
初始 loss	5.7064
最终 loss	0.000516

- 连续训练与恢复训练的差异，恢复了哪些状态。
continuous_losses = [5.678736, 5.668385, 5.712059]
resumed_losses    = [5.678736, 5.668385, 5.712059]
recovery_max_abs_diff = 0.0

- 梯度累积与一次大 batch 的对照。
 uv run pytest milestone_tests/test_m4.py \
  -k test_gradient_accumulation_matches_full_batch -q
  1 passed, 6 deselected in 1.22s
 在固定随机种子和相同模型初始参数下，使用同一批数据分别进行一次完整 batch 计算和多个 microbatch 梯度累积。测试比较两者更新前的梯度，结果符合预设误差范围，说明梯度累积实现与完整 batch 的梯度一致
- 一个实际排查的问题、证据与修复。
现象：训练第一次只记录到第 200 步，日志末尾停在 step 200。
排查证据：`metrics.jsonl` 最后一条是 step 200，检查点 last.pt 存在；配置的目标步数是 500。
处理：用--resume var/m4_gpu_pilot/last.pt恢复训练。
结果：最终到 step 500，"status":"complete"。

## 短训练

数据/tokenizer 标识、模型配置、训练 token 数、精度、耗时、验证范围、曲线；说明实际配置与选择原因。

数据与版本：使用课程数据 train.npy / valid.npy 和课程 tokenizer
data_identity = 06d170db…7055df，tokenizer_sha256 = 97a67f7f…f138796，
code_sha256 = cac99334…1d3c12f。随机种子 42。

模型配置：4 层 Transformer，d_model=256，8 头，d_ff=704，context_length=256，
vocab_size=10000，RoPE、RMSNorm、SwiGLU，不共享输入输出 embedding，共 8,333,568 参数。

训练配置：microbatch=8，梯度累积=4，有效 batch 32 个序列；每步 8×4×256=8192 token，
共 500 步，即 4,096,000 训练 token。AdamW（β1=0.9，β2=0.95，weight_decay=0.01，
eps=1e-8，梯度裁剪 1.0）；前 20 步线性 warmup 到 1e-3，之后 cosine 衰减到 1e-4。
使用 FP32 精度，设备为 CUDA（torch 2.11.0+cu130）。

耗时：metrics.jsonl 的 wall_seconds 从进程启动累计。step 0 为 14.67 s（启动、数据加载和
首次验证），step 500 为 54.62 s，因此整次运行端到端约 54.6 s，其中 500 步训练段约 39.9 s，
约 1.0×10^5 token/s（端到端约 7.5×10^4 token/s）。

验证范围与曲线：每 100 步在 valid.npy 的固定非重叠窗口上评估，每个评估点 64×8×256 = 131,072 个验证 token，共 6 个点；曲线见 curve.svg（横轴为训练 token，纵轴为验证 loss）。
验证 loss 由 9.2483 降至 3.6855（100 步）、3.1676（200 步）、2.9335（300 步）、
2.8256（400 步）和 2.7782（500 步），最终 perplexity≈16.1。最终训练 batch loss 为 2.8654，
末 20 步均值 2.7961。初始验证 loss 接近 ln(10000)≈9.21 的均匀分布水平。

实际配置与选择原因：直接采用课程示例 m4_pilot，没有为追求更低 loss 调参。4.1M token 的规模在当前 GPU 上约一分钟即可完成，足以跑通“数据→训练→验证→保存”的完整链路，
有效 batch 32 加 20 步 warmup 使早期训练较稳定；
每 100 步用 131k token 验证，既降低单 batch 噪声，又只增加很少时间。

## 生成

固定 prompt、随机种子、temperature/top-p、生成记录；解释最后位置 logits、EOS 与上下文截断。

项	值
prompt	Once upon a time
prompt_ids	[430, 439, 259, 398]
temperature / top-p / seed	1.0 / 0.9 / 42
max_new_tokens	128
实际生成 token 数	105（含结尾 `<）
checkpoint_step	500
data_identity / tokenizer	与短训练一致
生成时使用最后一个位置的logits预测下一个token；
遇到EOS时停止；
prompt太长时只保留最近的context_length个token作为上下文。

## 流程理解

说明一段训练或生成核心代码，以及验证时确认的一个不变量。

def train_step(model, optimizer, batches, max_norm=1.0, precision="fp32"):
    if not batches:
        raise ValueError("batches 不能为空")
    optimizer.zero_grad()
    total_loss = 0.0
    for x, y in batches:    
        loss = forward_loss(model, x, y, precision)
        if not torch.isfinite(loss):
            optimizer.zero_grad()
            raise FloatingPointError("训练 loss 非有限")
        (loss / len(batches)).backward()
        loss = loss.detach().item()
        total_loss += loss
    clip_gradients(model.parameters(), max_norm)
    optimizer.step()
    return total_loss / len(batches)
说明：
train_step完成一次参数更新。函数先检查microbatch列表非空，并清除上一轮留下的梯度。随后对每个microbatch计算交叉熵；如果loss不是有限值，就清除已经累积的梯度并报错，避免使用无效梯度更新参数。每个microbatch的loss除以累积次数后进行反向传播，从而得到平均梯度。全部microbatch处理完后，函数进行全局梯度裁剪，再调用optimizer.step()更新一次参数。函数返回各microbatch loss的平均值用于记录。

验证的不变量是：对于相同模型参数和相同数据，将一个batch拆成多个等大的microbatch并累积梯度，所得梯度应与直接使用完整batch计算的梯度相同或在浮点误差范围内一致。