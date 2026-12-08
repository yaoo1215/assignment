# 从分词器到语言模型：五阶段实验

本仓库是基于 Stanford CS336 Assignment 1 的课程版实现。

## 实现清单：新增与修改的代码文件

课程提供了全部框架、测试接线与工具（`lab_tools/`、`tests/`、`milestone_tests/`、`tokenizer_lab_tests/`、`configs/`、`templates/`、`docs/`）。本实现没有新增 Python 源文件，只填写了下列文件；另新增了 `reports/` 下的实验报告与小型证据（不含数据与 checkpoint）。

| 阶段 | 文件 | 修改内容 |
|---|---|---|
| M1 | `tokenizer_lab_code/naive.py` | A1–A4：加权 pair 计数、tie-break、非重叠合并、合并登记；`train_bpe` |
| M1 | `tokenizer_lab_code/tokenizer.py` | C1–C2：`Tokenizer` 的 `__init__`/`from_files`/`encode`/`encode_iterable`/`decode`，按 merge rank 编码、拼接 bytes 解码，special token 处理 |
| M1（选做） | `tokenizer_lab_code/incremental.py` | B1–B3：增量 pair 计数与 agenda 维护，逐轮与 A 版一致 |
| M2 | `transformer_lab_code/layers.py` | Linear、Embedding、RMSNorm、SwiGLU、RoPE 等基础层 |
| M2 | `transformer_lab_code/attention.py` | softmax、缩放点积注意力、因果 mask、多头自注意力 |
| M2 | `transformer_lab_code/model.py` | Transformer Block 与 `TransformerLM` 组装 |
| M3 | `training_lab_code/losses.py` | 数值稳定的交叉熵 |
| M3 | `training_lab_code/optimizer.py` | AdamW、含 warmup 的 cosine 调度、全局梯度裁剪 |
| M4 | `training_lab_code/data.py` | 移位构造输入/目标与固定窗口验证批采样 |
| M4 | `training_lab_code/student.py` | 训练核心：梯度累积、验证、checkpoint 保存与恢复 |
| M4 | `generation_lab_code/sampling.py` | temperature / top-p 自回归采样、EOS 与上下文截断 |
| M5 | 无新增源文件 | 复用 M1–M4 实现，通过配置与实验清单完成受控对照 |

非代码改动：`.gitignore` 增加运行产物忽略规则，`uv.lock` 随 `uv` 版本更新。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)。原始许可证保留于 [LICENSE](LICENSE)。课程版增加中文引导、填空框架和分阶段验收，保留核心算法的学习任务。
