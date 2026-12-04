# M1 报告：byte-level BPE 与编码器

## 1. 基本信息

- 姓名/学号：待填
- 代码 commit：`3b96687`（A1–A4、C1–C2、B1–B3 的实现位于工作区修改，尚未提交；提交后请更新此处）
- 环境：Windows 11 家庭版（中文版），Python 3.13.18，`uv` 0.13.8，CPU-only
  硬件：Intel Core i7-14650HX（16 核 / 24 逻辑线程），31.7 GB 内存

## 2. 验收命令与结果

```text
uv run python -m lab_tools.check m1
→ 49 passed in 0.84s
```

覆盖 A1–A4（加权计数、平局选择、非重叠合并、登记）、C1–C2（按 merge rank 编码、拼接 bytes 后解码）以及设施测试。
另外，选做 B 版测试也通过：

```text
uv run pytest tokenizer_lab_tests/test_incremental.py -q
→ 9 passed in 0.07s
```

## 3. 语料、词表大小与前几轮合并

语料 [tiny.txt](../tokenizer_lab_data/tiny.txt)（Windows CRLF 换行，含英文、中文、emoji、`<|endoftext|>` 边界和重复字符样例），SHA-256 `acdc0d10…b7a29`。

```text
uv run python -m tokenizer_lab_code.cli pretokenize --input tokenizer_lab_data/tiny.txt --output var/m1/counts.json
uv run python -m tokenizer_lab_code.cli train --cache var/m1/counts.json --variant naive --vocab-size 280 --trace --output var/m1/tokenizer.json
```

- 唯一 pre-token 数：33；pre-token 总出现次数：62
- 目标词表：280；实际词表：280 = 256 个基础字节 + 1 个特殊 token `<|endoftext|>` + 23 个合并，`merges = 23`
- 计时（CLI 元数据）：读缓存 `input_seconds ≈ 0.0016 s`，BPE 训练 `training_seconds ≈ 0.0015 s`

前 8 轮合并（频率为当轮加权 pair 频次）：

| 轮次 | pair（bytes） | 频次 | 合并结果 |
|---:|---|---:|---|
| 0 | `68` + `65` | 10 | `he` (6865) |
| 1 | `74` + `6865` | 7 | `the` (746865) |
| 2 | `61` + `6e` | 7 | `an` (616e) |
| 3 | `61` + `74` | 6 | `at` (6174) |
| 4 | `61` + `61` | 6 | `aa` (6161) |
| 5 | `20` + `746865` | 5 | ` the` (20746865) |
| 6 | `0d` + `0a` | 5 | `\r\n` (0d0a) |
| 7 | `ef` + `bc` | 3 | 全角标点的前两个字节 (efbc) |

几点观察：

- 语料是 CRLF，所以 `\r\n` 作为一个 pair 在早期就被合并（0d0a），解码时再把 CRLF 还原出来。
- 中文只有少量高频字被合并完整：`e5a5`+`bd`→`好`，`e4bd`+`a0`→`你`，再合并成 `你好`；`世界` 频次低，仍是逐字节 token。这说明 BPE 的合并完全由频次驱动，没有“按字符”的先验。
- emoji 🙂（`f0 9f 99 82`）只出现一次，因此保持 4 个单字节 token。
- 第 7 轮 `ef`+`bc` 是“半个汉字/全角字符”的字节前缀，后面 `efbc`+`8c`→`，`；这说明 token 边界与 UTF-8 字符边界无关，解码必须先把所有 bytes 拼起来。

## 4. `aaa` 的统计与合并为何不同

`Word(tokens, frequency)` 中，**一个 pre-token 出现多少次**与**它内部某个 pair 出现多少次**是两件事。A1 的 `count_pairs` 对每个 Word 调用 `adjacent_pairs`，得到重叠的局部计数，再乘以 `word.frequency`。

本语料中 `(a, a)` 的加权频次为 6：

- `Word((a,a,a,a), 1)` → 局部 `(a,a)` 计 3 次
- `Word((" ",a,a,a), 1)` → 局部 `(a,a)` 计 2 次
- `Word((" ",a,a), 1)` → 局部 `(a,a)` 计 1 次
- 合计 3 + 2 + 1 = 6，因此在第 4 轮被选中

但 A3 的 `merge_sequence` 是**从左向右、单次扫描、非重叠**的：`aaa` 只有第一个 `aa` 被合并，得到 `(aa, a)`，而不是 `(a, aa)`，也不是 `(aaa,)`；`aaaa` 得到 `(aa, aa)`。于是“统计时按重叠位置计数、合并时按非重叠消费”两者并不矛盾：前者决定选哪个 pair，后者决定一次合并把序列改成什么。编码阶段也复用 `merge_sequence`，对选中的最低 rank pair 反复合并，因此 `aaa` 的编码是 `[aa, a]`（`aa` 在词表中，`a` 是单字节）。

## 5. tie-break 与编码 merge rank 的含义

- **tie-break**：频次相同时比较 pair 的 **bytes 元组**字典序，取较大者。例如第 1 轮 `(a,n)` 与 `(t,he)` 频次都是 7，`('t','he') > ('a','n')`，所以先选 `(t,he)`；第 3、4 轮 `(a,t)` 与 `(a,a)` 都是 6，先选 `(a,t)`。选择规则与 Counter 的插入顺序无关，保证结果可复现。若按拼接后的 bytes 比较，`ab+c` 与 `a+bc` 都会得到 `abc`，会产生歧义，因此必须比较元组本身。
- **merge rank**：`merges` 列表的下标，即该合并在训练中诞生的顺序。编码新文本时，`encode_pretoken` 每步在**当前符号序列中找出 rank 最小（训练中最早出现）的相邻 pair** 并合并，重复到没有可合并 pair 为止。它不使用当前文本的频次，也不做最长匹配，因此 `Tokenizer` 对同一段 text 的切分与训练时的合并历史一致。

## 6. 中文、emoji、特殊 token 的编码解码记录

模型：`var/m1/tokenizer.json`（280 词表）。下表为 `encode` 得到的 ID、对应词条 bytes 以及 `decode` 结果；全部满足 `decode(encode(s)) == s`。

| 输入 | IDs | 词条（hex） | decode |
|---|---|---|---|
| `hello world!` | 267, 271, 111, 114, 108, 100, 33 | 68656c6c6f / 2077 / 6f / 72 / 6c / 64 / 21 | `hello world!` |
| `你好` | 279 | e4bda0e5a5bd | `你好` |
| `你好，世界！` | 279, 274, 228, 184, 150, 231, 149, 140, 264, 129 | e4bda0e5a5bd / efbc8c / e4 / b8 / 96 / e7 / 95 / 8c / efbc / 81 | `你好，世界！` |
| `🙂` | 240, 159, 153, 130 | f0 / 9f / 99 / 82 | `🙂` |
| `你<|endoftext|>好` | 278, 256, 276 | e4bda0 / 3c7c…7c3e / e5a5bd | `你<|endoftext|>好` |
| `<|endoftext|>` | 256 | 3c7c656e646f66746578747c3e | `<|endoftext|>` |

要点：

- `你好，世界！` 中 `，` 是完整的 token 274（efbc8c），而 `世`/`界` 是逐字节 token；`！` 被切成 `efbc`+`81`，其中 `efbc` 复用了 `，` 的前缀 token 264。**同一段字节被不同字符共享**，只有拼接后整体 UTF-8 解码才能还原。
- `你<|endoftext|>好` 说明特殊 token 是硬边界：`你` 与 `好` 没有被合并成 `你好`（尽管词表里存在 279），特殊 token 也没有被吞进普通 pre-token。
- `aaaa aaa aa a` → `261,261,32,261,97,32,261,32,97`，与第 4 节的分析一致。

## 7. 为什么 roundtrip 不能独立证明编码正确

`decode(encode(s)) == s` 只证明 **encode 的逆存在且被正确实现**，不证明 encode 采用了训练学到的合并规则。例如下面这些错误实现仍然能完美 roundtrip：

- 完全不合并，每个 UTF-8 字节一个 token（`vocab` 里仍有训练出的词表，但编码只用单字节 ID）；
- 用“最长匹配”或“当前文本频次”贪心合并，而不是按 merge rank；
- 把特殊 token 当普通文本编码（或反过来），只要解码时一致，往返仍然成立。

这些实现会产出与训练不一致的 token 序列，直接影响下游模型的 token 分布与压缩率。因此必须额外断言**具体 ID 序列**（本阶段由 `test_c1_rank_not_frequency_or_longest_match`、`test_c1_multi_step_merge` 等测试检查），并核对 A/B 两版每轮 pair、频次和最终 merges 一致，才能说明编码规则正确。

## 8. 选做 B 版：一致性、重复计时与解释

- 一致性：`compare --debug` 在 `tests/fixtures/tinystories_sample.txt`（277 个唯一 pre-token，901 次出现，词表 500）上逐轮比对，`equal: true`，每轮 pair、频次、最终 vocab/merges 完全一致；`--debug` 下 B 版每轮还调用 A1 全量重算校验局部更新。
- 重复计时（去掉 `--debug`，同一缓存，交替运行顺序，各跑 3 次，仅统计 BPE 训练时间，不含输入准备）：

| 次数 | 顺序 | A 版 naive | B 版 incremental | 加速比 |
|---:|---|---:|---:|---:|
| 1 | A→B | 0.1167 s | 0.0103 s | 11.34× |
| 2 | B→A | 0.1142 s | 0.0101 s | 11.28× |
| 3 | A→B | 0.1085 s | 0.0108 s | 10.09× |

- 资源条件：Windows 11 / i7-14650HX / 31.7 GB RAM / Python 3.13.18，单机 CPU，词表 500，样本语料约 3.8 KB。
- 解释：A 版每轮重新扫描全部 pre-token（O(轮数 × 序列总长)）；B 版只对索引中受影响的 word 做局部差值更新，并用 agenda 维护候选 pair，因此随词表增大差距会更明显。样本很小，绝对时间都在 10 ms 量级，加速比只说明算法复杂度差异，不代表全量语料的绝对耗时。`--debug` 那一次 B 版反而更慢（0.303 s vs 0.105 s），因为每轮额外做了 A1 全量校验，不能用作加速比。

## 9. 选做原规模训练

未做。仓库 `data/` 下只有课程 demo 数据（`manifest.json`、`source_train.txt`、`tokenizer.json`、`train.npy` 等），没有 TinyStoriesV2-GPT4 或 OWT 全量明文，因此未产生 10K / 32K 词表模型，也没有对应的缓存校验和、分项耗时与峰值内存记录。此项留作扩展。

## 10. 选做语料分析

未做。原因同上：缺少 TinyStories / OWT 训练与验证明文，无法给出两版词表的最长普通 token、压缩率和跨语料比较；不做推测性数据。
