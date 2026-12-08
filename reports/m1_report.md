# M1 报告：byte-level BPE 与编码器

## 1. 基本信息

- 姓名/学号：姚天佑 525033910026
- 环境
  - Windows 11 ，Intel Core i7-14650HX（16 核 / 24 逻辑线程），32 GB 内存
  - 实验环境：WSL2 Ubuntu，Python 3.13.18，`uv` 0.13.7
  - M1 的全部实验只在 CPU 上完成

## 2. 验收命令与结果

```text
# WSL2 Ubuntu
uv run python -m lab_tools.check m1
→ 49 passed in 0.20s

覆盖 A1–A4（加权计数、平局选择、非重叠合并、登记）、C1–C2（按 merge rank 编码、拼接 bytes 后解码）以及设施测试。
另外，选做 B 版测试也通过（WSL）：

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
- 缓存与模型文件：`var/m1/counts.json`（sha256 `edb29039…f155dd61`）、`var/m1/tokenizer.json`（sha256 `1dca32d3…b63d1233`）
- 计时（CLI 元数据）：读缓存 `input_seconds ≈ 0.0016 s`，BPE 训练 `training_seconds ≈ 0.0015 s`
- 完整 23 轮 trace 保存在 `var/m1/tokenizer.json` 的 `trace` 字段中，下表只摘前 8 轮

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


## 4. `aaa` 的统计与合并为何不同

统计按重叠位置计数，合并按非重叠从左向右扫描，两者规则不同：

统计：计算重叠的局部pair次数，再乘以`word.frequency`。`(a, a)`在`aaaa`、` aaa`、` aa`中分别贡献 3、2、1 次，总计6次，在第4轮被选中
合并：单次从左向右非重叠替换，遇到匹配的 pair 合并后直接跳过这两个位置。因此 `aaa`→`(aa, a)`，`aaaa`→`(aa, aa)`。

## 5. tie-break 与编码 merge rank 的含义

tie-break：频次相同时按元组字典序取大，不能拼成bytes再比，否则`ab+c`和`a+bc`都是`abc`，会有歧义。
merge rank：即该pair在`merges`列表中的下标。编码时每步只在当前序列里挑rank最小的相邻pair合并，直到无pair可合。

## 6. 中文、emoji、特殊 token 的编码解码记录

模型：`var/m1/tokenizer.json`（280 词表）。下表为 `encode` 得到的 ID、对应词条 bytes 以及 `decode` 结果

| 输入 | IDs | 词条（hex） | decode |
|---|---|---|---|
| `hello world!` | 267, 271, 111, 114, 108, 100, 33 | 68656c6c6f / 2077 / 6f / 72 / 6c / 64 / 21 | `hello world!` |
| `你好` | 279 | e4bda0e5a5bd | `你好` |
| `你好，世界！` | 279, 274, 228, 184, 150, 231, 149, 140, 264, 129 | e4bda0e5a5bd / efbc8c / e4 / b8 / 96 / e7 / 95 / 8c / efbc / 81 | `你好，世界！` |
| `🙂` | 240, 159, 153, 130 | f0 / 9f / 99 / 82 | `🙂` |
| `你<|endoftext|>好` | 278, 256, 276 | e4bda0 / 3c7c…7c3e / e5a5bd | `你<|endoftext|>好` |
| `<|endoftext|>` | 256 | 3c7c656e646f66746578747c3e | `<|endoftext|>` |


## 7. 为什么 roundtrip 不能独立证明编码正确

因为roundtrip只检查“编码后再解码能不能还原原文”，不保证编码出来的token ID 符合正确规则。
比如编码器和解码器的错误互相抵消。

## 8. 选做 B 版：一致性、重复计时与解释

- 一致性：`compare --debug` 在 `tests/fixtures/tinystories_sample.txt`（277 个唯一 pre-token，901 次出现，词表 500）上逐轮比对，`equal: true`，每轮 pair、频次、最终 vocab/merges 完全一致；`--debug` 下 B 版每轮还调用 A1 全量重算校验局部更新。
- 重复计时（去掉 `--debug`，同一缓存，交替运行顺序，各跑 3 次，仅统计 BPE 训练时间，不含输入准备）：

| 次数 | 顺序 | A 版 naive | B 版 incremental | 加速比 |
|---:|---|---:|---:|---:|
| 1 | A→B | 0.1167 s | 0.0103 s | 11.34× |
| 2 | B→A | 0.1142 s | 0.0101 s | 11.28× |
| 3 | A→B | 0.1085 s | 0.0108 s | 10.09× |

- 解释：A 版每轮重新扫描全部 pre-token（O(轮数 × 序列总长)）；B 版只对索引中受影响的 word 做局部差值更新，并用 agenda 维护候选 pair，因此随词表增大差距会更明显。

## 9. 选做原规模训练：数据、缓存与模型

TinyStoriesV2-GPT4 已完整下载并在 WSL 中完成 10K 词表训练。

| 项目 | 实际值 |
|---|---|
| 训练集 | `data/TinyStoriesV2-GPT4-train.txt`，2,227,753,162 B（约 2.07 GiB），sha256 `6418d412…c90443` |
| 验证集 | `data/TinyStoriesV2-GPT4-valid.txt`，22,502,601 B（约 21.5 MiB） |
| 预分词缓存 | `var/m1/tinystories-counts.json`，2,772,501 B，sha256 `c6f116d9…586b9c` |
| 缓存可复现性 | 重新执行一次预分词得到 `tinystories-counts2.json`，与上一份 **sha256 完全相同** |
| 编码后 token 数 | train 541,229,347；valid 5,465,883（记录于 `var/course_data/manifest.json`） |
| 模型（A 版） | `var/m1/tinystories-B-10k.json`，metadata `variant = naive` |
| 模型（B 版） | `var/m1/tinystories-incremental-10k.json`，metadata `variant = incremental` |
| 目标 / 实际词表 | 10000 / 10000（256 个基础字节 + 1 个特殊 token + 9743 个合并） |

说明：`tinystories-B-10k.json` 沿用早期命名，**实际是 naive 版**跑出来的；B 版是后来单独训练的 `tinystories-incremental-10k.json`。两份模型的 `vocab` 与 `merges` 完全相同。

OWT 32K：在 `owt_train.txt` 前 2 GiB 连续子集上完成训练（全量约 11.9 GB 预分词受内存限制会 OOM，`--workers 8` 时子进程被系统终止，报 `BrokenProcessPool`）。词表 32,000 = 256 个基础字节 + 1 个特殊 token + 31,743 个合并，序列化为 `var/m1/owt-32k.json`（metadata `variant = incremental`）。

| 项目 | 实际值 |
|---|---|
| 输入缓存 | `var/m1/owt_shards/owt_00.counts.json`（train 前 2 GiB 的预分词缓存） |
| 缓存读取 | `input_seconds = 2.74 s` |
| BPE 训练 | `training_seconds = 316.09 s`；墙钟 5:19.42 |
| 峰值内存 | Maximum resident set size 3,728,516 KiB ≈ **3.73 GB**（`var/m1/owt-bpe-resource.txt`） |
| 最长普通 token | id 26,150，**64 bytes**，`b'--------…--------'`（64 个连字符） |

最长 token 合理：OWT 是网页文本，`-----` 这类重复分隔线/ASCII 装饰极常见，会被 BPE 合并成单 token，属语料特征而非错误。与 TinyStories 10K（9,743 merges，最长 15 字节的普通词 `' accomplishment'`）相比，OWT 32K 的 merge 数约为其 3.3 倍，最长 token 是重复连字符，且词表还包含重复破折号 `——…`、项目符号 `•…` 等排版符号串，符合网页语料词形更杂的特点。

## 10. 选做原规模训练：分项耗时、内存、CPU 与进程数

| 阶段 | 数值 | 来源 |
|---|---|---|
| 预分词（整条命令） | 墙钟 **3:15.34**（195.34 s），User 370.66 s，System 16.41 s，CPU 198% | `var/m1/pretok-resource.txt` |
| 缓存读取 | naive `input_seconds = 0.0607 s`；incremental `input_seconds = 0.0274 s` | 模型 metadata |
| BPE 训练（naive 10K） | **1858.02 s** | 模型 metadata |
| BPE 训练（incremental 10K） | **3.165 s** | 模型 metadata |
| 峰值内存 | Maximum resident set size **5,455,092 KiB ≈ 5.2 GiB** | GNU time |
| CPU | Intel Core i7-14650HX，16 核 / 24 逻辑线程（宿主） | 系统信息 |
| 预分词进程数 | **2**（`--workers 2`） | 实际命令 |

测量方法：

```bash
/usr/bin/time -v -o var/m1/pretok-resource.txt \
  uv run python -m tokenizer_lab_code.cli pretokenize \
  --input data/TinyStoriesV2-GPT4-train.txt --workers 2 \
  --special-token '<|endoftext|>' --output var/m1/tinystories-counts2.json
```

口径说明：

- `pretokenize` 的 `input_seconds` 是预分词时间，不含随后计算源文件 SHA-256 和保存缓存；`train --cache` 的 `input_seconds` 是**读缓存**时间，不能当预分词时间报。
- GNU time 的 `Maximum resident set size` 只统计被计时进程树的峰值；2 个 worker 并发时它**不是所有进程内存的总和**，整体峰值应以平台监控为准。
- `train` 命令没有用 `/usr/bin/time` 包裹，只有模型 metadata 里的内部计时，因此没有 10K 训练阶段的独立内存数字。

## 11. 选做语料分析

- **最长普通 token**（排除特殊 token）：id 7160，**15 bytes**，`b' accomplishment'`，解码为 `' accomplishment'`。解释：TinyStories 用词简单、重复度高，带前导空格的常见长词能在 10K 预算内被完整合并。
- **验证文档压缩率**：从各 valid 文件开头读取前 8 MB，按 `<|endoftext|>` 切分，取前 10 篇完整文档，特殊 token 不计入，用 TinyStories 10K 词表编码：

| 语料 | 分词器 |	文档数 | UTF-8 字节 |	token 数 | bytes/token
| TinyStories valid |	TinyStories 10K |	10 | 10,778 |	2,685 |	4.014
|OWT valid | OWT 32K | 10	| 50,460 | 11,205 | 4.503
|OWT valid | TinyStories 10K | 10 | 50,460 | 14,821	| 3.405
用 TinyStories 分词器编码 OWT 的 bytes/token 明显低于 OWT 32K（约 3.4 vs 4.5），说明跨域词表失配会让同样的文本切出更多 token、压缩率下降；仍能无损解码。