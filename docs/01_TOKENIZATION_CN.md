# 分词（Tokenization）：从文本到数字

本文是博客文章《用 Rust 从零构建大语言模型，第 1 部分：分词》的配套文档。它涵盖了实现细节，并为使用本仓库中的分词代码提供指导。

## 内容概览

语言模型并不直接阅读文本，它们阅读的是数字。从文本到数字的转换发生在分词器（tokenizer）中。本实现使用字节对编码（Byte Pair Encoding，BPE），与 GPT-2 和 GPT-3 所使用的算法相同。

**实现文件：**
- [src/tokenizer.rs](../src/tokenizer.rs) - BPE 核心实现
- [examples/01_train_tokenizers.rs](../examples/01_train_tokenizers.rs) - 训练示例

## 运行示例

```bash
# 下载莎士比亚语料库
shakespeare.txt

# 以多个词表大小训练分词器
cargo run --release --example 01_train_tokenizers
```

这会以 `[256, 512, 1024, 1536, 20534]` 五种词表大小训练分词器，并将结果保存到 `data/example_tokenizer_<时间戳>/` 目录。

这些词表大小与我们在后续章节中使用的训练示例相对应：
- 256 = 仅字节级（未学习任何合并）
- 512 = 微型模型基线
- 1024 = 小型模型
- 1536 = 中型模型
- 20534 = 接近生产规模的大型模型

## 预期输出

在现代 CPU 上，训练全部五个分词器大约需要 10 分钟：

```
======================================================================
  BPE Tokenizer Training
======================================================================

Output directory: data/example_tokenizer_1234567890

Loading training data...
Loaded corpus: 5422721 bytes (5.42 MB)

======================================================================
Training tokenizer with vocab_size = 256
======================================================================
  Starting vocab size: 256
  Target vocab size: 256
  Corpus size: 5422721 bytes
Training complete! Final vocab size: 256
Learned 0 merges

Encoding full corpus to measure compression...

Results:
  Training time: 0.00s
  Encoding time: 0.14s
  Vocabulary size: 256
  Original size: 5422721 bytes
  Encoded length: 5422721 tokens
  Compression ratio: 1.00x
  Bytes per token: 1.00

Testing round-trip encoding...
  ✓ Round-trip test PASSED

Saved to: data/example_tokenizer_1234567890/tokenizer_256.json

[... 对每个词表大小依次继续 ...]
```

由于采样优化，训练最大的词表（20534）大约需要 5 分钟。如果没有采样，则需要数小时。

## 理解结果

### 词表大小 256（仅字节级）

没有学习任何合并。每个字节各占一个 token。压缩比为 1.00x，因为我们没有压缩任何东西。这是 BPE 开始工作之前的基线。

### 词表大小 512

经过 256 次合并后，压缩比跃升至约 1.96x。分词器学习到了诸如 "e "、"th"、"t "、"and "、"you" 之类的常见模式。这些是英文文本的基本构件。

训练大约需要 64 秒，编码大约需要 11 秒。

分词示例：
```
"To be, or not to be" -> 6 tokens: [To |be |or |not |to |be]
```

### 词表大小 1024

经过 768 次合并后，压缩比提升到 2.48x。"be"、"or"、"not"、"and" 等常见单词获得了各自的 token。

训练大约需要 167 秒，编码大约需要 21 秒。

分词示例：
```
"Wherefore art thou" -> 5 tokens: [Wh|ere|fore |art |thou]
```

注意 "Wherefore" 被拆分成 3 块。分词器学到了 "ere" 和 "fore" 作为常见模式。

### 词表大小 1536

经过 1,280 次合并后，压缩比达到 2.78x。分词器现在掌握了更长的模式以及莎士比亚作品中更多的领域专用词汇。

训练大约需要 281 秒，编码大约需要 31 秒。

分词示例：
```
"Wherefore art thou" -> 4 tokens: [Wh|erefore |art |thou]
```

现在 "Wherefore" 只剩 2 块。这个古英语单词模式已经被学会了。

### 词表大小 20,534

经过 20,278 次合并后，压缩比达到 3.66x。许多常见短语、角色名和领域专用术语都获得了自己的 token。

训练大约需要 286 秒（采样优化避免了时间指数级增长）。编码大约需要 242 秒。

分词示例：
```
"To be, or not to be" -> 5 tokens: [To |be |or |not to |be]
```

我们终于看到了短语级 token。"not to" 作为单个 token 出现，因为它在莎士比亚作品乃至一般英语中都极其常见。

## 权衡取舍

更大的词表压缩效果更好，但也有代价：

**收益：**
- 更好的压缩（更短的序列）
- 更快的训练和推理（需要处理的 token 更少）
- 对常见单词的表示更精确

**代价：**
- 更大的嵌入表（更多参数）
- 需要从数据中学习更多参数
- 更慢的编码（需要检查更多合并规则）
- 罕见 token 可能学得不好

编码时间的增长非常显著。词表大小为 20534 时编码需要 242 秒，而词表大小为 1536 时只需 31 秒，慢了近 8 倍。这是大词表的隐性成本。

对于在数十亿 token 上训练的生产级模型来说，较慢的编码是值得的。这个成本在数据预处理阶段只支付一次，而模型在训练和部署的整个过程中都能从更短的序列中受益。

出于教学目的或快速实验，较小的词表（512-1536）提供了最佳平衡。

## 实现细节

### 核心 API

```rust
// 创建带基础词表的新分词器
let mut tokenizer = BPETokenizer::new(vocab_size);

// 在语料库上训练（学习合并规则）
tokenizer.train(&text, vocab_size);

// 将文本转换为 token ID
let ids: Vec<usize> = tokenizer.encode(text);

// 将 token ID 转换回文本
let text: String = tokenizer.decode(&ids);

// 保存/加载以便后续使用
tokenizer.save("tokenizer.json")?;
let tokenizer = BPETokenizer::load("tokenizer.json")?;
```

### 关键数据结构

```rust
pub struct BPETokenizer {
    vocab: HashMap<String, usize>,    // token 字符串到 ID 的映射
    merges: Vec<(String, String)>,    // 按顺序排列的合并规则
    unk_token: String,                // 未知 token（未使用）
}
```

词表以 256 个条目开始，将十六进制编码的字节（`<00>` 到 `<ff>`）映射到 ID 0-255。训练期间，我们为每次合并添加新条目。合并规则存储在向量（vector）中，因为编码时顺序很重要。

合并顺序很重要，因为合并是相互构建的。如果合并 1 学到 `<74><68>`（"th" 的字节）变成 token 256，合并 50 学到 token 256 + `<65>`（"th" + "e"）变成 token 300，那么你必须先应用合并 1。如果乱序应用合并，你将找不到这些模式。

解码更简单。只需在词表中查找每个 token ID，并将其转换回对应的字节序列。

### 十六进制编码约定

为了可读性，我们将前 256 个基础 token 编码为十六进制字符串，例如 `<41>`。十进制字节 65 是十六进制的 `<41>`，恰好是 UTF-8 中的字母 "A"。字节 32 是 `<20>`，即空格。

这是一种格式上的选择，便于在调试时直观区分 token 边界。在实现中，所有内容都统一存储为 token ID，它们在词表中映射到这些十六进制字符串。

### 已包含的优化

**并行对计数**

训练的核心循环统计语料库中的相邻对。面对数百万字节和可能数千次的合并学习，单线程实现将耗时数小时。

我们使用 Rayon 在多个 CPU 核心上并行化对计数。在现代多核系统上，这带来大约 2-3 倍的加速。为什么 8 核机器得不到 8 倍加速？因为只有计数阶段被并行化了。更根本的原因是，所有核心都在竞争内存带宽。它们从同一块 RAM 读取数据，而内存的供给速度是有限的。

**分块边界**

当把语料库切分成多个块进行并行处理时，跨越块边界的对怎么办？如果块 1 以 "th" 结尾、块 2 以 "e" 开头，我们就会漏掉对 "the" 的计数。我们对此做了显式处理：让每个线程检查自己的块边界，并对其最后一个 token 与下一个块的第一个 token 之间的对进行计数。

**大词表的采样**

对于超过 2,000 个 token 的词表大小，我们在 200KB 的样本上训练，而不是在每次合并迭代时都处理整个 5.5MB 的语料库。

这之所以可行，是因为最高频的对在任何合理大小的样本中都以相似的相对频率出现。在 1024 token 词表上的测试证实了这一点：全量语料训练与样本训练相比，前 10 大合并中有 80% 完全相同，前 50 大合并中有 88% 完全相同。

实际收益非常可观：在样本上训练快 18 倍（9 秒对比 165 秒）。更重要的是，得到的分词器性能几乎相同，在测试数据上的压缩率差异仅为 0.34%。

**高效的合并应用**

编码时，我们按顺序应用合并规则。朴素的做法是原地修改 token 列表：找到一对，删除两个 token，插入合并后的 token，继续。但从向量中间删除的代价很高。使用 `remove()` 删除时，该位置之后的所有元素都要前移。反复这样做，就意味着同样的元素被一遍又一遍地移动。

关键的优化是构建一个新向量，而不是修改现有向量：

```rust
let mut new_tokens = Vec::with_capacity(tokens.len());
let mut i = 0;
while i < tokens.len() {
    if i < tokens.len() - 1 && tokens[i] == *pair_a && tokens[i + 1] == *pair_b {
        new_tokens.push(merged.clone());
        i += 2;  // 跳过这一对中的两个 token
    } else {
        new_tokens.push(tokens[i].clone());
        i += 1;
    }
}
tokens = new_tokens;
```

这是用内存换速度。构建新向量时我们临时使用两倍内存，但现代系统内存充裕，且分配的生命周期很短。

### 我们没有做的优化

我们的实现优先考虑清晰性和教学价值，而非极致性能。生产级分词器使用额外的优化：

**基于 Trie 的合并查找**使用树结构实现 O(log n) 查找，而不是顺序检查每条合并规则。

**编码缓存**为已见过的序列缓存分词结果（记忆化）。

**整数对表示**将合并存储为三个数字，而不是变长字符串。

**最小完美哈希**用于词表查找，以最小内存保证零冲突。

**词表剪枝**只保留高频使用的 token，用更有用的候选替换罕见 token。

**特殊 token 处理**，用于各种模型架构中使用的 `<PAD>`、`<UNK>`、`<BOS>`、`<EOS>`、`<MASK>` token。

我们没有使用这些，因为目标是理解，而非优化。我们的实现把每一步都明确展示出来。代码看起来就像你在白板上写的伪代码。我们在基准测试中看到的性能特征直接反映了算法上的选择。

如需生产使用，你会选用高度优化的库，例如 [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs) 或 [tokenizers](https://github.com/huggingface/tokenizers)。

## 常见问题

### 找不到 shakespeare.txt

下载语料库：
```bash
curl -o shakespeare.txt https://www.gutenberg.org/files/100/100-0.txt
```

### 训练很慢

确保使用 `--release` 编译。Debug 构建要慢得多：
```bash
cargo run --release --example 01_train_tokenizers
```

对于超过 2000 的词表大小，实现会自动启用采样优化。

### 往返测试失败

如果编码/解码的往返结果与原始文本不一致，说明某个环节出了问题。在我们的实现中这不应该发生。如果发生了：

1. 检查你是否使用了正确的分词器文件
2. 确认文件没有损坏
3. 尝试重新训练分词器

### 压缩比不佳

如果压缩比低于预期：

1. 检查词表大小是否真的增加了（运行 `tokenizer.vocab_size()`）
2. 确认训练已完成（检查 "Training complete!" 消息）
3. 尝试更大的词表大小
4. 某些语料库的压缩效果天然更好（代码压缩得非常好，诗歌则较差）

## 分析词表

训练出的分词器包含展示其学习内容的分析：

```
=== Vocabulary Analysis ===

Token Composition:
  Base tokens (bytes): 256
  Learned merges: 768
  Total vocabulary: 1024

Sample of Learned Tokens (first 30):
  [256] "<74><68>" (th)
  [257] "<65><20>" (e )
  [258] "<6f><75>" (ou)
  ...

Example Tokenizations:
  "To be, or not to be" -> [To| |be| |or| |not| |to| |be]
  "Romeo and Juliet" -> [Rom|eo| |and| |Jul|iet]
```

这里展示了：
- 基础 token 与学到的合并各有多少
- 学到了哪些常见模式
- 具体短语是如何被拆分成 token 的

## 下一步

理解分词之后，请进入第 2 章：张量运算。我们将使用矩阵乘法、逐元素运算、广播和激活函数，为神经网络构建数值基础。

我们在这里构建的分词器将在其余章节中持续使用，把文本转换为模型可以处理的 token ID。

## 延伸阅读

- **BPE 原始论文**：Sennrich 等人，["Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909)（2016）- 首次将字节对编码引入 NLP 的奠基性论文。描述了我们所实现的算法，并在机器翻译任务上证明了其有效性。

- **GPT-2 分词器**：[OpenAI 的 BPE 实现，包含 50,257 个 token](https://github.com/openai/gpt-2/blob/master/src/encoder.py) - 来自 GPT-2 的生产级分词器代码。展示了该算法如何扩展到大型词表并处理特殊 token。

- **SentencePiece**：[Google 的分词库](https://github.com/google/sentencepiece) - 语言无关的分词器，实现了 BPE、unigram 语言模型和其他子词算法。被包括 T5 和 BERT 变体在内的许多生产模型使用。

- **字节级 BPE**：[HuggingFace 的解释](https://huggingface.co/docs/transformers/tokenizer_summary#bytelevel-bpe) - 详细说明了为什么字节级编码（即我们所实现的）无需预处理即可处理任何 Unicode 文本。并与需要显式 Unicode 处理的字符级方法进行了对比。
