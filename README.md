# 面向中文文本的关键词抽取与语义分析系统

这是一个从零构建的研究型 NLP Python 项目，面向中文文本的关键词抽取、句子级语义建模、相似度计算、主题聚类和可视化分析。系统同时兼容英文文本的基础处理，可作为后续检索增强生成、知识增强大语言模型和多智能体语义分析系统的基础模块。

项目刻意保留了清晰的算法输入、输出 schema、参数设置和可解释证据字段。它不只是一个 Web demo，也可以作为博士申请材料中的研究型工程样例：展示从文本预处理、传统统计特征、图排序、语义向量、去冗余排序到句子级语义结构分析的完整 NLP pipeline。

## 项目文件结构

```text
keyword_semantic_analysis/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sample_texts/
│       ├── ai_sample_zh.txt
│       └── ai_sample_en.txt
│
├── src/
│   ├── __init__.py
│   ├── text_preprocess.py
│   ├── keyword_tfidf.py
│   ├── keyword_textrank.py
│   ├── keyword_embedding.py
│   ├── ensemble_keywords.py
│   ├── semantic_analysis.py
│   ├── summarizer.py
│   └── utils.py
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_keywords.py
│   └── test_semantic.py
│
└── outputs/
    └── .gitkeep
```

## 研究背景

关键词抽取和语义分析是大语言模型应用前的重要前置任务。对于 RAG、Agent Memory、知识图谱构建和多智能体协作系统而言，原始文本通常需要被压缩为可索引、可聚合、可解释的中间表示。本项目用传统统计方法、图排序方法和 embedding 方法构建一个轻量但完整的语义分析管线，用于展示 NLP 工程实现和研究原型能力。

## 核心功能

- 支持文本框输入、`.txt` 文件上传和 `.csv` 文本列上传。
- 中文分词、英文 tokenization、停用词过滤、标点清理和短 token 过滤。
- TF-IDF、TextRank、Embedding-based 三种关键词抽取方法。
- Ensemble 关键词融合：归一化、去重、综合排序和来源追踪。
- 文本整体 embedding、句子 embedding、句子相似度矩阵和核心句子识别。
- 关键词相关句子检索、简单主题聚类和主题代表句生成。
- 基于句子与全文语义相似度的抽取式摘要。
- Streamlit Web App 展示关键词表格、柱状图、语义热力图、核心句子、摘要和聚类结果。

## 研究型输出 Schema

每个关键词算法模块都返回统一结构，便于横向比较和写入实验说明：

```json
{
  "keyword": "检索增强生成",
  "score": 0.82,
  "method": "embedding",
  "rank": 1,
  "parameters": {
    "top_k": 10,
    "use_mmr": true,
    "diversity": 0.35
  },
  "evidence": {
    "document_candidate_cosine": 0.82,
    "embedding_backend": "tfidf-fallback",
    "selection_strategy": "mmr"
  },
  "explanation": "Embedding score is cosine similarity between the document vector and candidate keyword vector."
}
```

字段说明：

- `keyword`：抽取出的关键词或短语。
- `score`：当前算法下的排序分数，Ensemble 中为归一化融合分数。
- `method`：关键词来源方法，包括 `tfidf`、`textrank`、`embedding`、`ensemble`。
- `rank`：当前方法内部排名。
- `parameters`：算法参数，例如 `top_k`、TextRank 窗口大小、MMR 多样性系数、聚类阈值等。
- `evidence`：可解释证据，例如 TF-IDF 文档频率、TextRank 节点度、embedding 余弦相似度、Ensemble 分方法贡献。
- `explanation`：自然语言解释，方便写入报告或申请材料。

## 安装依赖

建议使用 Python 3.10 或更高版本。

```bash
cd keyword_semantic_analysis
pip install -r requirements.txt
```

`sentence-transformers` 会尝试加载 `paraphrase-multilingual-MiniLM-L12-v2`。如果当前环境无法联网下载模型，系统会自动回退到本地 TF-IDF n-gram 向量，不会导致主流程崩溃。

## 运行 Streamlit App

```bash
cd keyword_semantic_analysis
streamlit run app.py
```

运行后可以在浏览器中输入中文或英文文本，也可以上传 `.txt` 或 `.csv` 文件。CSV 文件可以在侧边栏指定文本列名；如果不指定，系统会自动选择第一个文本列。

## 算法原理简介

### TF-IDF 关键词抽取

TF-IDF 使用词频和逆文档频率衡量词语的重要性。词语在当前文档中出现越频繁、在整个语料中越少见，得分越高。本项目使用 `sklearn.feature_extraction.text.TfidfVectorizer`，支持单文档和多文档输入。

主要参数：

- `top_k`：返回关键词数量。
- `ngram_range`：token n-gram 范围，默认 `(1, 1)`。
- `min_df`：最小文档频率。

可解释证据：

- `mean_tfidf`：关键词在输入文档集合中的平均 TF-IDF。
- `document_frequency`：包含该关键词的文档数量。

### TextRank 关键词抽取

TextRank 将词语视为图节点，在固定窗口内共同出现的词语之间建立边，再使用 PageRank 计算节点重要性。该方法不依赖监督标注，适合快速构建可解释的关键词排序。

主要参数：

- `top_k`：返回关键词数量。
- `window_size`：词共现窗口大小。

可解释证据：

- `pagerank`：词节点 PageRank 分数。
- `node_degree`：词节点连接数量。
- `weighted_degree`：考虑共现次数后的加权度。
- `graph_nodes`、`graph_edges`：共现图规模。

### Embedding-based 关键词抽取

Embedding 方法先生成候选关键词，再分别计算全文向量和候选词向量的语义相似度。为了减少语义重复，本项目支持 MMR（Maximal Marginal Relevance），在相关性和多样性之间进行平衡。

主要参数：

- `top_k`：返回关键词数量。
- `use_mmr`：是否启用 MMR 去冗余。
- `diversity`：MMR 多样性惩罚系数。
- `max_candidates`：候选关键词数量上限。

可解释证据：

- `document_candidate_cosine`：候选词与全文向量的余弦相似度。
- `candidate_count`：候选词总数。
- `embedding_backend`：实际使用的向量后端，可能是 `sentence-transformers` 或 `tfidf-fallback`。
- `selection_strategy`：`mmr` 或 `cosine_topk`。

### Ensemble 融合排序

Ensemble 模块对 TF-IDF、TextRank 和 Embedding 的分数进行方法内 min-max 归一化，再对重复关键词合并，输出综合排序。结果保留 `sources` 和 `component_scores`，可以解释一个关键词是由哪些算法共同支持的。

## 文本语义分析流程

1. 对输入文本进行句子切分。
2. 计算全文 embedding 和每个句子的 embedding。
3. 构建句子之间的语义相似度矩阵。
4. 根据句子与全文 embedding 的相似度识别核心句子。
5. 对每个关键词寻找最相关的句子。
6. 使用相似度阈值图进行简单主题聚类。
7. 对每个主题组抽取代表句和局部关键词。

语义分析结果同样保留研究型元数据：

- `core_sentence_score`：核心句与全文 embedding 的相似度。
- `sentence_document_scores`：每个句子的中心性分数。
- `keyword_related_sentences`：关键词到最相关句子的 grounding 结果。
- `clusters`：句子聚类结果、代表句、代表句得分和主题关键词。
- `parameters`：聚类阈值、相似度指标和核心句选择指标。
- `explanation`：对核心句、相似度矩阵和主题聚类方法的自然语言解释。

## 示例输入

```text
大语言模型正在成为智能信息处理系统的重要基础设施。检索增强生成通过外部知识库补充模型上下文，可以缓解幻觉问题，并提升领域知识问答的可靠性。多智能体系统可以分别承担规划、检索、验证、执行和反思等角色，通过协作完成复杂任务。
```

## 示例输出

```json
[
  {
    "keyword": "检索",
    "score": 0.91,
    "method": "ensemble",
    "sources": ["embedding", "textrank", "tfidf"]
  },
  {
    "keyword": "大语言",
    "score": 0.78,
    "method": "ensemble",
    "sources": ["embedding", "tfidf"]
  }
]
```

核心句子示例：

```text
检索增强生成通过外部知识库补充模型上下文，可以缓解幻觉问题，并提升领域知识问答的可靠性。
```

## 测试

```bash
cd keyword_semantic_analysis
python -m pytest tests/
```

基础测试覆盖文本预处理、TF-IDF、TextRank、Ensemble、语义分析和抽取式摘要。

## 作为博士申请材料的呈现建议

可以将该项目描述为一个可解释中文语义分析原型系统，强调以下能力：

- NLP pipeline engineering：从原始文本到结构化语义表示的完整工程闭环。
- Algorithmic comparison：统计、图模型和语义向量三类关键词方法的统一接口和可解释对比。
- Research reproducibility：显式参数、稳定 fallback、测试覆盖和模块化代码结构。
- LLM preprocessing：为 RAG、Agent Memory、知识图谱和多智能体系统提供前置语义特征。
- Interpretability：每个关键词、核心句和主题聚类结果都保留分数来源与解释证据。

## 模块说明

- `src/text_preprocess.py`：中文分词、英文 tokenization、停用词和标点过滤。
- `src/keyword_tfidf.py`：基于 TF-IDF 的关键词抽取。
- `src/keyword_textrank.py`：基于词共现图和 PageRank 的关键词抽取。
- `src/keyword_embedding.py`：基于语义向量和 MMR 的关键词抽取。
- `src/ensemble_keywords.py`：多方法关键词融合。
- `src/semantic_analysis.py`：句子 embedding、相似度矩阵、核心句子和主题聚类。
- `src/summarizer.py`：稳定可解释的抽取式摘要。
- `src/utils.py`：向量计算、句子切分、文件读取和 embedding fallback。

## 值得重点学习的关键代码

如果用这个项目准备面试、博士申请材料或研究展示，建议重点理解以下代码：

1. `src/text_preprocess.py::preprocess_text`

   这是整个 NLP pipeline 的入口。它展示了如何把原始文本转换为三种可复用形态：原文、清洗文本和 token 序列。关键词抽取、向量化和可视化展示都依赖这个稳定接口。

2. `src/keyword_textrank.py::build_cooccurrence_graph`

   这是 TextRank 的核心。代码把 token 序列变成词共现图，再用 PageRank 计算词的重要性。这里能体现图建模思想：文本不只是词袋，也可以被表示为结构化关系网络。

3. `src/keyword_embedding.py::generate_candidate_keywords` 与 `extract_embedding_keywords`

   这部分体现“两阶段关键词抽取”：先生成候选词，再用语义向量重排序。它接近 KeyBERT 一类方法的思想，也适合扩展到更强的 embedding 模型。

4. `src/keyword_embedding.py::mmr_select`

   MMR 是非常值得掌握的去冗余排序方法。它同时考虑相关性和多样性，适合关键词抽取、检索重排序、RAG chunk 选择和推荐系统。

5. `src/utils.py::EmbeddingBackend`

   这是工程鲁棒性的关键。真实研究环境经常遇到模型下载失败、GPU 不可用或离线复现问题，因此代码提供 sentence-transformers 与 TF-IDF fallback 两套向量后端。

6. `src/ensemble_keywords.py::merge_keyword_results`

   这是多算法融合的核心。不同算法分数分布不一致，必须先归一化，再合并重复关键词，并保留每个方法的贡献分数，才能做到可解释融合。

7. `src/semantic_analysis.py::cluster_sentences`

   这是一个轻量主题聚类实现。它把句子相似度矩阵转为图，再用连通分量形成主题簇。虽然简单，但逻辑稳定、可解释，适合研究原型。

8. `src/summarizer.py::extractive_summary_with_evidence`

   这是可解释摘要模块。它不调用付费 API，而是根据句子与全文 embedding 的相似度选句，并保留分数证据，适合写进“可解释文本分析系统”的项目说明。

## 可扩展方向

该项目可以扩展为面向真实业务语料的语义分析服务。例如加入领域停用词、短语挖掘、关键词类别标注、实体识别、增量索引、向量数据库和可解释报告生成。对于科研原型，可以进一步对比 KeyBERT、YAKE、TopicRank、LDA、BERTopic 等方法。

## Research Extensions

### 用于 RAG 的索引构建

关键词可以作为文档 chunk 的稀疏语义标签，与 dense embedding 一起写入向量数据库。检索时可以结合关键词过滤、BM25、向量召回和重排序，提升 RAG 系统对领域术语和长尾概念的召回能力。

### 用于 Agent Memory

句子级语义表示和核心句子可以用于构建 Agent 的长期记忆。系统可将输入事件压缩为关键词、摘要、核心句和主题簇，再根据时间、任务、实体和语义相似度进行记忆检索。

### 用于知识图谱构建

关键词和核心句子可以作为候选实体、概念节点和关系抽取上下文。后续可加入命名实体识别、关系分类、实体消歧和图数据库存储，将非结构化文本转换为可查询的知识网络。

### 扩展为多智能体信息分析系统

可以将关键词抽取、检索、聚类、摘要、事实核验和报告生成拆分给不同智能体。规划智能体负责拆解任务，检索智能体召回证据，分析智能体生成主题结构，验证智能体检查一致性，写作智能体输出最终分析报告。

### 接入 LLM 做可解释关键词生成和语义总结

在不改变本地可解释管线的基础上，可以把 TF-IDF、TextRank、Embedding 和 Ensemble 的结果作为上下文输入给 LLM，让模型生成更自然的关键词解释、主题标题和层级摘要。这样可以保留传统 NLP 方法的稳定性，同时利用 LLM 的语言组织能力。
