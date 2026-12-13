# RAG（检索增强生成）三讲学习总结

> 来源：RAG1（概念）、RAG2（LangChain 搭建完整 RAG 系统）、RAG3（进阶优化与评测）
> 技术栈：LangChain + Ollama（qwen3-embedding / qwen3:8b）+ ChromaDB / Milvus

---

## 目录

- [一、什么是 RAG（RAG1）](#一什么是-ragrag1)
- [二、LangChain 搭建完整 RAG 系统（RAG2）](#二langchain-搭建完整-rag-系统rag2)
- [三、RAG 进阶优化与评测（RAG3）](#三rag-进阶优化与评测rag3)
- [四、整体流程与常见问题](#四整体流程与常见问题)

---

## 一、什么是 RAG（RAG1）

### 1. 定义

**RAG（Retrieval-Augmented Generation，检索增强生成）** 是一种结合「信息检索」与「语言生成」的 AI 技术：先从外部知识库检索相关信息，再作为 Prompt 输入给 LLM，以增强模型处理知识密集型任务（问答、摘要、生成等）的能力。

- 由 Facebook AI Research（FAIR）于 2020 年首次提出。
- 本质：把传统信息检索系统（数据库）的优势与生成式 LLM 的能力结合。

### 2. LLM 面临的三大问题（RAG 的动机）

| 问题 | 说明 |
|---|---|
| **知识截止** | 模型知识仅限训练数据，过时无法更新 |
| **幻觉** | 模型自信地给出错误回答 |
| **数据安全** | 敏感信息可能泄露 |

RAG 通过连接外部知识库，可规避幻觉、保证时效性（获取最新信息），且比传统 KBQA 更灵活——既能检索结构化知识，也能处理非结构化自然语言文本。

### 3. 三个关键步骤（主语很重要）

> **从知识库检索到的问答对，增强了 LLM 的 prompt；LLM 拿着增强后的 prompt 生成了答案。**

| 步骤 | 作用 |
|---|---|
| **检索** | 从预先构建的知识库中检索与问题相关的信息，为生成提供上下文支撑 |
| **增强** | 将检索到的信息作为 LLM 的上下文输入，把外部知识融入生成过程 |
| **生成** | 结合增强后的上下文，由 LLM 生成符合用户需求的回答 |

### 4. 使用方法（三阶段）

1. **数据准备与知识库构建**：收集数据 → 数据清洗（去噪、去重）→ 文本切分（chunks）→ 文本嵌入（如 GLM）→ 存入向量数据库（FAISS / Milvus）。
2. **检索模块设计**：问题向量化 → 相似度检索（余弦相似度）→ 结果排序，选出最相关片段。
3. **生成模块设计**：上下文融合（检索片段 + 原问题）→ LLM（如 QWEN2）生成回答。

### 5. 工作流程类比

> **开卷考试**：让 LLM 先翻书（检索），再回答问题（生成）。

---

## 二、LangChain 搭建完整 RAG 系统（RAG2）

一个完整 RAG 系统的五大组件：**文档加载器 → 文档转换器 → 词嵌入模型 → 向量存储 → 检索器**。

### 1. 文档加载器（Document Loaders）

LangChain 提供 100+ 种文档加载器，常见：

| 加载器 | 说明 |
|---|---|
| `PyMuPDFLoader` | PDF 解析（速度最快），每页返回一个 `Document`，含 `page_content` 与 `metadata` |
| `UnstructuredWordDocumentLoader` | 读取 .docx，`mode="elements"` 可保留标题/段落结构，metadata 含 `category`（Title/ListItem/Header…） |
| `Docx2txtLoader` | 简单 .docx 读取 |

```python
from langchain_community.document_loaders import PyMuPDFLoader
pdf_pages = PyMuPDFLoader("car_info.pdf").load()  # 每页一个 Document
# pdf_pages[0].page_content  # 正文
# pdf_pages[0].metadata      # 元数据
```

### 2. 数据清洗

目标：让知识库有序、优质、精简，去掉 HTML/URL/邮箱/电话/异常字符，处理异常换行。

- **正则清洗**：合并汉字间排版折行、标点后折行，恢复标题换行。
- **jionlp 库**：`clean_text`（一键清洗）、`remove_phone_number/email/url`、`split_sentence`（中文分句）。
- **clean-text 库**：`fix_unicode`、`no_urls`、`no_emails`、`no_phone_numbers` 等开关式清洗。

### 3. 文本分割器（Text Splitters）

单篇文档常超过模型上下文，需切成若干 `chunk` 再向量化；检索时以 chunk 为单位召回 k 个。核心参数：

| 参数 | 含义 |
|---|---|
| `chunk_size` | 每块字符/token 数量上限 |
| `chunk_overlap` | 相邻块重叠长度，保持上下文连贯（通常取 chunk_size 的 20%~30%） |

LangChain 提供的分割方式（区别在于块边界、组成、长度测量）：

- `RecursiveCharacterTextSplitter`（**推荐**）：按分隔符优先级 `["\n\n", "\n", "。！？", " ", ""]` 递归切分
- `CharacterTextSplitter` / `TokenTextSplitter` / `SentenceTransformersTokenTextSplitter`
- `MarkdownHeaderTextSplitter`（按标题）/ `NLTKTextSplitter`（按句子）/ `SpacyTextSplitter` / `Language()`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=70,
                                          separators=["\n\n", "\n", "。", "！", "？", " "])
chunks = splitter.split_documents(docs)
```

> 缺陷：① 粒度太大检索不精准、太小信息不全面；② 答案可能跨越两个片段。

### 4. 文本词嵌入（Word Embedding）

将非结构化文本转为浮点数向量列表：

```python
from langchain_ollama import OllamaEmbeddings
embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vec = embedding_model.embed_query("这是测试文本")   # 单条
vecs = embedding_model.embed_documents([...])        # 批量
```

### 5. 向量数据库（ChromaDB）

专门存储/查询向量的数据库，可处理非结构化数据。**ChromaDB** 特点：轻量、易用、支持元数据、可与 LangChain/LlamaIndex/OpenAI 集成、多语言 SDK、Apache 2.0 开源。

```python
from langchain_community.vectorstores import Chroma
db = Chroma.from_documents(chunks, embedding=embedding_model,
                           collection_name="car_info",
                           persist_directory="./chroma_db")
results = db.similarity_search_with_score("谁是老师", k=1)
```

> Collection 类比关系型数据库的「表」。本地持久化用 `PersistentClient(path=...)`，远端用 `HttpClient`。

### 6. 检索器（Retriever）

```python
retriever = db.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("你的查询问题")
```

**相似度计算**：余弦相似度 `cos(a,b) = dot(a,b) / (|a|·|b|)`，越大越相似。

### 7. 检索器转工具（供 Agent 使用）

```python
from langchain_core.tools.retriever import create_retriever_tool
retriever_tool = create_retriever_tool(retriever, name="info_retriever",
                                       description="搜索并返回领克汽车相关信息。")
```

---

## 三、RAG 进阶优化与评测（RAG3）

### 1. Milvus 向量数据库

企业级向量数据库，通常用 Docker 部署（Standalone / GPU 版），配 **Attu** 可视化界面（端口 3000）。

```python
from langchain_milvus import Milvus
vector = Milvus.from_documents(
    documents=split_docs, embedding=embeddings,
    connection_args={"uri": "http://host:19530"},
    collection_name="car_info_collection")
```

### 2. 语义相似度切块（SemanticChunker）

按相邻句子 embedding 的**余弦距离**（1 - 余弦相似度）判断话题突变点，距离超过阈值才切块：

```python
from langchain_experimental.text_splitter import SemanticChunker
splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile",
                           breakpoint_threshold_amount=95)
```

- 距离小 → 句子语义接近，不切；距离大 → 话题跳跃，切。
- `breakpoint_threshold_amount` 越大（如 95）→ 只切最不相关位置 → 块越少。

### 3. 多路召回（Multi-path Retrieval）

针对同一问题从多种路径并行召回候选，再融合、去重、重排序。三层次：

- **基于检索器**：稠密检索（向量）/ 稀疏检索（BM25 关键词）/ 不同模型的混合检索
- **基于查询变换**：查询扩展、查询重写、多查询生成（MultiQuery）、查询分解
- **基于数据源**：不同知识库/领域/时间分片/模态的并行检索

#### BM25 算法（稀疏检索）

经典关键词匹配排序算法，基于词频与逆文档频率。中文需分词（jieba）：

```python
from langchain_community.retrievers import BM25Retriever
bm25 = BM25Retriever.from_documents(chunks, preprocess_func=chinese_tokenizer)
```

### 4. 混合检索（Hybrid Retrieval）与融合排序

Milvus 中同时写入稠密向量（`dense`）与 BM25 稀疏向量（`sparse`），两种排序方式：

**① Weighted（加权）**：`score = w_dense·s_dense + w_sparse·s_sparse`（如 0.6 / 0.4）。
> 缺陷：某文档只被一路命中时，另一路补 0，分数被严重压低，可能误伤语义相关的文档。

**② RRF（倒数排名融合，推荐）**：不看原始分数只看排名，`score = Σ 1/(k + rank)`，`k` 为平滑系数（默认 60）。无需调参、即插即用，公平融合多路结果。

```python
retriever = vectorstore.as_retriever(search_kwargs={
    "k": 2, "fetch_k": 20,
    "ranker_type": "rrf", "ranker_params": {"k": 60}})
```

### 5. 多查询检索器（MultiQueryRetriever）

用 LLM 把一个问题改写成多个相似问题分别查询，扩大召回：

```python
from langchain_classic.retrievers import MultiQueryRetriever
mqr = MultiQueryRetriever.from_llm(retriever=retriever, llm=llm, prompt=CUSTOM_PROMPT)
```

### 6. 重排序（Rerank）

在粗召回后用交叉编码器（Cross-Encoder，如 **BGE rerank**）对候选做精排：

```python
from langchain_community.cross_encoders import HuggingFaceCrossEncoder  # BGE
```

### 7. RAGAS 评测指标（基于 LLM）

| 指标 | 作用 | 原理 |
|---|---|---|
| **Faithfulness（忠实度）** ⭐ | 防幻觉 | 答案拆成陈述，检查是否有上下文支持：`被支持陈述数 / 总陈述数` |
| **Answer Relevancy（答案相关性）** ⭐ | 防跑题 | 用答案反向生成问题，与原始问题算语义相似度 |
| **Context Precision（上下文精确度）** | 检索排序质量 | 相关上下文是否排在前面（类 Precision@K） |
| **Context Recall（上下文召回率）** | 是否找全信息 | `可归因陈述数 / 标准答案总陈述数` |

```python
from ragas.metrics.collections import ContextRecall, Faithfulness
from ragas.testset import TestsetGenerator  # 也可自动生成测试集
```

### 8. 其他传统指标

- **Recall（召回率）** = 检索到的相关文档数 / 所有相关文档数。
- **ROUGE**（摘要）：ROUGE-1（unigram 重叠）/ ROUGE-2（bigram）/ ROUGE-L（最长公共子序列），各有 Precision/Recall/F1。
- **BLEU**：机器翻译质量。
- **Perplexity（困惑度）**：`PPL = exp(loss)`，越低模型越确定。

### 9. 数据标注方法（池化标注法）

不必标注全部文档，先把多路（BM25/向量/混合）的 Top-K 结果取**并集**形成候选池，只人工标注池内文档的相关性，降低标注成本。

---

## 四、整体流程与常见问题

### 完整 RAG 流程

```
文档加载 → 数据清洗 → 文本切分 → 词嵌入 → 向量库存储
                                              ↓
用户问题 → 问题向量化 → 相似度检索(BM25/向量/混合) → 重排序 → 增强Prompt → LLM生成答案
```

### RAG 常见问题（及进阶对策）

| 问题 | 对策 |
|---|---|
| 切片很粗暴 | 语义分块（SemanticChunker）、按结构切分 |
| 检索不精准 | 混合检索（BM25 + 向量）、多查询改写、重排序（RRF / BGE rerank） |
| 没有大局观 | 多路召回、查询分解、更大的上下文 |

---

*注：文中示例模型以 Ollama 本地部署为主（`qwen3-embedding:0.6b` 嵌入、`qwen3:8b` 生成），向量库从 ChromaDB（轻量）到 Milvus（企业级）进阶。*
