
'''
使用RAGS 评价 RAG的效果

uv pip install "ragas>=0.4,<0.5" datasets -i https://mirrors.aliyun.com/pypi/simple/

uv pip install "langchain-community==0.4.1" -i https://mirrors.aliyun.com/pypi/simple/
'''
"""
用 Ragas 0.4 给现有检索流程打分。

先检索并生成答案，再用 Faithfulness、ContextRecall 逐条评分。
"""
import math
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ragas 0.4.3 导入时会引用 langchain-community 0.4 已移除的 Vertex 类。
# 评测不会用到它们，这里只补上空类，让导入能够通过。
# class _UnusedVertex:
#     pass
# _vertex_chat = types.ModuleType("langchain_community.chat_models.vertexai")
# _vertex_chat.ChatVertexAI = _UnusedVertex
# sys.modules["langchain_community.chat_models.vertexai"] = _vertex_chat
# import langchain_community.llms as _lc_llms

# _lc_llms.VertexAI = _UnusedVertex

from openai import AsyncOpenAI
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, Faithfulness
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(r"D:\project\model\.venv\pyvenv.cfg")
def get_llm():
    model = os.getenv("LLM_MODEL", "deepseek-flash")
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or None
    if not api_key:
        raise RuntimeError("未配置 LLM_API_KEY，请在 .env 或环境变量中设置")
    kw = {"model": model, "openai_api_key": api_key, "temperature": 0}
    if base_url:
        kw["base_url"] = base_url
    return ChatOpenAI(**kw)

OLLAMA_BASE_URL = "http://192.168.1.105:11434"
MILVUS_URI = "http://192.168.2.197:19530"

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url=OLLAMA_BASE_URL)

vectorstore = Milvus(
    embedding_function=embeddings,
    collection_name="car",
    connection_args={"uri": MILVUS_URI},
    builtin_function=BM25BuiltInFunction(),
    vector_field=["dense", "sparse"],
)

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 5,
        "fetch_k": 50,
        "ranker_type": "rrf",
        "ranker_params": {"k": 60},
    }
)


# 生成答案用 LangChain 的 ChatOllama。reasoning=False 对应 Ollama 的 think: false。
answer_llm = ChatOllama(
    model="qwen3.5:9b",
    base_url=OLLAMA_BASE_URL,
    reasoning=False,
)

# 0.4 的指标只接受 llm_factory 创建的评委，不接受直接传入的 ChatOllama。
# Ollama 提供 OpenAI 兼容接口。
# Ollama 0.30 的 /v1 接口不认 think:false，用 reasoning_effort=none 关闭思考。
# 否则思考过程会占满默认的 1024 token，Instructor 收不到完整 JSON。
judge = llm_factory(
    "qwen3.5:9b",
    client=AsyncOpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key="ollama"),
    extra_body={"reasoning_effort": "none"},
    max_tokens=8192,
)
faithfulness = Faithfulness(llm=judge)
context_recall = ContextRecall(llm=judge)

test_questions = [
    {
        "question": "领克汽车车顶行李架的最大载重是多少？",
        "ground_truth": "领克汽车车顶行李架的最大载重是70公斤",
    },
    {
        "question": "领克汽车的保修期是多久？",
        "ground_truth": "领克汽车提供3年或10万公里的整车质保",
    },
    {
        "question": "领克汽车的发动机类型是什么？",
        "ground_truth": "领克汽车搭载2.0T涡轮增压发动机",
    },
]

answer_prompt = """基于以下上下文信息回答问题。如果上下文中没有相关信息，请说"无法从提供的信息中回答"。

上下文信息：
{context_text}

问题：{question}

答案："""

faith_scores = []
recall_scores = []

for item in test_questions:
    question = item["question"]
    reference = item["ground_truth"]
    print(f"\n问题: {question}")

    retrieved_docs = retriever.invoke(question)
    retrieved_contexts = [doc.page_content for doc in retrieved_docs]
    print(retrieved_contexts)

    response = answer_llm.invoke(
        answer_prompt.format(context_text="\n\n".join(retrieved_contexts), question=question)
    ).content
    print(response)

    faith = faithfulness.score(
        user_input=question,
        response=response,
        retrieved_contexts=retrieved_contexts,
    ).value
    recall = context_recall.score(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference,
    ).value
    faith_scores.append(faith)
    recall_scores.append(recall)
    print({"faithfulness": faith, "context_recall": recall})

def mean_scored(scores):
    """只对真正评出来的分数取平均。nan 是评委没给出分类，不记入平均。"""
    valid = [score for score in scores if not math.isnan(score)]
    if not valid:
        return float("nan")
    return sum(valid) / len(valid)


print("\n【平均分】")
print(
    {
        "faithfulness": mean_scored(faith_scores),
        "context_recall": mean_scored(recall_scores),
        "context_recall_scored": sum(not math.isnan(score) for score in recall_scores),
        "context_recall_missing": sum(math.isnan(score) for score in recall_scores),
    }
)
