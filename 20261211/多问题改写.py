from langchain_community.document_loaders import UnstructuredWordDocumentLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import re

import jionlp as jio
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import asyncio
from langchain_milvus import Milvus,BM25BuiltInFunction
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.retrievers import MultiQueryRetriever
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




# 3. 创建嵌入模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://localhost:11434")

# 4. 连接到 Milvus 并创建向量存储
vector= Milvus(
    embedding_function=embeddings,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],  # 与写入时保持一致
    connection_args={       # Milvus 端口（默认 19530）
        "uri": "http://localhost:19530"
    },
    collection_name="car_info"
)


print("-----------------")

# vector.as_retriever(search_kwargs={
#     "k": 2,
#     "fetch_k": 20,
#     "ranker_type": "weighted",
#     "ranker_params": {"weights": [0.6, 0.4]},
#     "filter": {"type": "car"}
# })

res = vector.as_retriever(search_kwargs={
    "k": 3,
    "fetch_k": 20,
    "ranker_type": "rrf",
    "ranker_params": {"k": 60},
    "filter": {"type": "car"},
    "search_type": "mmr"
})
CUSTOM_PROMPT = PromptTemplate(
            input_variables=["question"],
            template="""你是一个专业的问题改写助手。请为下面的问题生成4个不同的改写版本，
        每个版本应该：
        - 从不同角度表达相同的意图
        - 使用不同的关键词和表达方式
        - 保持问题的核心含义

        每个问题单独一行，不要编号。

        原始问题: {question}

        改写后的问题:""")
multi_query_retriever = MultiQueryRetriever.from_llm(
            retriever=res,
            llm=get_llm(), #通常生成3-5个相似问题
            prompt = CUSTOM_PROMPT)

#print(multi_query_retriever.invoke("有多少题库?"))

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever

# 使用 LangChain 的包装类

# from huggingface_hub import snapshot_download

# local_path = snapshot_download(
#     repo_id="Qwen/Qwen3-Reranker-0.6B",
#     cache_dir="/teacher_data/wtb/models/huggingface",
# )

# model = HuggingFaceCrossEncoder(model_name=local_path)
model = HuggingFaceCrossEncoder(model_name="Qwen/Qwen3-Reranker-0.6B")

# 现在类型匹配，可以正常传入
compressor = CrossEncoderReranker(model=model, top_n=3)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=multi_query_retriever
)

print(compression_retriever.invoke("有多少题型"))
#asyncio.run(vector._async_milvus_client.close())  #关闭连接