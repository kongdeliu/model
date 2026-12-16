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


# word = UnstructuredWordDocumentLoader(file_path=r"C:\Users\Student\Desktop\loader1.docx",mode="paged")
# docs = word.load()

# # 2. 分割文档
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=70,
#     separators=["\n\n", "\n", "。", "！", "？", " ", ""]
# )
# split_docs = text_splitter.split_documents(docs[0:10])

# 3. 创建嵌入模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://localhost:11434")

# 4. 连接到 Milvus 并创建向量存储
vector= Milvus(
    embedding=embeddings,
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

vector.as_retriever(search_kwargs={
    "k": 3,
    "fetch_k": 20,
    "ranker_type": "rrf",
    "ranker_params": {"k": 60},
    "filter": {"type": "car"},
    "search_type": "mmr"
})


asyncio.run(vector._async_milvus_client.close())  #关闭连接