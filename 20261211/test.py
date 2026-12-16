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


word = UnstructuredWordDocumentLoader(file_path=r"C:\Users\Student\Desktop\loader1.docx",mode="paged")
docs = word.load()

# 2. 分割文档
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
split_docs = text_splitter.split_documents(docs[0:10])

# 3. 创建嵌入模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://localhost:11434")

# 4. 连接到 Milvus 并创建向量存储
vector= Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],  # 与写入时保持一致
    connection_args={       # Milvus 端口（默认 19530）
        "uri": "http://localhost:19530"
    },
    collection_name="car_info",  # 集合名称
    enable_dynamic_field=True
)
# 直接用本地文件，uri 指定 .db 文件路径
# vector = Milvus.from_documents(
#     documents=split_docs,
#     embedding=embeddings,
#     connection_args={"uri": "/teacher_data/wtb/教学文档/大模型教学文档/milvus.db"},
#     collection_name="car_info_collection"
# )

print("-----------------")

print(vector.similarity_search("有哪些题型?"))


asyncio.run(vector._async_milvus_client.close())  #关闭连接