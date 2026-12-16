from langchain_community.retrievers import BM25Retriever

from langchain_community.document_loaders import PyMuPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import jieba


loader = PyMuPDFLoader(r"D:\project\48_kejian\01-环境搭建.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)

chunks = text_splitter.split_documents(documents)

def tokenize(text: str) -> list[str]:
    return [token for token in jieba.lcut(text) if token.strip()]

bm25_retriever = BM25Retriever.from_documents(chunks, tokenize)

print(bm25_retriever.invoke("需要哪些工具"))
