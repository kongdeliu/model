from langchain_community.document_loaders import UnstructuredWordDocumentLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import re

import jionlp as jio
from langchain_core.documents import Document
word = UnstructuredWordDocumentLoader(file_path=r"C:\Users\Student\Desktop\loader1.docx",mode="paged")
docs = word.load()

print(docs)


clean_docs = []

for doc in docs:
      clean_content = jio.clean_text(doc.page_content)
      clean_docs.append(Document(page_content=clean_content,metadata=doc.metadata))
      
      
text_splitter = RecursiveCharacterTextSplitter(
    # 设置分隔符，这里使用 ".!?" 来匹配句子结束符号
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    # 设置每个片段的最大长度 chunk_size 一般根据文档内容或大小来设置,
    chunk_size=50,
    # 设置每个片段之间的重叠字符数量   chunk_overlap = chunk_size * 20% 或 30%
    chunk_overlap=10,
    # 设置是否长内容优先
    length_function=len
)

text = """ 核心用法与参数
RecursiveCharacterTextSplitter 是 LangChain 中处理通用文本的推荐默认分割器。它的“递归”逻辑在于：优先尝试用大粒度分隔符（如段落 \n\n）切分；如果块仍超长，再依次降级到句子、单词，最后才硬切字符，从而尽量保持语义完整。

最常用的两个参数：

chunk_size：每个块的最大长度（默认按字符数计算）。

chunk_overlap：相邻块之间的重叠字符数，用于防止上下文在边界处断裂。通常建议设为 chunk_size 的 10% 到 20%（也有观点认为可设为 20%-40%）。"""

#texts = text_splitter.split_text(text)
texts = text_splitter.split_documents(clean_docs)
print(texts)

