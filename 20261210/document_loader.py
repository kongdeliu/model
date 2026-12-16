from langchain_community.document_loaders import PyPDFLoader,UnstructuredWordDocumentLoader


pdf = PyPDFLoader(r"D:\project\48_kejian\06-python面向对象.pdf")

docs = pdf.load()

print(type(docs))
print(docs[0:10])

# word = UnstructuredWordDocumentLoader(file_path=r"C:\Users\Student\Desktop\loader1.docx",mode="elements")

# docs = word.load()

# print(type(docs))
# print(docs[:10])

""" 
使用正则表达式清洗数据

"""
from jionlp import jio


