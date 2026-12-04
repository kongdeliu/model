#
import json
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from langchain_openai import ChatOpenAI



class BookInfo(BaseModel):
      book_name:str = Field(description="书籍的名字")
      autror_name:str = Field(description="书籍的作者")
      
parser = PydanticOutputParser(pydantic_object=BookInfo)
print(parser.get_format_instructions())
# 1. 初始化本地模型
# model = ChatOllama(
#     model="qwen3.5:4b", 
#     base_url="http://127.0.0.1:11434"
# )
model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": True}
)

# 2. 初始化 JSON 解析器
#parser = JsonOutputParser()

# 获取解析器生成的格式说明指令
# 注意：为了确保模型知道要输出哪些字段，我们可以提供一个示例格式
format_instructions = parser.get_format_instructions()

# 3. 构建 Prompt 模板
prompt = PromptTemplate(
    template=(
        "你是一个图书管理助手，请根据用户的问题来回答问题。\n"
        "输出格式要求：{format_instructions}\n"
        "用户的问题是：{question}"
    ),
    input_variables=["format_instructions", "question"]
)

# 4. 使用 LCEL (管道符 |) 构建处理链
chain = prompt | model | parser

# 5. 调用链
question_text = "唐代诗人的代表作，列举5个"
res = chain.invoke({
    "question": question_text,
    "format_instructions": format_instructions
})

# 6. 打印结果
print("解析后的结果 (字典):", res)
print("结果类型:", type(res))

# 如果想看具体字段（假设模型按标准格式输出），可以这样取值：
# print("天气:", res.get("weather"))

print(res.model_dump()) # 转化成字典
