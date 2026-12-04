import json
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# 1. 初始化本地模型
model = ChatOllama(
    model="qwen3.5:4b", 
    base_url="http://127.0.0.1:11434"
)

# 2. 初始化 JSON 解析器
parser = JsonOutputParser()

# 获取解析器生成的格式说明指令
# 注意：为了确保模型知道要输出哪些字段，我们可以提供一个示例格式
format_instructions = parser.get_format_instructions()

# 3. 构建 Prompt 模板
prompt = PromptTemplate(
    template=(
        "你是一个天气助手，请根据用户的问题来回答天气情况。\n"
        "输出格式要求：{format_instructions}\n"
        "用户的问题是：{question}"
    ),
    input_variables=["format_instructions", "question"]
)

# 4. 使用 LCEL (管道符 |) 构建处理链
chain = prompt | model | parser

# 5. 调用链
question_text = "成都今天的天气"
res = chain.invoke({
    "question": question_text,
    "format_instructions": format_instructions
})

# 6. 打印结果
print("解析后的结果 (字典):", res)
print("结果类型:", type(res))

# 如果想看具体字段（假设模型按标准格式输出），可以这样取值：
# print("天气:", res.get("weather"))