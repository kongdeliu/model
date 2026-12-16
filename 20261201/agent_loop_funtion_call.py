
#告诉模型他有什么工具可以使用 以及工具需要的参数 
#模型根据问题的需要 选择工具 以及返回工具所需要的参数
#外部的代码去执行 工具

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from  langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage,SystemMessage
from pydantic import BaseModel,Field


model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)

class wInput(BaseModel):
    city: str = Field(description="城市名称")
class addInput(BaseModel):
    a: int = Field(description="第一个数")
    a: int = Field(description="第二个数")

@tool(args_schema=wInput)
def get_weather(city: str) -> str: # 工具函数 返回天气信息
    """ 获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=addInput)
def add(a: int, b: int) -> int: 
    "相加"
    return a + b


def run_tool(tool_name:str,parameters:str) -> str:
      if tool_name == "get_weather":
         res = get_weather.invoke(parameters)
         return f"天气函数的结果：{res}"
      elif tool_name == "add":
         res = add.invoke(parameters)
         return f"加法函数：{res}"

print(get_weather.description)
print(get_weather.args)
prompt = ChatPromptTemplate.from_messages([
    ("system", '你是一个ai助手'),
    MessagesPlaceholder(variable_name="history")
])
model_t = model.bind_tools([get_weather,add])

chain = prompt | model_t
history = []
while True:
    if len(history) == 0 or not isinstance(history[-1], ToolMessage):
         inp = input("请输入内容：")
         history.append({"role":"user","content":inp})
    res = chain.invoke({"history":history})
    if res.tool_calls:
        for tools in res.tool_calls:
            tool_name = tools["name"]
            parameters = tools["args"]
            result = run_tool(tool_name,parameters)
            history.append(ToolMessage(content=result,tool_call_id=tools["id"]))
    else:
        history.append({"role":"ai","content":res.content})
        print(res.content)
            

    

