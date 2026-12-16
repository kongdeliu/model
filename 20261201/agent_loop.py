
#告诉模型他有什么工具可以使用 以及工具需要的参数 
#模型根据问题的需要 选择工具 以及返回工具所需要的参数
#外部的代码去执行 工具

from langchain_ollama import ChatOllama
from  langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from langchain_core.output_parsers import JsonOutputParser

from langchain_core.messages import AIMessage,HumanMessage,ToolMessage,SystemMessage
from langchain_openai import ChatOpenAI
model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)


def get_weather(city: str) -> str: # 工具函数 返回天气信息
    return f"The weather in {city} is sunny."


def add(a: int, b: int) -> int: # 工具函数 返回两个数的和
    return a + b


prompt = ChatPromptTemplate.from_messages([
    ("system", '''你是一个ai助手，你有以下工具可以使用：{tool}，请根据用户的问题选择合适的工具。
你必须只输出一个 JSON 对象。
需要调用工具时：
{{"tool_name": "get_weather", "parameters": {{"city": "北京"}}}}
不需要工具时：
{{"content_message": "回复用户的内容"}}'''),
    MessagesPlaceholder(variable_name="history")
])


tools = """
get_weather(city: str) -> str: #  city: 城市名称 工具函数 返回天气信息
add(a: int, b: int) -> int: #  a: 第一个数  b: 第二个数   工具函数 返回两个数的和

例子:{'tool_name': 'get_weather', 'parameters': {'city': '北京'}}

"""


chain = prompt | model | JsonOutputParser()





history = []



def run_tool(tool_name:str,parameters:str) -> str:
      if tool_name == "get_weather":
         res = get_weather(**parameters)
         return f"天气函数的结果：{res}"
      elif tool_name == "add":
         res = add(**parameters)
         return f"加法函数：{res}"


if __name__ == "__main__":
      flag = True
      while True:
            if flag:
                  inp = input("请输入内容：")
                  history.append(HumanMessage(content=inp))
            res = chain.invoke({"tool": tools,  "history": history})
            if "tool_name" in res:
                  msg = run_tool(res["tool_name"],res["parameters"])
                  print("toolmsg:",msg)
                  history.append(HumanMessage(content=msg))
                  flag = False
            else:
                  msgAi = res["content_message"]
                  history.append(AIMessage(content=str(msgAi)))
                  flag = True
                  print(msgAi)

                  

      
