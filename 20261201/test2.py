import subprocess
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode
from  langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory



model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)

class BashInput(BaseModel):
      command: str = Field(description="要执行的bash命令")

@tool(args_schema=BashInput)
def run_bash_command(command:str) -> str:
      """在本地执行 Bash 命令或 CMD 命令，并返回执行结果。"""
      dangerous = ["rm -rf /","sudo","shutdown","reboot","> /dev/"]
      if command in dangerous:
            return "Error"
      try:
            r = subprocess.run(command,shell=True,cwd = r"D:\project\model\20261201",capture_output=True,text=True,
                               errors="replace",timeout=120)
            out = (r.stdout + r.stderr).strip()
            if r.returncode == 0:
                  return "在本地执行 Bash 命令或 CMD 命令，执行成功"
            return out[:50000] if out else "No output"
            
      except Exception as e:
            return f"Error:{e}"
      
class wInput(BaseModel):
    city: str = Field(description="城市名称")
class addInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=wInput)
def get_weather(city: str) -> str: # 工具函数 返回天气信息
    """ 获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=addInput)
def add(a: int, b: int) -> int: 
    "相加"
    return a + b



prompt = ChatPromptTemplate.from_messages([
    ("system", '你是一个ai助手,可以帮我查询天气，操作电脑，做加法运算，不能有以下操作：["rm -rf /","sudo","shutdown","reboot","> /dev/"]'),
    MessagesPlaceholder(variable_name="messages")
])
model_t = model.bind_tools([get_weather,add,run_bash_command])
# 获取最新的状态快照
chain = prompt | model_t
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
      
def nodel(state:AgentState) -> AgentState:
     res = chain.invoke({"messages":state["messages"]})
     
     return {"messages":[res]}

def cond_edge(state:AgentState) -> str:
      last = state["messages"][-1]
      if getattr(last, "tool_calls", None):
            return "tools"
      return END
tools = [get_weather, add, run_bash_command]
tool_node = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_edge(START,"node1")
graph.add_node("node1",nodel)
graph.add_node("tools",tool_node)
graph.add_conditional_edges("node1",cond_edge,["tools",END])
graph.add_edge("tools","node1")

checkpoint = InMemorySaver()
com_graph = graph.compile(checkpointer=checkpoint)
cnt = 0
while True:
    inp = input("请输入内容：")
    cnt += 1
    config={"configurable": {"thread_id": "my-test-thread-1","session_id": "user567" + str(cnt)}}
    if inp.strip().lower() in ("q", "quit", "exit"):
            break
    if not inp.strip():
          continue
    result = com_graph.invoke(
        {"messages": [HumanMessage(content=inp)]},
        config=config,
    )
    print("AI:", result["messages"][-1].content)
            
