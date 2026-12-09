from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel,Field
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph.message import add_messages,MessagesState
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langgraph.checkpoint.memory import MemorySaver
import subprocess
from langgraph.store.base import BaseStore

model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="deepseek-flash",  
    api_key="sk-cec462893dda438e9224a83351c9ff52",
    base_url="https://api.deepseek.com",
    extra_body={"enable_thinking": False}
)

class weather(BaseModel):
      city:str = Field(description="城市名称")
      
@tool(args_schema=weather)
def get_weather(city:str) -> str:
      "获取指定城市的天气信息"
      return f"{city}的天气是晴朗的"

model_tool = model.bind_tools([get_weather])

def subChatbot(state:MessagesState):
      promp = ChatPromptTemplate.from_messages([
            ("system","""你是一个天气助手"""),
            MessagesPlaceholder(variable_name="messages"),
      ])
      chain = promp | model_tool
      return {"messages": [chain.invoke(state["messages"])]}

def continue_to_to(state:MessagesState):
      if state["messages"][-1].tool_calls:
            return "tool"
      else:
            return END
tool_node = ToolNode([get_weather])

builder = StateGraph(MessagesState)
builder.add_node("subChatbot",subChatbot)
builder.add_node("tool",tool_node)
builder.add_edge(START,"subChatbot")
builder.add_conditional_edges("subChatbot",continue_to_to,["tool",END])
builder.add_edge("tool","subChatbot")


# res = builder.invoke({"messages": [{"role":"user","content":"北京天气"}]})

# print(res["messages"])

checkpoint = MemorySaver()
graph = builder.compile(checkpoint=checkpoint,interrupt_before=["tool"])


res = graph.stream({"messages": [{"role":"user","content":"北京天气"}]},
                   config={"configurable": {"thread_id": "123"}})

for chunk in res:
    print(chunk, end="\n")
    
st = graph.get_state({"configurable": {"thread_id": "123"}})

print(st)

tool_name = st["messages"][-1].tool_calls[0]["name"]

if tool_name == "get_weather":
      for chunk in graph.stream({"messages": [{"role":"user","content":"北京天气"}]},
                                 config={"configurable": {"thread_id": "123"}}):
            print(chunk, end="\n")
            
else:
      last_msg = 