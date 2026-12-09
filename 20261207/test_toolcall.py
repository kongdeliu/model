from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel,Field
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph.message import add_messages,MessagesState
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict
from dataclasses import dataclass
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="deepseek-flash",  
    api_key="sk-f5f49439f32f4255a76b8249f9079320",
    base_url="https://api.deepseek.com",
    extra_body={"enable_thinking": False}
)

class weather(BaseModel):
      city:str = Field(description="城市名称")
      
@tool(args_schema=weather)
def get_weather(city:str) -> str:
      "获取指定城市的天气信息"
      return f"{city}的天气是晴朗的"

@tool
def get_args(meney:str,pay:str) -> str:
      "获取指定金额和支付方式的参数"
      return {"meney":meney,"pay":pay}

class args(BaseModel):
      meney:str = Field(description="金额")
      pay:str = Field(description="支付方式")
# model_with_tools = model.bind_tools([get_weather])

# result = model_with_tools.invoke("我支付了100元，支付方式是支付宝")
# print(result)


model = model.with_structured_output(args,method="json_schema")
result = model.invoke("我支付了100元，支付宝只剩一块钱了")
print(result.model_dump_json())
