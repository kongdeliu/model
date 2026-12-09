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
from langchain.agents import AgentState


from langchain.agents.structured_output import ToolStrategy




model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="deepseek-flash",  
    api_key="sk-04d24c6824454480a9ee96bcc2f2e3f4",
    base_url="https://api.deepseek.com",
    extra_body={"enable_thinking": False}
)

class weather(BaseModel):
      city:str = Field(description="城市名称")
      
@tool(args_schema=weather)
def get_weather(city:str) -> str:
      "获取指定城市的天气信息"
      return f"{city}的天气是晴朗的"

class args(BaseModel):
      meney:str = Field(description="金额")
      pay:str = Field(description="支付方式")


class AtState(AgentState):
      city:str = Field(description="城市名称")
      
@dataclass
class AgentContext:
      user_id:str = Field(description="用户ID")
      
tool_list = [get_weather]

agent = create_agent(
    model=model,
    tools=tool_list,
    system_prompt="你是一个天气助手",
    state_schema=AtState,
    context_schema=AgentContext,
    store = InMemoryStore(),
    checkpointer = InMemorySaver(),
    response_format=ToolStrategy(args)
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "我支付了100元，支付方式是支付宝"}]},
    config={"configurable": {"thread_id": "your-unique-session-id"}},
    context=AgentContext(user_id="123")   # 独立参数，不要放进 config 里
)
print(result)