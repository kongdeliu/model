from langchain.agents.middleware import (
      wrap_model_call,
      ModelRequest,
      ModelResponse,
      SummarizationMiddleware,
      dynamic_prompt
)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from typing import Callable
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain.messages import ToolMessage
from langchain.tools import tool



load_dotenv(r"D:\project\model\.venv\pyvenv.cfg")
def get_llm():
    model = os.getenv("LLM_MODEL", "deepseek-flash")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or None
    if not api_key:
        raise RuntimeError("未配置 LLM_API_KEY，请在 .env 或环境变量中设置")
    kw = {"model": model, "openai_api_key": api_key, "temperature": 0}
    if base_url:
        kw["base_url"] = base_url
    return ChatOpenAI(**kw)


model = get_llm()

# res = model.invoke("你好")

# print(res)

@dynamic_prompt
def prompt(request: ModelRequest) -> str:
    return "你是一个专业的数学助手"



@wrap_model_call
def call_model(request: ModelRequest,handler:Callable[[ModelRequest],ModelResponse]) -> ModelResponse:
    for count in range(3):
        try:
             return handler(request)
        except Exception as e:
              if count == 2:
                     raise e
        
@wrap_tool_call
def call_tool(request: ToolCallRequest,handler:Callable[[ToolCallRequest],ToolMessage]) -> ToolMessage:
    for count in range(3):
        try:
             print("--------call_tool-------------")
             return handler(request)
        except Exception as e:
              if count == 2:
                     raise e
@tool
def add(a: int, b: int) -> str:
      """添加两个整数 """
      return str(f"{a} + {b} = {a + b}" )

summarizer = SummarizationMiddleware(model=model,trigger=("messages",10),keep = ("messages",4))
agent = create_agent(model = model,
                     tools = [add],
                     middleware = [call_model,call_tool,summarizer,prompt],
                     system_prompt = "你是一个天气助手，你可以回答用户关于天气的问题。"
                     )


res = agent.invoke({
    "messages": [HumanMessage(content="1 + 10000 等多少")]
})
print(res)
