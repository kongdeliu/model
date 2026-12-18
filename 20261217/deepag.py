from deepagents import create_deep_agent
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from deepagents.backends import FilesystemBackend, LocalShellBackend

# OpenAI's built-in web search — no extra install or API key needed
internet_search = {"type": "web_search"}

research_instructions = """ 
你是一个写代码的专家，你负责根据用户的需求，写代码。
"""

load_dotenv(r"D:\project\model\.venv\pyvenv.cfg")
def get_llm():
    model = os.getenv("LLM_MODEL", "deepseek-flash")
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or None
    if not api_key:
        raise RuntimeError("未配置 LLM_API_KEY，请在 .env 或环境变量中设置")
    kw = {"model": model, "openai_api_key": api_key, "temperature": 0}
    if base_url:
        kw["base_url"] = base_url
    return ChatOpenAI(**kw)


model = get_llm()

# res = model.invoke("你好")
# print(res.content)
from langgraph.checkpoint.memory import MemorySaver

checkpoint = MemorySaver()
agent = create_deep_agent(
    model=get_llm(),
    system_prompt=research_instructions,
    backend=LocalShellBackend(root_dir=r"D:\project\model\20261217",virtual_mode=True, inherit_env=True,env={"PYTHONIOENCODING": "cp936:backslashreplace"},),
    checkpointer=checkpoint,
)


def main():
      while True:
          query = input("请输入问题：")
          res = agent.invoke({"messages": {"role": "user", "content": query}},config={"configurable": {"thread_id": "1"},"recursion_limit": 20})
          print(res["messages"][-1])
          
if __name__ == "__main__":
      main()
      
