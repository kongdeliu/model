from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.retrievers import MultiQueryRetriever
from langchain.agents import create_agent
import asyncio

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
async def main():
    
    mcp_config = {
        "12306-mcp": {
            "transport": "streamable-http",
            "url": "https://mcp.api-inference.modelscope.net/a252af1763d74f/mcp"
        }
    }

    mcp_client_tools = await MCPAdapter(mcp_config).list_tools()

    model = get_llm()

    agent = create_agent(
        model=model,
        tools=mcp_client_tools
    )

    context = await agent.ainvoke({"messages": [("user", "成都到贵州的高铁车次,只需要直达的，不需要转车，格式：车次 时间 价格")]})

    print(context)
    
asyncio.run(main())




