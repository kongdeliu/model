"""deepag.py — corrected version.

Key fixes vs. the original:
  1. load_dotenv() no longer points at .venv/pyvenv.cfg (not a .env file).
  2. `internet_search` is a real callable tool (deepagents' `tools=` wants
     BaseTool/callables, not a raw dict) and no longer relies on OpenAI's
     server-side web search, which a third-party base_url cannot honour.
  3. invoke() sends {"messages": [...]} (plural) instead of {"message": ...}.
  4. The result is read out of the returned state dict: state["messages"][-1].
  5. The module-level `model.invoke("你好")` smoke test is gone.
  6. The CLI loop has an exit command, EOF/Ctrl-C handling and error handling.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

# --- configuration ---------------------------------------------------------

# Load the .env that sits next to this file (default lookup walks up from CWD).
load_dotenv(Path(__file__).with_name(".env"))

RESEARCH_INSTRUCTIONS = """You are an expert researcher. Your job is to conduct
thorough research and then write a polished report.

## `internet_search`

Use this to run an internet search for a given query. You can pass
`max_results` (default 5) and `topic` ("general" or "news").

Work like a researcher: decompose the question, run several searches from
different angles, cross-check facts across sources, then write a structured
report with a short summary, findings, and source URLs.
"""


def get_llm() -> ChatOpenAI:
    model = os.getenv("LLM_MODEL", "deepseek-flash")
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or None
    if not api_key:
        raise RuntimeError("未配置 LLM_API_KEY，请在 .env 或环境变量中设置")
    kw = {"model": model, "api_key": api_key, "temperature": 0}
    if base_url:
        kw["base_url"] = base_url
    return ChatOpenAI(**kw)


# --- the search tool -------------------------------------------------------

def internet_search(query: str, max_results: int = 5, topic: str = "general") -> str:
    """Search the internet and return the top results as plain text.

    Args:
        query: The search query.
        max_results: How many results to return (1-10).
        topic: "general" or "news".
    """
    max_results = max(1, min(int(max_results), 10))

    # --- option A: DuckDuckGo, no API key (pip install ddgs) ---
    from ddgs import DDGS  # verify the import name for your installed version

    with DDGS() as ddgs:
        hits = list(ddgs.text(query, max_results=max_results))

    if not hits:
        return f"No results for: {query}"

    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(
            f"{i}. {h.get('title', '')}\n"
            f"   URL: {h.get('href', '')}\n"
            f"   {h.get('body', '')}"
        )
    return "\n\n".join(lines)

    # --- option B: Tavily, better quality, needs TAVILY_API_KEY ---
    # from tavily import TavilyClient
    # client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    # res = client.search(query, max_results=max_results, topic=topic,
    #                     include_raw_content=False)
    # return "\n\n".join(
    #     f"{r['title']}\n{r['url']}\n{r['content']}" for r in res["results"]
    # )


# --- helpers ---------------------------------------------------------------

def message_text(msg) -> str:
    """Extract plain text from an AIMessage whose content may be a block list."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in ("text", "text_delta"):
            parts.append(block.get("text", ""))
    return "".join(parts)


def build_agent(workspace: Path, thread_scoped_memory: bool = True):
    workspace.mkdir(parents=True, exist_ok=True)
    return create_deep_agent(
        model=get_llm(),
        tools=[internet_search],
        system_prompt=RESEARCH_INSTRUCTIONS,
        backend=FilesystemBackend(root_dir=str(workspace)),
        checkpointer=MemorySaver() if thread_scoped_memory else None,
    )


# --- CLI -------------------------------------------------------------------

def main() -> None:
    workspace = Path(os.getenv("AGENT_WORKSPACE", r"D:\project\model\20261217"))
    agent = build_agent(workspace)

    # One thread per session: the agent keeps context across your questions
    # but each run starts clean. Use a fixed string (e.g. "1") if you want
    # conversation memory to persist between runs.
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 150}

    print("输入问题开始研究（exit / quit 退出）")
    while True:
        try:
            query = input("请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            break

        try:
            state = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config=config,
            )
            print(message_text(state["messages"][-1]))
        except KeyboardInterrupt:
            print("\n[已中断]")
        except Exception as exc:  # keep the REPL alive on tool/model errors
            print(f"\n[error] {type(exc).__name__}: {exc}\n")
        print("-" * 72)


if __name__ == "__main__":
    main()
