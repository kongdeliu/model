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

# ---------- 工具定义 ----------
class BashInput(BaseModel):
    command: str = Field(description="要执行的bash命令")

@tool(args_schema=BashInput)
def run_bash_command(command: str) -> str:
    """在本地执行 Bash/CMD 命令，并返回执行结果。"""
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: 包含危险命令，已拒绝执行"
    try:
        r = subprocess.run(
            command, shell=True, cwd=r"D:\project\model\20261201",
            capture_output=True, text=True, errors="replace", timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        if r.returncode == 0:
            return out[:5000] if out else "执行成功，无输出"
        return out[:5000] if out else "No output"
    except Exception as e:
        return f"Error: {e}"

class WInput(BaseModel):
    city: str = Field(description="城市名称")

class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=WInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """相加"""
    return a + b

tools = [get_weather, add, run_bash_command]

# ---------- 模型 ----------
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False},
)
model_t = model.bind_tools(tools)

# ---------- 状态 ----------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ---------- 节点 ----------
def call_model(state: AgentState):
    response = model_t.invoke(state["messages"])
    return {"messages": [response]}   # 保留完整 AIMessage，含 tool_calls

tool_node = ToolNode(tools)

def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END

# ---------- 构图 ----------
builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")   # 工具执行完回到模型，形成循环

checkpoint = InMemorySaver()
graph = builder.compile(checkpointer=checkpoint)
graph.get_graph().draw_mermaid_png(output_file_path="./gr_agent.png")
config = {"configurable": {"thread_id": "my-test-thread-1"}}

# ---------- 多轮对话 ----------
while True:
    inp = input("\n请输入内容（q 退出）：")
    if inp.strip().lower() in ("q", "quit", "exit"):
        break
    if not inp.strip():
        continue

    result = graph.invoke(
        {"messages": [HumanMessage(content=inp)]},
        config=config,
    )
    print("AI:", result["messages"][-1].content)