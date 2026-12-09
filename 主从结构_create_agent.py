import json
import shutil
import subprocess
from typing import Literal, NotRequired

import langchain

print(langchain.__file__)
print(langchain.__version__)

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    ToolCallLimitMiddleware,
    dynamic_prompt,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

import os
from dotenv import load_dotenv

load_dotenv(r"D:\project\model\.venv\pyvenv.cfg")

api_key = os.getenv("API_KEY")

ds_model = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com",
)

ds_model_flash = ChatOpenAI(
    model="deepseek-flash",
    api_key=api_key,
    base_url="https://api.deepseek.com",
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C",
        "上海": "多云，22°C",
        "广州": "小雨，26°C",
    }
    return data.get(city, f"{city}：{data[city]}")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


WORK_DIR = r"D:\project\model\20261208"
SHELL_TOOL_NAME = "run_shell_command"
MAX_WORKER_SHELL_CALLS = 4
MAX_OUTPUT_CHARS = 20_000


class ShellCommandInput(BaseModel):
    command: str = Field(description="要通过 Windows PowerShell 执行的非交互式命令")


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _json_shell_result(
    *,
    command: str,
    returncode: int | None,
    stdout: str | bytes | None = "",
    stderr: str | bytes | None = "",
) -> str:
    """给模型返回统一、可判断和可追溯的命令执行结果。"""
    stdout = _as_text(stdout)
    stderr = _as_text(stderr)
    return json.dumps(
        {
            "ok": returncode == 0,
            "shell": "Windows PowerShell",
            "command": command,
            "returncode": returncode,
            "stdout": stdout[:MAX_OUTPUT_CHARS],
            "stderr": stderr[:MAX_OUTPUT_CHARS],
        },
        ensure_ascii=False,
        indent=2,
    )


@tool(args_schema=ShellCommandInput)
def run_shell_command(command: str) -> str:
    """在 Windows 上通过 PowerShell 执行非交互式命令，并返回 stdout、stderr 和退出码。"""
    command = command.strip()
    if not command:
        return _json_shell_result(
            command=command,
            returncode=None,
            stderr="command is required",
        )

    powershell = shutil.which("pwsh") or shutil.which("powershell")
    if not powershell:
        return _json_shell_result(
            command=command,
            returncode=None,
            stderr="PowerShell executable was not found",
        )

    # 固定 PowerShell 的 UTF-8 输出编码，避免中文 stdout/stderr 乱码。
    script = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
        "$OutputEncoding = [Console]::OutputEncoding\n"
        f"{command}"
    )
    args = [
        powershell,
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ]

    try:
        completed = subprocess.run(
            args,
            cwd=WORK_DIR,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return _json_shell_result(
            command=command,
            returncode=None,
            stdout=exc.stdout or "",
            stderr=f"Command timed out after 120 seconds: {exc}",
        )
    except OSError as exc:
        return _json_shell_result(
            command=command,
            returncode=None,
            stderr=f"Failed to start PowerShell: {exc}",
        )

    return _json_shell_result(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


class WorkerState(AgentState):
    shell_commands: NotRequired[list[str]]


@wrap_tool_call(state_schema=WorkerState)
def block_duplicate_shell_commands(request, handler):
    """拦截完全相同的重复 shell 命令，并记录已经执行过的命令。"""
    if request.tool_call["name"] != SHELL_TOOL_NAME:
        return handler(request)

    command = str(request.tool_call["args"].get("command", "")).strip()
    previous = list(request.state.get("shell_commands") or [])
    if command in previous:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=(
                            "Duplicate command blocked. Inspect the previous stdout/stderr "
                            "instead of running the same command again."
                        ),
                        tool_call_id=request.tool_call["id"],
                        status="error",
                    )
                ]
            }
        )

    result = handler(request)
    if isinstance(result, ToolMessage):
        return Command(
            update={
                "messages": [result],
                "shell_commands": [*previous, command],
            }
        )
    return result


worker_shell_limiter = ToolCallLimitMiddleware(
    tool_name=SHELL_TOOL_NAME,
    run_limit=MAX_WORKER_SHELL_CALLS,
    exit_behavior="end",
)

SUB_SYSTEM = """你是子智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。
你不能再派发任务。
你只能通过 run_shell_command 执行 Windows PowerShell 命令；不要使用 Bash 专属语法。
每次执行命令后，必须根据返回 JSON 中的 returncode、stdout 和 stderr 判断结果。
不要重复执行相同命令。命令已经成功且输出足以完成任务时，直接给出最终答案。"""

worker_agent = create_agent(
    model=ds_model_flash,
    tools=[get_weather, calculate, run_shell_command],
    middleware=[block_duplicate_shell_commands, worker_shell_limiter],
    state_schema=WorkerState,
    system_prompt=SUB_SYSTEM,
)


class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    return Command(update=update)


@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)
    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply("没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。", tool_call_id)
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


class DuoState(AgentState):
    todos: NotRequired[list[dict]]


MASTER_PROMPT = """你是主智能体，只负责任务的拆分和判断任务是否执行完，不直接给结果，可以调用工具完成任务，包括创建文件写代码，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，可以查天气、做算术、创建文件写代码，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""


def _rounds_without_todo(messages: list) -> int:
    """统计最近一次 todo_write 之后，执行过工具的模型轮次。"""
    rounds = 0
    for message in reversed(messages):
        tool_calls = getattr(message, "tool_calls", None) or []
        if not tool_calls:
            continue
        tool_names = {call["name"] for call in tool_calls}
        if "todo_write" in tool_names:
            break
        rounds += 1
    return rounds


@dynamic_prompt
def master_prompt(request: ModelRequest) -> str:
    """每次调用主模型时，把最新任务列表和提醒注入系统提示词。"""
    todos = list(request.state.get("todos") or [])
    prompt = f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(todos)}"
    if _rounds_without_todo(request.messages) >= 3:
        prompt += "\n\n<reminder>Update your todos.</reminder>"
    return prompt


agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    middleware=[master_prompt],
    state_schema=DuoState,
    name="master_agent",
)


def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    while True:
        question = input("请输入的需求：")
        if question.strip() == "exit":
            break
        for event in agent.stream(
            {
                "messages": [HumanMessage(content=question)],
                "todos": [],
            },
            stream_mode="updates",
        ):
            for node, update in event.items():
                print(f"\n[{node}]")
                if "todos" in update:
                    print(render_todos(update["todos"]))
                if update.get("messages"):
                    _show(update["messages"][-1])
