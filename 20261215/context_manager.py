"""
context_manager.py

按“四步管线 + API 拒绝后的补救”管理聊天上下文。

依赖：
    pip install openai

核心流程：
    1. tool_result_budget：工具结果累计过大时，先把较大的旧结果完整落盘。
    2. snip_compact：消息数达到阈值时，保留系统消息和最近 N 条消息。
    3. micro_compact：上下文仍然过大时，把较旧的 tool result 替换为磁盘引用，
       最近几条工具结果保持原样。
    4. compact_history：仍超过阈值时，先保存完整 transcript，再调用 LLM 总结旧历史。
    补救：API 返回上下文过长错误时，执行 reactive_compact，最多重试一次。

注意：
- 落盘只保存原始工具结果，不会丢失其完整内容。
- 被替换成文件引用的工具结果，模型不能自动读取文件；需要你的工具执行器
  根据引用路径调用 load_tool_result()，或把文件内容作为后续工具结果重新传入。
- messages 使用 OpenAI Chat Completions 常见格式：
  {"role": "user"|"assistant"|"tool"|"system", "content": "..."}
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass
class ContextConfig:
    # 工具结果累计超过该字符数时，开始把较大的旧结果落盘
    tool_result_budget: int = 200_000

    # 消息数达到该值时，裁剪到 target_messages 条左右
    max_messages: int = 50
    target_messages: int = 30

    # 旧工具结果压缩后，最近多少条 tool result 保留完整内容
    keep_recent_tool_results: int = 3

    # 历史超过该字符数时，触发 LLM 摘要
    compact_history_chars: int = 50_000

    # 超过该值时，触发更积极的微压缩
    context_char_limit: int = 100_000

    # 摘要时保留最近多少条消息
    keep_recent_messages: int = 5

    # 文件保存目录
    storage_dir: str = "./context_store"

    # API prompt-too-long 错误后最多补救重试次数
    reactive_retry_limit: int = 1


class ContextManager:
    def __init__(
        self,
        config: ContextConfig | None = None,
        summarizer: Callable[[str], str] | None = None,
    ):
        self.config = config or ContextConfig()
        self.storage_dir = Path(self.config.storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.summarizer = summarizer

    # ---------- 基础工具 ----------

    @staticmethod
    def _content_text(content: Any) -> str:
        """把字符串或多模态 content 尽可能转成可计数文本。"""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        try:
            return json.dumps(content, ensure_ascii=False, default=str)
        except Exception:
            return str(content)

    @classmethod
    def estimate_chars(cls, messages: list[dict[str, Any]]) -> int:
        """字符数估算，不等同于 tokenizer 的 token 数。"""
        return sum(
            len(str(m.get("role", ""))) + len(cls._content_text(m.get("content")))
            + len(cls._content_text(m.get("tool_calls", "")))
            for m in messages
        )

    @staticmethod
    def _is_tool_result(message: dict[str, Any]) -> bool:
        return message.get("role") in {"tool", "function"}

    @staticmethod
    def _is_pinned(message: dict[str, Any]) -> bool:
        # system/developer 消息不能被普通裁剪删除
        return message.get("role") in {"system", "developer"}

    def _write_json(self, prefix: str, payload: Any) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        file_path = self.storage_dir / f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}.json"
        file_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return str(file_path.resolve())

    def save_transcript(self, messages: list[dict[str, Any]]) -> str:
        """在摘要或裁剪前保存完整对话，便于审计和恢复。"""
        return self._write_json("transcript", messages)

    def load_tool_result(self, path: str) -> Any:
        """按引用路径读取完整工具结果。"""
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def _persist_tool_message(self, message: dict[str, Any]) -> str:
        # 保存整个 message，保留 tool_call_id/name 等字段
        return self._write_json("tool_result", message)

    @staticmethod
    def _saved_path(message: dict[str, Any]) -> str | None:
        # 优先读内部字段；跨轮次后也可从占位文本中恢复路径
        path = message.get("_context_saved_path")
        if path:
            return str(path)
        match = re.search(
            r"文件路径：([^\\r\\n]+)",
            ContextManager._content_text(message.get("content")),
        )
        return match.group(1).strip() if match else None

    # ---------- Step 1：tool_result_budget ----------

    def tool_result_budget(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        工具结果累计超过预算时，将较大的旧工具结果完整落盘。
        最近 K 条工具结果暂不处理，优先保存更早且更大的结果。
        """
        result = [dict(m) for m in messages]
        tool_indices = [i for i, m in enumerate(result) if self._is_tool_result(m)]
        total_chars = sum(len(self._content_text(result[i].get("content"))) for i in tool_indices)

        if total_chars <= self.config.tool_result_budget:
            return result

        protected = set(tool_indices[-self.config.keep_recent_tool_results:])
        candidates = [
            i for i in tool_indices
            if i not in protected and not self._saved_path(result[i])
        ]
        # 先落盘最大项，直到工具结果的内存占用回到预算以内
        candidates.sort(
            key=lambda i: len(self._content_text(result[i].get("content"))),
            reverse=True,
        )

        for i in candidates:
            if total_chars <= self.config.tool_result_budget:
                break

            original = result[i]
            path = self._persist_tool_message(original)
            original["_context_saved_path"] = path
            original["content"] = (
                "[完整工具结果已保存到磁盘]\n"
                f"文件路径：{path}\n"
                "需要原始内容时，使用 ContextManager.load_tool_result(path) 读取。"
            )
            total_chars -= len(self._content_text(
                json.loads(Path(path).read_text(encoding="utf-8")).get("content")
            ))

        return result

    # ---------- Step 2：snip_compact ----------

    def snip_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        消息数过多时，保留 system/developer 消息及最近 target_messages 条消息。
        被裁掉的完整 transcript 会先落盘。
        """
        if len(messages) < self.config.max_messages:
            return messages

        self.save_transcript(messages)

        pinned = [m for m in messages if self._is_pinned(m)]
        non_pinned = [m for m in messages if not self._is_pinned(m)]
        recent = non_pinned[-self.config.target_messages:]

        # 避免 system/developer 被重复保留
        return pinned + recent

    # ---------- Step 3：micro_compact ----------

    def micro_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        保留最近 K 条工具结果；更早的工具结果替换成磁盘引用。
        若尚未落盘，则先落盘再替换。
        """
        result = [dict(m) for m in messages]
        tool_indices = [i for i, m in enumerate(result) if self._is_tool_result(m)]
        keep = set(tool_indices[-self.config.keep_recent_tool_results:])

        for i in tool_indices:
            if i in keep:
                continue

            message = result[i]
            path = self._saved_path(message)
            if not path:
                path = self._persist_tool_message(message)
                message["_context_saved_path"] = path

            message["content"] = (
                "[较早的工具结果已压缩；完整内容保存在磁盘]\n"
                f"文件路径：{path}\n"
                "如需细节，请读取该文件。"
            )

        return result

    # ---------- Step 4：compact_history ----------

    def _default_summarizer(self, transcript: str) -> str:
        if self.summarizer is None:
            raise RuntimeError(
                "上下文超过摘要阈值，但没有配置 summarizer。"
                "请传入 summarizer 函数，或暂时调高 compact_history_chars。"
            )
        return self.summarizer(transcript)

    def compact_history(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        先保存完整 transcript，再总结较早历史，保留最近几条消息。
        摘要作为 system 消息插入，避免伪装成用户或 assistant 的原始发言。
        """
        if self.estimate_chars(messages) <= self.config.compact_history_chars:
            return messages

        transcript_path = self.save_transcript(messages)

        pinned = [m for m in messages if self._is_pinned(m)]
        conversation = [m for m in messages if not self._is_pinned(m)]

        if len(conversation) <= self.config.keep_recent_messages:
            old_messages = conversation[:-1]
            recent_messages = conversation[-1:]
        else:
            old_messages = conversation[:-self.config.keep_recent_messages]
            recent_messages = conversation[-self.config.keep_recent_messages:]

        old_text = json.dumps(old_messages, ensure_ascii=False, indent=2, default=str)
        summary = self._default_summarizer(old_text)

        summary_message = {
            "role": "system",
            "content": (
                "以下是此前对话的历史摘要。它用于保持上下文连续性；"
                "若与用户最新指令冲突，以最新指令为准。\n\n"
                f"{summary}\n\n"
                f"完整历史 transcript：{transcript_path}"
            ),
        }

        # 保留原 system/developer 指令，历史摘要放在其后
        return pinned + [summary_message] + recent_messages

    # ---------- 预处理总入口 ----------

    def prepare(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        每轮请求前执行：
        Step 1 -> Step 2 -> Step 3（超限时）-> Step 4（仍超限时）
        """
        prepared = self.tool_result_budget(messages)
        prepared = self.snip_compact(prepared)

        if self.estimate_chars(prepared) > self.config.context_char_limit:
            prepared = self.micro_compact(prepared)

        if self.estimate_chars(prepared) > self.config.compact_history_chars:
            prepared = self.compact_history(prepared)

        # 清除内部元数据，避免 OpenAI API 收到不认识的字段
        for message in prepared:
            message.pop("_context_saved_path", None)

        return prepared

    # ---------- API 拒绝后的补救 ----------

    @staticmethod
    def is_context_length_error(error: Exception) -> bool:
        text = str(error).lower()
        keywords = (
            "prompt_too_long",
            "context_length_exceeded",
            "maximum context length",
            "too many tokens",
            "input is too long",
        )
        return any(keyword in text for keyword in keywords)

    def reactive_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        API 明确返回 prompt-too-long 时调用：
        保存完整 transcript，摘要旧历史，保留最近消息。
        """
        self.save_transcript(messages)

        # 先压缩旧工具结果，再强制走历史摘要
        compacted = self.micro_compact(messages)
        old_threshold = self.config.compact_history_chars
        try:
            self.config.compact_history_chars = 0
            compacted = self.compact_history(compacted)
        finally:
            self.config.compact_history_chars = old_threshold

        return compacted

    def call_with_retry(
        self,
        api_call: Callable[[list[dict[str, Any]]], Any],
        messages: list[dict[str, Any]],
    ) -> tuple[Any, list[dict[str, Any]]]:
        """
        包装你的模型 API 调用。
        api_call 接收 messages 并返回模型响应。
        只对识别出的上下文长度错误进行补救，最多重试 reactive_retry_limit 次。
        """
        current = self.prepare(messages)

        for attempt in range(self.config.reactive_retry_limit + 1):
            try:
                return api_call(current), current
            except Exception as exc:
                if (
                    not self.is_context_length_error(exc)
                    or attempt >= self.config.reactive_retry_limit
                ):
                    raise
                current = self.reactive_compact(current)

        raise RuntimeError("不应到达的代码路径")


# ---------- OpenAI Chat Completions 用法示例 ----------

def build_openai_summarizer(model: str = "gpt-4.1-mini"):
    """
    创建一个使用 OpenAI API 的摘要器。
    OPENAI_API_KEY 从环境变量读取。
    """
    from openai import OpenAI

    client = OpenAI()

    def summarize(old_history: str) -> str:
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是对话历史压缩器。请用中文提炼可供后续对话使用的摘要。"
                        "保留：用户目标、已确认事实、关键决定、约束条件、未完成任务、"
                        "重要代码接口和错误信息。删除寒暄、重复内容和过时细节。"
                        "不要编造；不确定的信息标注为不确定。"
                    ),
                },
                {"role": "user", "content": old_history},
            ],
        )
        return response.choices[0].message.content or ""

    return summarize


if __name__ == "__main__":
    # 示例：不配置 API 时先测试前三步；触发历史摘要时需要配置 summarizer。
    config = ContextConfig(
        tool_result_budget=200_000,
        max_messages=50,
        target_messages=30,
        keep_recent_tool_results=3,
        compact_history_chars=50_000,
        context_char_limit=100_000,
        storage_dir="./context_store",
    )

    # 实际使用时启用下面两行：
    # summarizer = build_openai_summarizer(model="gpt-4.1-mini")
    # manager = ContextManager(config=config, summarizer=summarizer)

    manager = ContextManager(config=config)

    demo_messages = [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "请分析下面的工具结果。"},
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": "示例工具结果。" * 10000,
        },
        {"role": "assistant", "content": "这是示例回复。"},
    ]

    prepared = manager.prepare(demo_messages)
    print("原始字符数：", manager.estimate_chars(demo_messages))
    print("处理后字符数：", manager.estimate_chars(prepared))
    print("处理后消息数：", len(prepared))
    print(json.dumps(prepared, ensure_ascii=False, indent=2))
