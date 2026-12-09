# -*- coding: utf-8 -*-
"""基于 LangGraph 的 Text-to-SQL Agent（单文件精简版，MySQL + pymysql）。

流程：意图/权限校验 -> Schema 检索 -> SQL 生成 -> 多层校验(失败重试)
      -> EXPLAIN+执行 -> 结果校验 -> 自然语言回答

运行：python text2sql_agent.py "你的问题"
"""
import os
import re
import sys

import pymysql
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing import Literal, TypedDict

load_dotenv(r"D:\project\model\.venv\pyvenv.cfg")

# ---------- 配置 ----------
MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "root",
    "database": "img_search",
    "charset": "utf8mb4",
}
TABLE_FILTER = None          # 例如 ["images"] 只检索这些表；None 表示全部
MAX_RETRIES = 2
MAX_ROWS = 50

FORBIDDEN = ["drop", "delete", "update", "insert", "create", "alter", "rename",
             "truncate", "replace", "grant", "revoke", "lock", "outfile",
             "dumpfile", "load_file", "benchmark"]

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS images (
  id         INT UNSIGNED NOT NULL AUTO_INCREMENT,
  url        VARCHAR(512) NOT NULL,
  title      VARCHAR(255) DEFAULT NULL,
  tags       VARCHAR(255) DEFAULT NULL,
  category   VARCHAR(64)  DEFAULT NULL,
  created_at DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_category (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


# ---------- LLM ----------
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


# ---------- 数据库 ----------
def get_connection():
    return pymysql.connect(**MYSQL_CONFIG, autocommit=True)


def init_db():
    base = {k: v for k, v in MYSQL_CONFIG.items() if k != "database"}
    server = pymysql.connect(**base, autocommit=True)
    try:
        with server.cursor() as cur:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_CONFIG['database']}` "
                        "DEFAULT CHARACTER SET utf8mb4")
    finally:
        server.close()
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(TABLE_DDL)
    finally:
        conn.close()


def get_schema():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [r[0] for r in cur.fetchall()]
            if TABLE_FILTER:
                tables = [t for t in tables if t in TABLE_FILTER]
            parts = []
            for t in tables:
                cur.execute(f"SHOW CREATE TABLE `{t}`")
                parts.append(cur.fetchone()[1])
            return "\n\n".join(parts) or "（无可用表）"
    finally:
        conn.close()


# ---------- SQL 校验（多层） ----------
def validate_sql(sql, conn):
    errors = []
    s = sql.strip()
    upper = s.upper()
    # 层 1：只读 + 单语句 + 危险关键字
    if ";" in s.rstrip(";"):
        errors.append("[安全] 禁止多条 SQL")
    if (upper.split(None, 1)[0] if upper else "") not in ("SELECT", "WITH"):
        errors.append("[安全] 仅允许 SELECT/WITH 只读查询")
    for kw in FORBIDDEN:
        if re.search(r"\b" + kw + r"\b", upper):
            errors.append(f"[安全] 危险关键字: {kw}")
    # 层 2：交给 MySQL 解析器校验（未知表/列也会报错）
    try:
        with conn.cursor() as cur:
            cur.execute("EXPLAIN " + sql)
            cur.fetchall()
    except Exception as e:  # noqa: BLE001
        errors.append(f"[语法] {e}")
    return errors


# ---------- 结构化输出 ----------
class IntentDecision(BaseModel):
    is_data_query: bool = Field(description="是否查询数据库数据")
    allowed: bool = Field(description="权限是否允许（只读默认允许）")


class SQLOutput(BaseModel):
    sql: str = Field(description="一条 SELECT 或 WITH 开头的 SQL")


class AnswerOutput(BaseModel):
    answer: str = Field(description="中文自然语言回答")


INTENT_PROMPT = "判断用户问题是否为数据库查询请求，以及是否允许（只读查询默认允许）。"
SQL_PROMPT = "根据 Schema 生成一条 MySQL 只读 SQL，只输出 SQL 本身。\nSchema:\n{schema}"
ANSWER_PROMPT = "根据查询结果用简洁中文回答，空结果请说明。列:{columns}\n结果:\n{rows}"


# ---------- 状态与节点 ----------
class State(TypedDict, total=False):
    question: str
    decline: str
    schema: str
    sql: str
    errors: list
    retries: int
    columns: list
    rows: list
    answer: str


def node_intent(state: State) -> dict:
    d = get_llm().with_structured_output(IntentDecision).invoke(
        [SystemMessage(content=INTENT_PROMPT), HumanMessage(content=state["question"])])
    if not d.is_data_query:
        return {"decline": "该问题不是数据库查询请求。"}
    if not d.allowed:
        return {"decline": "权限校验未通过：仅支持只读查询。"}
    return {"decline": ""}


def route_intent(state: State) -> Literal["schema", "answer"]:
    return "answer" if state["decline"] else "schema"


def node_schema(state: State) -> dict:
    return {"schema": get_schema()}


def node_generate(state: State) -> dict:
    prompt = SQL_PROMPT.format(schema=state["schema"])
    if state.get("errors"):
        prompt += "\n上次校验失败，请修正:\n" + "\n".join(f"- {e}" for e in state["errors"])
    out = get_llm().with_structured_output(SQLOutput).invoke(
        [SystemMessage(content=prompt), HumanMessage(content=state["question"])])
    return {"sql": out.sql.strip(), "errors": [],
            "retries": state.get("retries", 0) + (1 if state.get("errors") else 0)}


def node_validate(state: State) -> dict:
    conn = get_connection()
    try:
        return {"errors": validate_sql(state["sql"], conn)}
    finally:
        conn.close()


def route_validate(state: State) -> Literal["execute", "generate", "answer"]:
    if not state["errors"]:
        return "execute"
    return "generate" if state.get("retries", 0) < MAX_RETRIES else "answer"


def node_execute(state: State) -> dict:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(state["sql"])
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(MAX_ROWS)
        return {"columns": columns, "rows": rows}
    except Exception as e:  # noqa: BLE001
        return {"columns": [], "rows": [], "answer": f"执行失败：{e}"}
    finally:
        conn.close()


def node_answer(state: State) -> dict:
    if state.get("decline"):
        return {"answer": state["decline"]}
    if state.get("errors") and state.get("retries", 0) >= MAX_RETRIES:
        return {"answer": "多次校验失败，未能生成有效 SQL。"}
    if not state.get("rows"):
        return {"answer": state.get("answer") or "未查询到符合条件的数据。"}
    rows = "\n".join(" | ".join(str(x) for x in r) for r in state["rows"][:20])
    out = get_llm().with_structured_output(AnswerOutput).invoke(
        [SystemMessage(content=ANSWER_PROMPT.format(columns=", ".join(state["columns"]), rows=rows)),
         HumanMessage(content=state["question"])])
    return {"answer": out.answer}


# ---------- 图 ----------
def build_graph():
    g = StateGraph(State)
    for name, fn in [("intent", node_intent), ("schema", node_schema),
                     ("generate", node_generate), ("validate", node_validate),
                     ("execute", node_execute), ("answer", node_answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "intent")
    g.add_conditional_edges("intent", route_intent, {"schema": "schema", "answer": "answer"})
    g.add_edge("schema", "generate")
    g.add_edge("generate", "validate")
    g.add_conditional_edges("validate", route_validate,
                            {"execute": "execute", "generate": "generate", "answer": "answer"})
    g.add_edge("execute", "answer")
    g.add_edge("answer", END)
    return g.compile()


graph = build_graph()
graph.get_graph().draw_mermaid_png(output_file_path="./gr.png")

# ---------- 入口 ----------
def main():
    try:
        init_db()
    except Exception as e:  # noqa: BLE001
        print(f"数据库初始化失败：{e}\n请确认 MySQL 已启动且 MYSQL_CONFIG 正确。")
        sys.exit(1)

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("请输入问题：").strip()
    r = graph.invoke({"question": question})
    print("SQL ：", r.get("sql", ""))
    print("回答：", r.get("answer", ""))


if __name__ == "__main__":
    main()
