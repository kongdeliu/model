# AI 聊天助手

基于 `Message.py` 中的 LangChain 模型调用，补全了 FastAPI 后端和响应式聊天网页。

## 功能

- FastAPI 提供网页与聊天接口
- 支持连续对话和最近 40 条上下文
- 当前浏览器标签页自动保存聊天记录
- 空消息、连接失败和服务未配置时均有提示
- 密钥只从环境变量读取，不写入源码或网页

## 启动

先设置模型 API Key：

```powershell
$env:CHAT_API_KEY="你的 API Key"
```

再启动服务：

```powershell
uv run python Message.py
```

浏览器访问 <http://127.0.0.1:8000>。

开发时可使用自动重载：

```powershell
uv run uvicorn Message:app --reload
```

接口文档位于 <http://127.0.0.1:8000/docs>。

## 可选环境变量

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `CHAT_API_KEY` | 无 | 模型 API Key，必填 |
| `CHAT_MODEL` | `qwen4-max` | 模型名称 |
| `CHAT_BASE_URL` | 阿里云百炼兼容地址 | 模型 API 地址 |
| `CHAT_SYSTEM_PROMPT` | 内置助手提示词 | 自定义助手角色 |
| `CHAT_HOST` | `127.0.0.1` | 服务监听地址 |
| `CHAT_PORT` | `8000` | 服务端口 |

也可以使用 `OPENAI_API_KEY` 作为 `CHAT_API_KEY` 的兼容变量。

## 接口

`POST /api/chat`

```json
{
  "messages": [
    { "role": "user", "content": "你好" }
  ]
}
```

返回：

```json
{
  "reply": "你好！有什么可以帮你？"
}
```
