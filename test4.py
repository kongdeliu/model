from langchain_openai import ChatOpenAI



model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen3.5:4b",  
    api_key="1111",
    base_url="http://127.0.0.1:11434/v1",
    extra_body={"enable_thinking": True}
)

res = model.invoke("你是谁")
print(res)