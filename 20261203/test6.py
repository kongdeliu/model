from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.redis import RedisSaver
from langgraph.graph.message import add_messages,MessagesState
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI



model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)

def chatbot(state:MessagesState):
      return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("chatbot",chatbot)
builder.add_edge(START,"chatbot")
builder.add_edge("chatbot",END)
db_url = "redis://localhost:6379/0"
with RedisSaver.from_conn_string(db_url) as checkpoint:
      checkpoint.setup()
      graph = builder.compile(checkpointer=checkpoint)

      print(graph.invoke({"messages": [{"role": "user", "content": "我叫张三"}]}, 
                  config={"configurable": {"thread_id": "my-test-thread-1"}}))


      print(graph.invoke({"messages": [{"role": "user", "content": "我叫什么"}]}, 
                  config={"configurable": {"thread_id": "my-test-thread-1"}}))
      
