
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver


class state(TypedDict):
      a:int 
      b:int 
      fo:[]
      
def nodel(state:state) -> state:
     fo = state["a"] + state["b"]
     
     return {"fo":state["fo"] + [fo],"a":state["a"] + 1}

def cond_edge(sta:state) -> str:
      if sta["fo"][-1] > 10:
            return END
      else:
            return "node1"

graph = StateGraph(state)

graph.add_node("node1",nodel)

graph.add_edge(START,"node1")

graph.add_conditional_edges("node1",cond_edge,["node1",END])


checkpoint = InMemorySaver()
com = graph.compile(checkpointer=checkpoint)
config={"configurable": {"thread_id": "my-test-thread-1"}}
res = com.invoke({"a":1,"b":2, "fo": []},
    config=config)
# 获取最新的状态快照
snapshot = com.get_state(config)

# snapshot 是一个 StateSnapshot 对象，你需要的状态数据在 .values 属性里
print(snapshot.values)

print(res)

com.get_graph().draw_mermaid_png(output_file_path="./gr_c.png")

 