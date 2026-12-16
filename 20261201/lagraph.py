
from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class state(TypedDict):
      a:int 
      b:int 
      fo:str
      
def nodel(state:state) -> state:
     c = state["a"] + state["b"]
     
     return {"fo":f"c={c}"}

graph = StateGraph(state)

graph.add_node("node1",nodel)

graph.add_edge(START,"node1")

graph.add_edge("node1",END)

com = graph.compile()

res = com.invoke({"a":1,"b":2})

print(res)

com.get_graph().draw_mermaid_png(output_file_path="./gr.png")

 