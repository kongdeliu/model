from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages,MessagesState
from langchain_core.messages import BaseMessage
from operator import add

class SubState(TypedDict):
      foo:Annotated[list[int],add]
      
def node1(state:SubState):
      return {"foo":[state['foo'][-1] + 1]}

def node2(state:SubState):
      return {"foo":[state['foo'][-1] + 2]}

subgraph = StateGraph(SubState)
subgraph.add_node("node1",node1)
subgraph.add_node("node2",node2)
subgraph.add_edge(START,"node1")
subgraph.add_edge("node1","node2")
subgraph.add_edge("node2",END)

subgraph = subgraph.compile()


class State(TypedDict):
      foo:Annotated[list[int],add]
      
def node_main1(state:State):
      return {"foo":[state['foo'][-1] + 5]}


def node_main2(state:State):
      return {"foo":[state['foo'][-1] + 6]}

def node_main3(state:State):
      return {"foo":[state['foo'][-1] + 7]}

main_graph = StateGraph(State)

main_graph.add_node("node_main1",node_main1)
main_graph.add_node("node_main2",node_main2)
main_graph.add_node("node_main3",node_main3)
main_graph.add_node("subgraph",subgraph)
main_graph.add_edge(START,"node_main1")
main_graph.add_edge("node_main1","node_main2")
main_graph.add_edge("node_main1","subgraph")
main_graph.add_edge("node_main2","node_main3")
#main_graph.add_edge("subgraph","node_main3")
main_graph.add_edge("node_main3",END)
main_c = main_graph.compile()

res = main_c.invoke({"foo":[1]})

print(res)
