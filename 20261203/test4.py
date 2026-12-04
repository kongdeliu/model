# 分发

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from typing import TypedDict,Annotated
from operator import add

class State(TypedDict):
      subject:list[str]
      jokes:Annotated[list[str],add]
      
def con_joke(state:State):
      return {"jokes": [state['subject'][-1]]}

def continue_joke(state:State):
      result = []
      
      for s in state['subject']:
            result.append(Send("con_joke",State(subject=s)))
            
      return result

builder = StateGraph(State)
builder.add_node("con_joke",con_joke)
builder.add_node("continue_joke",continue_joke)
builder.add_edge("con_joke",END)



