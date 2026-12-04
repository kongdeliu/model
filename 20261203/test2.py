from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages,MessagesState
from langchain_core.messages import BaseMessage

class State(TypedDict):
      messages: Annotated[list[BaseMessage],add_messages]
      
