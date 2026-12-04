from langgraph.store.memory import InMemoryStore

memory_store = InMemoryStore()

namespace = ("memories","user_1")

memory_store.put(namespace, "name", {"name": "张三"}) 
memory_store.put(namespace, "age", {"age": 18})

memories = memory_store.get(namespace,"name")

print(memories)

# 相识度匹配
memories = memory_store.search(namespace, query="张三")
print(memories)
