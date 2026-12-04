""" 

"""

from langchain_openai import ChatOpenAI


model = ChatOpenAI(model="qwen3.5:4b",
                   api_key="123",
                   base_url="http://127.0.0.1:11434/v1",
                   top_p=0.9,
                   extra_body={"enable_thinking": False},
                   max_tokens=1024,
                   temperature=0.8)

res = model.invoke("帮我写一手诗，类似李白的风格")


# top_K,temperature,控制输出的随机性的参数
""" 
大模型的本质是分类模型


"""
print(res)

