from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage,AIMessage


prompt = ChatPromptTemplate.from_messages([("system","你是{system_name}老师"),
                                            MessagesPlaceholder(variable_name="chat_history")
                                            ("human","解释一下：{input}")])

res = prompt.from_messages({"system_name":"物理","input":"什么是量子计算"})


model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)
user_dict = {"id1":[],"id2":[]}
while True:
      user_input = input("请输入：\n")
      user_input = input("请输入用户：\n")
      messages.append(HumanMessage(content=user_input))
      res = model.invoke(messages)
      print(res)
print(type(res))

print(res)
