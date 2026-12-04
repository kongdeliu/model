from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

template = "给我讲一个{adjective}的关于{content}的笑话。"

multiple_prompt = PromptTemplate(
      
      input_variables=["adjective","content"],
      template=template
)

model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)

res = multiple_prompt.invoke({"adjective":"有趣的","content":"足球的"})

print(res.to_messages())
print(type(res))