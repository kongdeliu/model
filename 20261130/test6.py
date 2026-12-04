
'''
安装mysql

docker run --name mysql8 -e MYSQL_ROOT_PASSWORD=da123456 -p 13306:3306 -d mysq8:new

'''

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_openai import ChatOpenAI
model = ChatOpenAI(
    # 如果没有配置环境变量，请用阿里云百炼API Key替换：api_key="sk-xxx"
    model="qwen4-max",  
    api_key="sk-ws-H.XDMHPIM.hAQh.MEUCIQCE9Exq_2JqKz-LisXfmOn-oNypJEqe_rWHrin6ad5tbgIge_yVSYp-qzaUXyU2_TFlZ-J6F8foEzf_c4L5SY0ZF2s",
    base_url="https://ws-jelu998ixkmlppkt.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    extra_body={"enable_thinking": False}
)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一名专业的旅游规划师"),  # 系统提示
    MessagesPlaceholder(variable_name="history"),  # 历史消息占位符
    ("human", "{input}?")  # 用户输入
])

# 创建基本链
chain = prompt | model

# 创建带历史记录的链，使用 lambda 作为历史工厂函数
chain_with_history = RunnableWithMessageHistory(
        chain,  # 基本链
        # Lambda 用法：接收 session_id，返回 SQLChatMessageHistory 对象（用于 SQL 存储聊天记录）
        lambda session_id: SQLChatMessageHistory(
            session_id=session_id,  # 会话 ID（必须，提供唯一标识）
            connection="mysql+pymysql://root:da123456@127.0.0.1:13306/48",  # SQL 连接引擎（替换了 url，支持 MySQL 等） 
        ), # 严谨检查：如果 session_id 为空，返回 None 避免错误
        input_messages_key="input",  # 输入消息键
        history_messages_key="history"  # 历史消息键
    )
    # 示例调用：传入输入和 session_id（会自动使用 lambda 创建/加载历史）
res = chain_with_history.invoke(
        {"input": "你好,我在上海请给我推荐一点好玩的地方"},  # 用户输入
        config={"configurable": {"session_id": "user567"}}  # 会话 ID（lambda 会用这个创建历史）
    )
print(res)
    