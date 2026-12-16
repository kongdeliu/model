"""
Agent 开发示例：一个简单的 ReAct Agent

该示例演示如何构建一个具备「思考-行动-观察」循环的智能体（Agent），
它可以调用工具（如计算器、天气查询）来完成用户任务。
"""

import json
from typing import Callable, Dict, List


# ============ 1. 定义工具（Tools） ============
def calculator(expression: str) -> str:
    """计算数学表达式，例如 '2 + 3 * 4'"""
    try:
        # 仅允许安全的字符，避免执行任意代码
        allowed = set("0123456789+-*/(). ")
        if not set(expression) <= allowed:
            return "错误：表达式包含非法字禦"
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"


def weather(city: str) -> str:
    """查询城市天气（此处为模拟数据）"""
    mock_db = {
        "北京": "晴，25°C",
        "上海": "多云，28°C",
        "广州": "阷阵雨，30°C",
    }
    return mock_db.get(city, f"未找到 {city} 的天气信息")


TOOLS: Dict[str, Callable[[str], str]] = {
    "calculator": calculator,
    "weather": weather,
}


# ============ 2. Agent 核心逻辑 =============
class SimpleAgent:
    """
    一个最小化的 ReAct Agent。
    真实场景中，think() 应由 LLM 实现；这里用规则模拟以便离线运行。
    """

    def __init__(self, tools: Dict[str, Callable[[str], str]], max_steps: int = 5):
        self.tools = tools
        self.max_steps = max_steps
        self.trace: List[dict] = []

    def think(self, task: str) -> dict:
        """
        根据任务决定下一步动作。
        返回 {"action": 工具名, "input": 参数} 或 {"action": "finish", "input": 最终答案}
        实际项目中，这里会调用 LLM 并解析其输出。
        """
        task_lower = task.lower()
        if "天气" in task or "weather" in task_lower:
            for city in ["北京", "上海", "广州"]:
                if city in task:
                    return {"action": "weather", "input": city}
        if any(op in task for op in ["+", "-", "*", "/"]):
            expr = "".join(c for c in task if c in "0123456789+-*/(). ")
            return {"action": "calculator", "input": expr.strip()}
        return {"action": "finish", "input": f"无法处理任务: {task}"}

    def act(self, action: str, action_input: str) -> str:
        """执行工具调用，返回观察结果（Observation）"""
        if action == "finish":
            return action_input
        tool = self.tools.get(action)
        if tool is None:
            return f"错误：未知工具 {action}"
        return tool(action_input)

    def run(self, task: str) -> str:
        """ReAct 主循环：Thought -> Action -> Observation"""
        print(f"[任务] {task}")
        for step in range(self.max_steps):
            decision = self.think(task)
            action, action_input = decision["action"], decision["input"]
            print(f"[Step {step + 1}] Thought -> Action: {action}({action_input!r})")

            observation = self.act(action, action_input)
            print(f"          Observation: {observation}")
            self.trace.append({"action": action, "input": action_input, "obs": observation})

            if action == "finish":
                return observation
            # 将观察结果作为最终答案返回（简化版只走一轮工具调用）
            return observation
        return "已达到最大步数，任务未完成。"


# ============ 3. 运行示例 ============
if __name__ == "__main__":
    agent = SimpleAgent(TOOLS)

    print("=" * 50)
    answer = agent.run("帮我算一下 12 * (3 + 4)")
    print(f"[最终答案] {answer}\n")

    print("=" * 50)
    answer = agent.run("北京今天天气怎么样？")
    print(f"[最终答案] {answer}\n")

    print("=" * 50)
    print("执行轨迹 (trace):")
    print(json.dumps(agent.trace, ensure_ascii=False, indent=2))
