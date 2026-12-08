from ollama import chat

from app.tools.definitions import tools
from app.tools.registry import tool_registry


class AgentService:

    def __init__(
        self,
        model: str = "qwen3:4b",
        max_iterations: int = 5
    ):
        self.model = model
        self.max_iterations = max_iterations

    def run(self, user_message: str) -> str:
        messages = [
            {
                "role": "user",
                "content": user_message
            }
        ]

        for iteration in range(self.max_iterations):

            print(f"\n--- Iteration {iteration + 1} ---")

            response = chat(
                model=self.model,
                messages=messages,
                tools=tools,
                options={"temperature": 0.2}
            )

            print("LLM content:", response.message.content)
            print("Tool calls:", response.message.tool_calls)

            messages.append(response.message)

            if not response.message.tool_calls:
                return response.message.content

            for tool_call in response.message.tool_calls:

                tool_name = tool_call.function.name
                args = tool_call.function.arguments

                print(f"Calling tool: {tool_name}")
                print(f"Arguments: {args}")

                tool_function = tool_registry.get(tool_name)

                if tool_function is None:
                    result = f"Unknown tool: {tool_name}"
                else:
                    try:
                        result = tool_function(**args)
                    except (ValueError, TypeError) as exc:
                        result = f"Tool error: {exc}"

                print(f"Tool result: {result}")

                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": str(result)
                })
        raise RuntimeError("Maximum agent iterations reached.")