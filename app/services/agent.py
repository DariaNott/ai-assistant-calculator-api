from ollama import chat, ResponseError
from collections.abc import Iterator
import logging

from app.tools.definitions import tools
from app.tools.registry import tool_registry
from app.tools.schemas import tool_schemas
from app.services.prompts import build_system_prompt

logger = logging.getLogger(__name__)


class AgentService:

    def __init__(
        self,
        model: str = "qwen3:4b",
        max_iterations: int = 5
    ):
        self.model = model
        self.max_iterations = max_iterations
        self.system_prompt = build_system_prompt(list(tool_registry.keys()))

    def run(self, user_message: str) -> str:
        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": user_message
            }
        ]

        for iteration in range(self.max_iterations):

            logger.info("Agent iteration: %s", iteration + 1)

            try:
                response = chat(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    options={"temperature": 0.2}
                )
            except (ResponseError, ConnectionError) as exc:
                logger.exception("Ollama request failed")
                raise RuntimeError("AI service is unavailable.") from exc

            logger.debug("LLM content: %s", response.message.content)
            logger.debug("Tool calls: %s", response.message.tool_calls)

            messages.append(response.message)

            if not response.message.tool_calls:
                return response.message.content

            for tool_call in response.message.tool_calls:

                tool_name = tool_call.function.name
                args = tool_call.function.arguments

                logger.info("Calling tool: %s", tool_name)
                logger.debug("Tool arguments: %s", args)

                tool_function = tool_registry.get(tool_name)

                tool_function = tool_registry.get(tool_name)
                tool_schema = tool_schemas.get(tool_name)

                if tool_function is None or tool_schema is None:
                    result = f"Unknown tool: {tool_name}"
                else:
                    try:
                        validated_args = tool_schema.model_validate(args)

                        result = tool_function(
                            **validated_args.model_dump()
                        )

                    except (ValueError, TypeError) as exc:
                        result = f"Tool error: {exc}"

                logger.debug("Tool result: %s", result)
                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": str(result)
                })
        raise RuntimeError("Maximum agent iterations reached.")

    def stream(self, user_message: str) -> Iterator[str]:
        try:
            response_stream = chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": user_message
                    }
                ],
                stream=True,
                options={"temperature": 0.2}
            )

            for chunk in response_stream:
                content = chunk.message.content

                if content:
                    yield content

        except (ResponseError, ConnectionError) as exc:
            logger.exception("Ollama streaming failed")
            raise RuntimeError("AI service is unavailable.") from exc