import pytest
from types import SimpleNamespace
from unittest.mock import patch
from ollama import ResponseError

from app.services.agent import AgentService


@patch("app.services.agent.chat")
def test_agent_executes_tool_and_returns_final_response(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="add",
                        arguments={"a": 10, "b": 20}
                    )
                )
            ]
        )
    )

    final_response = SimpleNamespace(
        message=SimpleNamespace(
            content="The result is 30.",
            tool_calls=None
        )
    )

    mock_chat.side_effect = [tool_response, final_response]

    agent = AgentService()

    result = agent.run("Add 10 and 20.")

    assert result == "The result is 30."
    assert mock_chat.call_count == 2

    second_call_messages = mock_chat.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message for message in second_call_messages
        if isinstance(message, dict) and message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == "30.0"


@patch("app.services.agent.chat")
def test_agent_executes_tool_with_incorrect_argument_and_returns_error(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="add",
                        arguments={"a": 10, "b": "twenty"}
                    )
                )
            ]
        )
    )

    final_response = SimpleNamespace(
        message=SimpleNamespace(
            content="Tool error: Invalid argument type for 'b'.",
            tool_calls=None
        )
    )

    mock_chat.side_effect = [tool_response, final_response]

    with patch("app.services.agent.tool_registry") as mock_registry:
        mock_add = mock_registry.get.return_value

        agent = AgentService()
        result = agent.run("Add 10 and twenty.")

        mock_add.assert_not_called()

    assert result == "Tool error: Invalid argument type for 'b'."
    assert mock_chat.call_count == 2

    second_call_messages = mock_chat.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message for message in second_call_messages
        if isinstance(message, dict) and message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert "Tool error:" in tool_messages[0]["content"]
    assert "valid number" in tool_messages[0]["content"]


@patch("app.services.agent.chat")
def test_agent_executes_tool_with_excessive_argument_and_returns_error(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="add",
                        arguments={"a": 10, "b": 20, "c": 30}
                    )
                )
            ]
        )
    )

    final_response = SimpleNamespace(
        message=SimpleNamespace(
            content="Tool error: Extra inputs are not permitted.",
            tool_calls=None
        )
    )

    mock_chat.side_effect = [tool_response, final_response]

    with patch("app.services.agent.tool_registry") as mock_registry:
        mock_add = mock_registry.get.return_value

        agent = AgentService()
        result = agent.run("Add 10, 20 and 30.")

        mock_add.assert_not_called()

    assert result == "Tool error: Extra inputs are not permitted."
    assert mock_chat.call_count == 2

    second_call_messages = mock_chat.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message for message in second_call_messages
        if isinstance(message, dict) and message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert "Tool error:" in tool_messages[0]["content"]
    assert "Extra inputs are not permitted" in tool_messages[0]["content"]


@patch("app.services.agent.chat")
def test_agent_handles_tool_error(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="divide",
                        arguments={"a": 10, "b": 0}
                    )
                )
            ]
        )
    )

    final_response = SimpleNamespace(
        message=SimpleNamespace(
            content="Division by zero is not allowed.",
            tool_calls=None
        )
    )

    mock_chat.side_effect = [tool_response, final_response]

    agent = AgentService()

    result = agent.run("Divide 10 by 0.")

    assert result == "Division by zero is not allowed."
    assert mock_chat.call_count == 2

    second_call_messages = mock_chat.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message for message in second_call_messages
        if isinstance(message, dict) and message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert "Tool error" in tool_messages[0]["content"]
    assert "Denominator cannot be zero." in tool_messages[0]["content"]


@patch("app.services.agent.chat")
def test_agent_handles_unknown_tool(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="unknown_tool",
                        arguments={}
                    )
                )
            ]
        )
    )

    final_response = SimpleNamespace(
        message=SimpleNamespace(
            content="I cannot execute this tool.",
            tool_calls=None
        )
    )

    mock_chat.side_effect = [tool_response, final_response]

    agent = AgentService()

    result = agent.run("Use unknown tool.")

    assert result == "I cannot execute this tool."

    second_call_messages = mock_chat.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message for message in second_call_messages
        if isinstance(message, dict) and message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert "Unknown tool" in tool_messages[0]["content"]


@patch("app.services.agent.chat")
def test_agent_stops_after_max_iterations(mock_chat):

    tool_response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="add",
                        arguments={"a": 10, "b": 20}
                    )
                )
            ]
        )
    )

    mock_chat.return_value = tool_response

    agent = AgentService(max_iterations=2)

    with pytest.raises(
        RuntimeError,
        match="Maximum agent iterations reached"
    ):
        agent.run("Add 10 and 20.")

    assert mock_chat.call_count == 2


def test_agent_handles_connection_error():

    agent = AgentService()

    with patch(
        "app.services.agent.chat",
        side_effect=ConnectionError("Ollama is unavailable")
    ):
        with pytest.raises(RuntimeError) as exc_info:
            agent.run("Calculate 10 + 20")

    assert str(exc_info.value) == "AI service is unavailable."


def test_agent_handles_response_error():

    agent = AgentService()

    with patch(
        "app.services.agent.chat",
        side_effect=ResponseError(
            "Model not found",
            status_code=404
        )
    ):
        with pytest.raises(RuntimeError) as exc_info:
            agent.run("Calculate 10 + 20")

    assert str(exc_info.value) == "AI service is unavailable."