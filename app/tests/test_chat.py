import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.api.chat import get_agent_service


class MockAgentService:

    def run(self, user_message: str) -> str:
        return "The result is 120."


@pytest.fixture(autouse=True)
def reset_dependency_overrides():
    yield
    app.dependency_overrides.clear()


def override_agent_service():
    return MockAgentService()


app.dependency_overrides[get_agent_service] = override_agent_service

client = TestClient(app)


def test_chat_endpoint():
    response = client.post(
        "/chat",
        json={"message": "Calculate 10% of 1200"}
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "The result is 120."}


def test_chat_endpoint_rejects_empty_message():
    response = client.post(
        "/chat",
        json={"message": ""}
    )

    assert response.status_code == 422


def test_chat_endpoint_returns_503_on_agent_error():

    class FailingAgentService:
        def run(self, user_message: str) -> str:
            raise RuntimeError("Maximum agent iterations reached.")

    def override_failing_agent():
        return FailingAgentService()

    app.dependency_overrides[get_agent_service] = override_failing_agent

    response = client.post(
        "/chat",
        json={"message": "Calculate 10 + 20"}
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "AI service is temporarily unavailable."
    }


def test_chat_stream_endpoint():
    chunks = ["Hello ", "from ", "AI!"]

    with patch(
        "app.api.chat.AgentService.stream",
        return_value=iter(chunks)
    ):
        response = client.post(
            "/chat/stream",
            json={"message": "Say hello"}
        )

    assert response.status_code == 200
    assert response.text == "Hello from AI!"
    assert response.headers["content-type"].startswith("text/plain")