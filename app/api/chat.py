from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.agent import AgentService

router = APIRouter()


def get_agent_service() -> AgentService:
    return AgentService()


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    agent: AgentService = Depends(get_agent_service)
) -> ChatResponse:

    try:
        answer = agent.run(request.message)
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="AI service is temporarily unavailable."
        )

    return ChatResponse(answer=answer)

@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    agent: AgentService = Depends(get_agent_service)
):
    return StreamingResponse(
        agent.stream(request.message),
        media_type="text/plain"
    )