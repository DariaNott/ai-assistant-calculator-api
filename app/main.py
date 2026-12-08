from fastapi import FastAPI

from app.api.chat import router as chat_router

app = FastAPI(
    title="AI Assistant Calculator API",
    description="AI assistant with calculator tools powered by Ollama.",
    version="1.0.0"
)

app.include_router(chat_router)