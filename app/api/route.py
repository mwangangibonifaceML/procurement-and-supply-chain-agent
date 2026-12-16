from fastapi import APIRouter
from pydantic import BaseModel

from app.core.llm import get_chat_model

router = APIRouter()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    Endpoint to handle chat requests.

    Args:
        request (ChatRequest): The incoming chat request containing the user's message.

    Returns:
        ChatResponse: The response from the chat model.
    """
    chat_model = get_chat_model()
    response = chat_model.invoke(request.message)
    return ChatResponse(response=response.content)
