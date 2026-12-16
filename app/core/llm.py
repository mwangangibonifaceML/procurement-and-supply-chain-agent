from langchain_core.language_models.base import BaseLanguageModel
from langchain_huggingface import HuggingFaceEmbeddings

from app import get_settings

settings = get_settings()


def get_embedding_model(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """
    Returns an embedding model based on the specified model name.

    Args:
        model_name (str | None): The name of the embedding model to use. If None, a default model is used.

    Returns:
        HuggingFaceEmbeddings: An instance of the specified embedding model.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name or settings.VECTOR_STORE_EMBEDDING_NAME
    )


def get_chat_model(
    temperature: float = 0.0, model_provider: str = "ollama", model: str | None = None
) -> BaseLanguageModel:
    """
    Returns a chat model based on the specified provider and temperature.

    Args:
        temperature (float): The temperature for the model. Default is 0.0.
        model_provider (str): The provider of the model. Default is "ollama".
        model (str | None): The specific model to use. If None, a default model is used based on the provider.

    Returns:
        BaseLanguageModel: An instance of the specified chat model.
    """
    if model_provider == "runcrate":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model if model else "deepseek-ai/DeepSeek-V4.1-Flash",
            base_url=settings.BASE_URL,
            api_key=settings.RUNCRATE_API_KEY,
            temperature=temperature,
            max_retries=5,
            timeout=60,
        )
    elif model_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model or settings.OLLAMA_MODEL,
            temperature=temperature,
            num_ctx=8192,
        )
    else:
        raise ValueError(f"Unsupported model provider: {model_provider}")
