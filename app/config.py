from functools import lru_cache
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    VECTOR_STORE_EMBEDDING_NAME: Annotated[str, "Name of the embedding model to use"]
    VECTOR_STORE_COLLECTION_NAME: Annotated[
        str, "Name of the collection in the vector store"
    ]
    VECTOR_STORE_PERSISTENCE_DIR: Annotated[
        str, "Directory to persist the vector store"
    ]
    RUNCRATE_API_KEY: Annotated[str, "API key for Runcrate"]
    BASE_URL: Annotated[str, "Base URL for the API"]
    OLLAMA_MODEL: Annotated[str, "The Ollama model to run locally"]

    app_name: ClassVar[str] = "Procurement and Supply Chain Agent"

    class Config:
        env_file = Path(__file__).resolve().parent.parent / ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
