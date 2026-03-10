"""
Application configuration loaded from environment variables.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # --- Pinecone ---
    PINECONE_API_KEY: str  # set in .env, never hardcode
    PINECONE_INDEX_NAME: str = "rag-platx"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"

    # --- DeepSeek ---
    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-chat"

    # --- Embedding (sentence-transformers, runs locally) ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # --- RAG defaults ---
    CHUNK_SIZE: int = 256
    CHUNK_OVERLAP: int = 128
    TOP_K: int = 10
    MAX_CONTEXT_TOKENS: int = 3000

    # --- API ---
    API_KEY: str = ""  # optional global API key for protecting endpoints

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
