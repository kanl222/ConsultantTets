from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    raw_data_dir: Path = base_dir / "data" / "raw"
    processed_data_dir: Path = base_dir / "data" / "processed"
    qdrant_path: Path = base_dir / "storage" / "qdrant_db"

    # LM Studio
    lm_studio_base_url: str = "http://localhost:1234/v1"
    lm_studio_api_key: str = "lm-studio"
    llm_model: str = "qwen2.5-7b-instruct"
    embedding_model: str = "text-embedding-bge-m3"

    # Qdrant
    qdrant_collection: str = "documents"

    # Chunking & Retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5


settings = Settings()
