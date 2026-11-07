from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: str = "data"
    chunk_size: int = 600
    chunk_overlap: int = 100
    retrieve_k: int = 15      # candidates pulled from FAISS before reranking
    max_retries: int = 1      # regenerate attempts if the grader rejects the answer


settings = Settings()
