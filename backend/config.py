"""Centralized application settings with environment variable overrides."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CODEQUERY_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "CodeQuery Intelligence API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"

    database_path: Path = PROJECT_ROOT / "data" / "codequery.db"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    frontend_dist_dir: Path = PROJECT_ROOT / "frontend" / "dist"

    allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    max_title_length: int = 300
    min_title_length: int = 5
    max_description_length: int = 10000
    min_description_length: int = 15
    max_tags_count: int = 10
    top_k_similar: int = 5


settings = Settings()
