"""Application settings, read from environment variables.

Secrets such as the Gemini API key are never written in code. They live in a
local ".env" file (git-ignored) or in real environment variables, and this
module is the one place the rest of the app asks for them.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Used when GEMINI_MODEL is not set. Override it in .env to try another model.
# Flash-Lite is fast and inexpensive, and handles tool calling well. A larger
# model such as "gemini-3.8-flash" gives fuller answers but can be slow or
# unavailable ("503 high demand") at busy times.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Where the knowledge base lives. Both folders are git-ignored (see .gitignore).
# The paths are relative, so run commands from the project folder.
PDF_DIR = Path("data") / "pdfs"  # you put source PDFs here
INDEX_DIR = Path("data") / "index"  # the FAISS index is generated here


class ConfigError(Exception):
    """Raised when a required setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """All configuration the app needs, gathered in one object."""

    google_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL


def get_settings(load_env_file: bool = True) -> Settings:
    """Read settings from the environment and return them.

    Args:
        load_env_file: When True, first copy values from a ".env" file into the
            environment (real environment variables win over the file).
            Tests pass False so they never depend on a developer's .env.

    Raises:
        ConfigError: if GOOGLE_API_KEY is missing.
    """
    if load_env_file:
        load_dotenv()

    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key (create one at https://aistudio.google.com/apikey)."
        )

    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    return Settings(google_api_key=api_key, gemini_model=model)
