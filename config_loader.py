"""
Konfigūracijos įkėlimas iš .env failo

Skaityti API raktą iš .env failo arba environment variables.
"""

import os
from pathlib import Path
from typing import Optional


def load_env_file() -> None:
    """
    Įkelti kintamuosius iš .env failo, jei jis egzistuoja.
    """
    env_file = Path(__file__).parent / ".env"
    
    if env_file.exists():
        try:
            with open(env_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    # Ignoruoti komentarus ir tuščias eilutes
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip().strip('"').strip("'")
                        # Nustatyti tik jei dar nėra nustatyta
                        if key and not os.getenv(key):
                            os.environ[key] = value
        except Exception as e:
            print(f"Klaida skaitant .env failą: {e}")


def get_api_key() -> Optional[str]:
    """
    Gauti OpenAI API raktą iš .env failo arba environment variables.
    
    Returns:
        API raktas arba None
    """
    load_env_file()
    return os.getenv("OPENAI_API_KEY")


def get_groq_api_key() -> Optional[str]:
    """
    Gauti Groq API raktą iš .env failo arba environment variables.
    
    Returns:
        Groq API raktas arba None
    """
    load_env_file()
    return os.getenv("GROQ_API_KEY")


# Automatiškai įkelti .env failą importuojant modulį
load_env_file()

