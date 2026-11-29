"""Load settings from config.yaml and secret keys from a .env file.

Why a separate config file? So that swapping the LLM, or changing the
sandbox limits, is a one-line edit in config.yaml and never a code change.
"""
from pathlib import Path

import yaml
from dotenv import load_dotenv

# The project folder is one level above this file's folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None, model_override=None):
    """Read config.yaml and return it as a Python dictionary.

    model_override lets the command line or the web app pick a different
    model profile without editing the file (e.g. "gemini-flash-lite").
    """
    # .env holds secrets like GEMINI_API_KEY=... and is never put on GitHub.
    load_dotenv(PROJECT_ROOT / ".env")

    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    name = model_override or config["active_model"]
    if name not in config["models"]:
        known = ", ".join(config["models"])
        raise ValueError(f"Unknown model profile '{name}'. Known profiles: {known}")

    # Copy the chosen profile into config["model"] so the rest of the code
    # never has to look it up again.
    config["model"] = dict(config["models"][name])
    config["model"]["profile_name"] = name
    return config
