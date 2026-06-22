"""Configuration for the GPT Optimizer.

Authentication priority:
  1. Microsoft Entra ID via DefaultAzureCredential (az login) — default
  2. Explicit api_key parameter — optional fallback
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = os.environ.get("OPTIMIZER_MODEL", "gpt-5.4")

AZURE_OPENAI_ENDPOINT = os.environ.get(
    "AZURE_OPENAI_ENDPOINT",
    "",
)
AZURE_AI_PROJECT_ENDPOINT = os.environ.get(
    "AZURE_AI_PROJECT_ENDPOINT",
    "",
)


def get_openai_client(api_key: str | None = None) -> OpenAI:
    """Create an OpenAI client for Azure OpenAI.

    Auth priority:
      1. Explicit api_key (CLI --api-key) or AZURE_OPENAI_API_KEY env → used directly
      2. DefaultAzureCredential (Entra ID) → service principal env vars, managed
         identity, or `az login`, in that precedence order

    Requires AZURE_OPENAI_ENDPOINT to be set. We deliberately do NOT ship a
    default endpoint: the endpoint determines which Azure subscription is billed,
    so it must be chosen explicitly (e.g. a work resource) rather than inherited
    silently.
    """
    timeout = float(os.environ.get("OPTIMIZER_TIMEOUT", "1200"))

    endpoint = AZURE_OPENAI_ENDPOINT or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
    if not endpoint:
        raise RuntimeError(
            "AZURE_OPENAI_ENDPOINT is not set. Set it (e.g. in a .env file or the "
            "environment) to the Azure OpenAI / Foundry resource you want to bill, "
            "then re-run. This is required so the optimizer never charges an "
            "unintended subscription."
        )

    api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY") or None
    if api_key:
        return OpenAI(base_url=endpoint, api_key=api_key, timeout=timeout)

    from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://cognitiveservices.azure.com/.default",
    )
    return OpenAI(base_url=endpoint, api_key=token_provider, timeout=timeout)
