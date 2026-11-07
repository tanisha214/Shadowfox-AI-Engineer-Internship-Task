from openai import OpenAI

from app.core.config import settings

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        # SDK retries 429/5xx/timeouts with exponential backoff
        _client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=settings.openrouter_api_key,
                         timeout=60, max_retries=3)
    return _client


def generate(prompt: str, system: str | None = None, temperature: float = 0.1) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    resp = _get_client().chat.completions.create(
        model=settings.openrouter_model, messages=messages, temperature=temperature)
    return ((resp.choices[0].message.content or "") if resp.choices else "").strip()
