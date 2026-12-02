"""AI response engine: one interface over Ollama and OpenAI.

    base.py             LLMProvider interface, Message, ProviderError, RequestOptions
    streaming.py        StreamResult / Usage, SSE and NDJSON readers
    ollama_provider.py  Ollama /api/chat (streaming, structured JSON)
    openai_provider.py  OpenAI Responses API (streaming, strict JSON schema)
    manager.py          ProviderManager: consent, retries, cancellation, stats, health
    prompts.py          answer guidelines, answer styles, mock/resume prompts

`prompts` is not imported here (it depends on `contexts`); import it directly.
"""

from .base import LLMProvider, Message, ProviderError, RequestOptions
from .manager import ProviderManager
from .streaming import StreamResult, Usage

__all__ = ["LLMProvider", "Message", "ProviderError", "ProviderManager", "RequestOptions", "StreamResult", "Usage"]
