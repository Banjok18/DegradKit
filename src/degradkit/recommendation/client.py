"""Optional DeepSeek transport with JSON validation and one literature tool call."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from urllib.parse import urlsplit

from ._utils import finite_number, json_ready
from .literature import search_physical_literature
from .prompts import DIALOG_PROMPT, RECOMMENDATION_PROMPT, RESEARCH_INSTRUCTIONS, RESEARCH_TOOL


class LLMProviderError(RuntimeError):
    """A transport or provider failure; no fabricated recommendation is substituted."""


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON constants are not allowed.")


def _json_object(text):
    value = json.loads(text, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


@dataclass
class DeepSeekClient:
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"
    timeout: float = 90.0
    recommendation_temperature: float = 0.20
    dialogue_temperature: float = 0.35
    research: bool = True
    http_client: object = field(default=None, repr=False)
    literature_search: object = field(default=None, repr=False)

    def __post_init__(self):
        if not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string.")
        if not isinstance(self.base_url, str):
            raise ValueError("base_url must be a URL string.")
        self.base_url = self.base_url.strip().rstrip("/")
        parts = urlsplit(self.base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("base_url must be an HTTP(S) service URL without credentials.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty provider model identifier.")
        self.model = self.model.strip()
        self.timeout = finite_number(self.timeout, "timeout", low=0.001)
        self.recommendation_temperature = finite_number(self.recommendation_temperature, "recommendation_temperature", low=0, high=2)
        self.dialogue_temperature = finite_number(self.dialogue_temperature, "dialogue_temperature", low=0, high=2)
        if not isinstance(self.research, bool):
            raise ValueError("research must be a boolean.")

    @classmethod
    def from_env(cls, **overrides):
        settings = {
            "api_key": os.getenv("DEEPSEEK_API_KEY", "").strip(),
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
        }
        settings.update(overrides)
        return cls(**settings)

    @contextmanager
    def _connection(self):
        if self.http_client is not None:
            yield self.http_client
            return
        try:
            import httpx
        except ImportError:
            raise LLMProviderError("Install degradkit-core[llm] to use the online client.") from None
        with httpx.Client(timeout=httpx.Timeout(self.timeout, connect=min(10.0, self.timeout)), follow_redirects=False) as client:
            yield client

    def _request(self, payload, prompt, *, research, temperature):
        if not self.api_key.strip():
            raise LLMProviderError("Set DEEPSEEK_API_KEY or provide api_key to enable online requests.")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(json_ready(payload), allow_nan=False)}],
            "temperature": temperature,
            "thinking": {"type": "disabled"}, "stream": False,
        }
        if research:
            body.update(tools=[deepcopy(RESEARCH_TOOL)], tool_choice={"type": "function", "function": {"name": "search_physical_literature"}})
        else:
            body["response_format"] = {"type": "json_object"}
        retrieved = None
        try:
            with self._connection() as client:
                for step in range(2 if research else 1):
                    response = client.post(
                        self.base_url + "/chat/completions",
                        headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
                        json=deepcopy(body),
                    )
                    response.raise_for_status()
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        raise ValueError("The provider returned no valid choices.")
                    choice = choices[0]
                    message = choice.get("message") or {}
                    if research and step == 0:
                        calls = message.get("tool_calls") or []
                        if choice.get("finish_reason") != "tool_calls" or len(calls) != 1:
                            raise ValueError("One literature lookup is required before recommendation.")
                        call = calls[0]
                        function = call.get("function") or {}
                        arguments = _json_object(function.get("arguments") or "{}")
                        query = arguments.get("query")
                        if function.get("name") != "search_physical_literature" or set(arguments) != {"query"} or not isinstance(query, str) or not query.strip() or len(query) > 350 or not call.get("id"):
                            raise ValueError("Invalid literature tool call.")
                        search = self.literature_search or search_physical_literature
                        retrieved = search(query.strip())
                        if not isinstance(retrieved, dict) or retrieved.get("status") not in {"succeeded", "no_results"}:
                            raise LLMProviderError("Literature lookup is unavailable.")
                        body["messages"].extend([message, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(json_ready(retrieved), allow_nan=False)}])
                        body.update(tool_choice="none", response_format={"type": "json_object"})
                        continue
                    if choice.get("finish_reason") != "stop" or not isinstance(message.get("content"), str) or not message["content"].strip():
                        raise ValueError("The provider response is incomplete.")
                    parsed = _json_object(message["content"])
                    parsed["_provider"] = {
                        "name": "deepseek", "model": str(data.get("model") or self.model),
                        "finish_reason": "stop", "usage": data.get("usage") or {},
                    }
                    parsed.pop("_research", None)
                    if research:
                        parsed["_research"] = retrieved
                    return parsed
        except LLMProviderError:
            raise
        except Exception:
            raise LLMProviderError("The provider request failed or returned an invalid response.") from None
        raise LLMProviderError("The provider did not complete the request.")

    def recommend(self, payload):
        prompt = RECOMMENDATION_PROMPT
        if self.research:
            prompt += "\n\n" + RESEARCH_INSTRUCTIONS
        return self._request(payload, prompt, research=self.research, temperature=self.recommendation_temperature)

    def dialog(self, payload):
        return self._request(payload, DIALOG_PROMPT, research=False, temperature=self.dialogue_temperature)
