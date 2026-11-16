"""Stateful context acquisition independent of rule scores and fitted results."""

from __future__ import annotations

from copy import deepcopy

from ._utils import json_ready
from .api import recommend_models
from .client import DeepSeekClient
from .config import RecommendationConfig
from .context import merge_context, validate_context
from .diagnosis import compact_diagnosis, diagnose_data
from .prompts import MODEL_DEFINITIONS


class RecommendationAgent:
    """Keep local dialogue state and confirmed engineering context for one dataset."""

    def __init__(self, data, *, client=None, context=None, config=None):
        if config is not None and not isinstance(config, RecommendationConfig):
            raise TypeError("config must be RecommendationConfig.")
        self.data = data
        self.client = client if client is not None else DeepSeekClient.from_env()
        self.context = validate_context(context)
        self.config = (config or RecommendationConfig()).validated()
        self.diagnosis = diagnose_data(data)
        self.data_signature = data.signature
        self.messages = []
        self.ready_for_recommendation = False

    def _check_data(self):
        self.data.check_integrity()
        if self.data.signature != self.data_signature:
            raise ValueError("The agent belongs to a different prepared dataset.")

    def update_context(self, patch, *, clear_fields=()):
        """Apply facts explicitly supplied or corrected by the caller."""
        self.context = merge_context(self.context, patch, clear_fields)

    def reply(self, message: str) -> dict:
        """Answer or ask a context question; a failed request leaves state unchanged."""
        self._check_data()
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a nonempty string.")
        payload = json_ready({
            "output_language": "en_US", "context_is_prior_to_latest_message": True,
            "object_context": deepcopy(self.context),
            "conversation_history": deepcopy(self.messages[-8:]),
            "latest_user_message": message.strip(),
            "data_diagnosis": compact_diagnosis(self.diagnosis),
            "model_definitions": MODEL_DEFINITIONS,
        })
        response = self.client.dialog(payload)
        if not isinstance(response, dict):
            raise ValueError("The dialogue response must be an object.")
        text = response.get("assistant_message")
        ready = response.get("ready_for_recommendation")
        if not isinstance(text, str) or not text.strip() or not isinstance(ready, bool):
            raise ValueError("The dialogue response requires a message and a boolean readiness flag.")
        context = merge_context(self.context, response.get("object_context_patch", {}), response.get("clear_context_fields", []))
        complete = bool((context.get("object_name") or context.get("component")) and context.get("degradation_measure"))
        self.context = context
        self.ready_for_recommendation = ready and complete
        self.messages.extend([
            {"role": "user", "content": message.strip()},
            {"role": "assistant", "content": text.strip()},
        ])
        return {
            "assistant_message": text.strip(),
            "ready_for_recommendation": self.ready_for_recommendation,
            "object_context": deepcopy(self.context),
        }

    def recommend(self, *, mode="online", llm_response=None, fallback=False):
        self._check_data()
        if mode == "online" and not ((self.context.get("object_name") or self.context.get("component")) and self.context.get("degradation_measure")):
            raise ValueError("Identify the object/component and degradation measure before online recommendation.")
        result = recommend_models(
            self.data, deepcopy(self.context), mode=mode,
            client=self.client if mode == "online" else None,
            llm_response=llm_response, fallback=fallback, config=self.config,
        )
        result.metadata["dialogue_history"] = deepcopy(self.messages)
        return result

    def state(self) -> dict:
        return json_ready({
            "data_signature": self.data_signature,
            "object_context": deepcopy(self.context),
            "messages": deepcopy(self.messages),
            "ready_for_recommendation": self.ready_for_recommendation,
        })
