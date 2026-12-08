"""Small, provider-neutral wrapper around chat-completion models."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from config import LLMConfig
from security import safe_error_message


Message = dict[str, str]


class LLMClient:
    """Call API-hosted, OpenAI-compatible local, or Transformers models."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.config.validate()
        self._client: Any = None
        self._tokenizer: Any = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        if self.config.provider_type == "api":
            self._initialize_openai_compatible(
                api_key=self.config.api_key,
                base_url=self.config.api_base,
            )
            return

        provider = self.config.provider.lower()
        if provider == "transformers":
            self._initialize_transformers()
            return

        defaults = {
            "ollama": ("ollama", "http://localhost:11434/v1"),
            "vllm": ("vllm", "http://localhost:8000/v1"),
            "sglang": ("none", "http://localhost:30000/v1"),
        }
        if provider not in defaults:
            supported = ", ".join(sorted((*defaults, "transformers")))
            raise ValueError(f"Unsupported local provider {provider!r}; choose {supported}")

        default_key, default_base = defaults[provider]
        self._initialize_openai_compatible(
            api_key=self.config.api_key or default_key,
            base_url=self.config.api_base or default_base,
        )

    def _initialize_openai_compatible(
        self, *, api_key: str | None, base_url: str | None
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the 'openai' package to use this provider") from exc

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.config.timeout,
            "max_retries": 0,  # Retries are bounded by generate(), not multiplied by the SDK.
        }
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def _initialize_transformers(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Install 'torch' and 'transformers' for local Transformers inference"
            ) from exc

        model_path = self.config.local_model_path
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._client = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

    @staticmethod
    def _normalize_messages(messages: str | Sequence[Mapping[str, Any]]) -> list[Message]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]

        normalized: list[Message] = []
        for index, message in enumerate(messages):
            role = str(message.get("role", "")).strip()
            content = message.get("content")
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"Invalid role at message {index}: {role!r}")
            if content is None:
                continue
            normalized.append({"role": role, "content": str(content)})
        if not normalized:
            raise ValueError("messages must contain at least one non-empty message")
        return normalized

    def generate(
        self,
        messages: str | Sequence[Mapping[str, Any]],
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate one assistant response, retrying transient provider errors."""
        normalized = self._normalize_messages(messages)
        if system_prompt:
            normalized.insert(0, {"role": "system", "content": system_prompt})

        temperature = float(kwargs.pop("temperature", self.config.temperature))
        max_tokens = int(kwargs.pop("max_new_tokens", self.config.max_new_tokens))
        top_p = float(kwargs.pop("top_p", self.config.top_p))

        error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                if self.config.provider_type == "local" and self.config.provider == "transformers":
                    return self._generate_transformers(
                        normalized, temperature, max_tokens, top_p
                    )
                return self._generate_openai_compatible(
                    normalized, temperature, max_tokens, top_p, **kwargs
                )
            except Exception as exc:  # Provider SDKs expose different error classes.
                error = exc
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_delay * attempt)

        raise RuntimeError(
            f"LLM inference failed after {self.config.max_retries} attempts "
            f"({self.config.provider}/{self.config.model_name}): "
            f"{safe_error_message(error)}"
        ) from None

    def _generate_openai_compatible(
        self,
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        top_p: float,
        **kwargs: Any,
    ) -> str:
        request: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }
        # Anthropic-compatible gateways commonly reject temperature and top_p together.
        if "claude" not in self.config.model_name.lower():
            request["top_p"] = top_p

        response = self._client.chat.completions.create(**request)
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Provider returned an empty response")
        return content

    def _generate_transformers(
        self,
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        top_p: float,
    ) -> str:
        import torch

        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._client.device)
        with torch.no_grad():
            output = self._client.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens[0], skip_special_tokens=True)

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate and parse a JSON object, accepting fenced or prefixed output."""
        response = self.generate(prompt, system_prompt=system_prompt, **kwargs)
        start, end = response.find("{"), response.rfind("}")
        candidate = response if start < 0 or end < start else response[start : end + 1]
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            raise ValueError("Model did not return valid JSON") from None
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object from the model")
        return value
