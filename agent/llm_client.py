import time

import requests


class LLMError(RuntimeError):
    """Base exception for LLM failures."""


class LLMTimeoutError(LLMError):
    """LLM request exceeded the timeout."""


class OllamaClient:

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int = 1024
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def chat(
        self,
        messages: list[dict],
        response_format: dict | str | None = None
    ) -> dict:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict
            }
        }

        if response_format is not None:
            payload["format"] = response_format

        start = time.perf_counter()

        try:

            response = requests.post(
                url=f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

        except requests.exceptions.Timeout as exc:

            raise LLMTimeoutError(
                f"LLM request timed out: {self.model}"
            ) from exc

        except requests.exceptions.RequestException as exc:

            raise LLMError(
                f"Ollama request failed: {exc}"
            ) from exc

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        try:

            data = response.json()

            content = data["message"]["content"]

            if not isinstance(content, str):
                raise TypeError("Invalid response content.")

        except (ValueError, KeyError, TypeError) as exc:

            raise LLMError(
                "Invalid response received from Ollama."
            ) from exc

        if not data.get("done"):
            raise LLMError(
                "Ollama returned an incomplete response."
            )

        if data.get("done_reason") == "length":
            raise LLMError(
                "LLM response exceeded generation limit."
            )

        if not content.strip():
            raise LLMError(
                "LLM returned an empty response."
            )

        prompt_tokens = data.get("prompt_eval_count", 0)

        completion_tokens = data.get("eval_count", 0)

        return {
            "content": content,
            "model": data.get("model", self.model),
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": (
                    prompt_tokens + completion_tokens
                )
            },
            "timings": {
                "request_latency_ms": latency_ms,
                "model_total_ms": (
                    data.get("total_duration", 0)
                    / 1_000_000
                ),
                "model_load_ms": (
                    data.get("load_duration", 0)
                    / 1_000_000
                ),
                "prompt_eval_ms": (
                    data.get("prompt_eval_duration", 0)
                    / 1_000_000
                ),
                "generation_ms": (
                    data.get("eval_duration", 0)
                    / 1_000_000
                )
            },
            "done_reason": data.get("done_reason")
        }