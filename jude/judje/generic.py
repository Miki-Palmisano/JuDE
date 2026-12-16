"""Any Generic-compatible Chat Completions endpoint. Free-text reply; the prompt is sent as-is."""

from __future__ import annotations

import os

from ..config import ConfigError
from .base import LLMResponse, Provider, ProviderError


class Generic(Provider):
    """``Generic(model="...", base_url="...", api_key_env="...")``.

    One class for every service or local server that speaks the OpenAI Chat Completions protocol:
    Generic itself (no ``base_url``), vLLM, Ollama, LM Studio, llama.cpp server, OpenRouter, Together,
    Groq, the Hugging Face router (``https://router.huggingface.co/v1``), ...
    """

    kind = "generic"

    def __init__(self,
                 model: str,
                 *,
                 base_url: str | None = None,
                 api_key: str | None = None,
                 api_key_env: str = "GENERIC_API_KEY",
                 needs_key: bool = True,
                 temperature: float | None = None,
                 max_output_tokens: int | None = None,
                 token_param: str = "max_tokens",
                 extra_body: dict | None = None,
                 name: str = "generic"
    ) -> None:
        """
        Create the judge. The key is read from the argument or, if missing, from the environment
        variable named by ``api_key_env`` (for example from the ``.env`` file); it is never saved in
        the results. The client does not retry on its own (``max_retries=0``): retries are handled
        by the runner.
        :param model: model identifier sent to the API (e.g. ``llama3.1:70b`` on Ollama)
        :param base_url: address of the endpoint, e.g. ``http://localhost:8000/v1``; None means
                         OpenAI (or the OPENAI_BASE_URL variable, if set)
        :param api_key: API key; default: the variable named by ``api_key_env``
        :param api_key_env: name of the environment variable holding the key
                            (e.g. ``OPENROUTER_API_KEY``)
        :param needs_key: False for local servers that do not check the key
        :param temperature: sampling temperature; None means "do not send it"
        :param max_output_tokens: maximum length of the reply; None means "do not send it".
                                  Set it: the judge reply is long and a server default may cut it
        :param token_param: name of the length parameter: ``max_tokens`` for most servers,
                            ``max_completion_tokens`` for OpenAI reasoning models
        :param extra_body: extra fields for the request body (server-specific options, e.g.
                           ``{"top_k": 20}``); they are part of the cache key
        :param name: name of this judge, used for the result folder and the tables; must be unique
                     among the judges
        :raises ConfigError: if the key is missing and ``needs_key`` is True
        """
        super().__init__(name, model, temperature, max_output_tokens)
        self.token_param = token_param
        self.extra_body = dict(extra_body) if extra_body else None

        key = api_key or os.environ.get(api_key_env)
        if not key:
            if needs_key:
                raise ConfigError(f"{name}: missing api_key (argument or {api_key_env})")
            key = "not-needed"  # the SDK refuses an empty key

        from openai import OpenAI

        self._client = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=900)

    def describe(self) -> dict:
        """
        Configuration of the judge, without keys: the base one plus the endpoint and ``extra_body``,
        because the same model name on another server can behave differently.
        :return: dict saved in ``config.json`` and used in the cache key
        """
        d = super().describe()
        d["base_url"] = str(self._client.base_url)
        if self.extra_body:
            d["extra_body"] = self.extra_body
        return d

    def complete(self, user: str) -> LLMResponse:
        """
        Send the prompt to the model and return the free-text reply (uses tokens).
        If the server rejects ``temperature`` or the length parameter as unsupported, that
        parameter is removed and the call is repeated.
        :param user: full prompt, sent as a single user message
        :return: the reply text and the token usage (``input_tokens``, ``output_tokens``)
        :raises ProviderError: if the reply is empty or the call fails after dropping the
                               unsupported parameters
        :raises Exception: any other error of the SDK (network, authentication, rate limit) is
                           propagated; the runner retries the call
        """
        kwargs: dict = {"model": self.model, "messages": [{"role": "user", "content": user}]}

        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        if self.max_output_tokens:
            kwargs[self.token_param] = self.max_output_tokens

        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        optional = ("temperature", self.token_param)
        last: Exception | None = None
        for _ in range(len(optional) + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001 - SDK exception classes vary
                last = exc
                msg = str(exc).lower()
                bad = [p for p in optional if p in msg and p in kwargs]
                if not bad:
                    raise
                kwargs.pop(bad[0])  # parameter not supported by this server: drop and retry
        else:
            raise ProviderError(f"{self.name} call failed: {last}")

        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text:
            raise ProviderError(f"empty {self.name} response (finish_reason={choice.finish_reason})")
        u = getattr(resp, "usage", None)
        usage = {"input_tokens": getattr(u, "prompt_tokens", None),
                 "output_tokens": getattr(u, "completion_tokens", None)} if u else {}
        return LLMResponse(text=text, usage=usage)