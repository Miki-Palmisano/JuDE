"""Hugging Face Inference Providers (huggingface_hub). Free-text reply."""

from __future__ import annotations

import os

from ..config import ConfigError
from .base import LLMResponse, Provider, ProviderError


class HuggingFace(Provider):
    """``HuggingFace(model="org/name", inference_provider="together")``; the token defaults to HF_TOKEN."""

    kind = "huggingface"

    def __init__(self,
                 model: str,
                 *,
                 token: str | None = None,
                 inference_provider: str | None = None,
                 temperature: float | None = None,
                 max_output_tokens: int | None = None,
                 name: str = "huggingface"
    ) -> None:
        """
        Create the Hugging Face judge. The token is read from the argument or, if missing, from
        HF_TOKEN (for example from the ``.env`` file); it is never saved in the results.
        The client does not retry on its own: retries are handled by the runner.
        :param model: model id on the Hub, e.g. ``meta-llama/Llama-3.3-70B-Instruct``
        :param token: access token; default: HF_TOKEN
        :param inference_provider: backend that serves the model (e.g. ``together``, ``sambanova``,
                                   ``hf-inference``); None means the library default. Set it
                                   explicitly: different backends can serve the same model with
                                   different quantisation or limits
        :param temperature: sampling temperature; None means "do not send it"
        :param max_output_tokens: maximum length of the reply, sent as ``max_tokens``; None means
                                  "do not send it". Set it: the judge reply is long and the
                                  backend default may cut it
        :param name: name of this judge, used for the result folder and the tables; must be unique
                     among the judges
        :raises ConfigError: if the token is missing
        """
        super().__init__(name, model, temperature, max_output_tokens)
        self.inference_provider = inference_provider

        key = token or os.environ.get("HF_TOKEN")
        if not key:
            raise ConfigError("Hugging Face: missing token (argument or HF_TOKEN)")

        from huggingface_hub import InferenceClient

        self._client = InferenceClient(provider=inference_provider, token=key, timeout=900)

    def describe(self) -> dict:
        """
        Configuration of the judge, without keys: the base one plus the inference provider.
        :return: dict saved in ``config.json`` and used in the cache key
        """
        d = super().describe()
        d["inference_provider"] = self.inference_provider
        return d

    def complete(self, user: str) -> LLMResponse:
        """
        Send the prompt to the model and return the free-text reply (uses tokens).
        :param user: full prompt, sent as a single user message
        :return: the reply text and the token usage (``input_tokens``, ``output_tokens``)
        :raises ProviderError: if the reply is empty (for example it was cut); the message
                               includes the ``finish_reason``
        :raises Exception: any other error of the SDK (network, authentication, rate limit) is
                           propagated; the runner retries the call
        """
        kw: dict = {}

        if self.temperature is not None:
            kw["temperature"] = self.temperature

        if self.max_output_tokens:
            kw["max_tokens"] = self.max_output_tokens

        resp = self._client.chat_completion(
            messages=[{"role": "user", "content": user}], model=self.model, **kw)

        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text:
            raise ProviderError(f"empty Hugging Face response (finish_reason={choice.finish_reason})")
        u = getattr(resp, "usage", None)
        usage = {"input_tokens": getattr(u, "prompt_tokens", None),
                 "output_tokens": getattr(u, "completion_tokens", None)} if u else {}
        return LLMResponse(text=text, usage=usage)