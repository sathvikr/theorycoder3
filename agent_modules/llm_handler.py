"""LLM client wrapper supporting OpenAI and Anthropic backends."""

import os
from typing import Optional


class QueryClient:
    def __init__(
        self,
        mode: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.7,
    ):
        """Initialize the LLM query client.

        Args:
            mode: One of 'anthropic', 'openai'
            model: Model identifier
            temperature: Sampling temperature
        """
        self.mode = mode
        self.model = model
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client

        if self.mode == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
        elif self.mode == "openai":
            import openai
            self._client = openai.OpenAI()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return self._client

    def query(self, prompt: str) -> tuple[str, Optional[str]]:
        """Query the LLM and return (response_text, fingerprint).

        Args:
            prompt: The prompt to send to the LLM.

        Returns:
            Tuple of (response content string, fingerprint/id or None)
        """
        client = self._get_client()

        if self.mode == "anthropic":
            response = client.messages.create(
                model=self.model,
                max_tokens=8192,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.content[0].text
            return content.strip(), response.id

        elif self.mode == "openai":
            response = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content
            return content.strip(), response.id

        raise ValueError(f"Unknown mode: {self.mode}")
