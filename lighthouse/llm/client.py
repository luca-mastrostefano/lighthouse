"""Thin Anthropic SDK wrapper.

Kept deliberately small: a single text-completion call with prompt caching on the
system prompt. The `anthropic` import is lazy so the rest of the harness (IR,
verifier, loop logic) can be imported and unit-tested without an API key.
"""

from __future__ import annotations

import json
import os

try:  # load ANTHROPIC_API_KEY (and friends) from a local .env if one is present
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_MODEL = "claude-opus-4-7"


def extract_json(text: str) -> dict:
    """Pull a JSON *object* out of a model response, tolerating prose or code fences.

    Raises ValueError if no object is present (e.g. the model returned a bare string or a
    list), so `complete_json` re-prompts rather than handing a non-dict to the caller."""
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"no JSON object found in response: {text[:200]!r}")


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None):
        self.model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = None  # lazily constructed

    @property
    def has_credentials(self) -> bool:
        return bool(self._api_key)

    def _ensure_client(self):
        if self._client is None:
            from anthropic import Anthropic  # lazy import

            if not self._api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set; LLMClient cannot make calls."
                )
            # generous retries for transient 429/5xx/529. With streaming (see below) the
            # timeout applies per-chunk (idle), not to the whole generation, so a long but
            # progressing response won't trip it -- while a genuinely stalled call still fails.
            self._client = Anthropic(api_key=self._api_key, max_retries=4, timeout=120.0)
        return self._client

    def complete(
        self, system: str, user: str, max_tokens: int = 4096, tools: list | None = None
    ) -> str:
        """Single-turn completion. Caches the (stable) system prompt. `tools` enables
        server-side tools (e.g. web search); their results are handled in-request and we
        return the model's final text."""
        client = self._ensure_client()
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        if tools:
            kwargs["tools"] = tools
        with client.messages.stream(**kwargs) as stream:  # stream so a long generation can't time out
            resp = stream.get_final_message()
        return "".join(
            block.text for block in resp.content if block.type == "text"
        )

    def complete_tool(
        self, system: str, user: str, schema: dict, tool_name: str = "emit",
        max_tokens: int = 4096,
    ) -> dict:
        """Structured output via a forced tool call. The SDK returns a parsed object
        matching `schema`, so there is no JSON to mis-format -- the reliable path for
        large structured payloads (outlines, claim ledgers).

        If the model hits the token ceiling mid-output, the tool JSON is unparseable; rather
        than fail the run, double the budget and retry (truncation is mechanical, not a
        content problem) up to a cap, then surface it only if even that wasn't enough."""
        client = self._ensure_client()
        budget = max_tokens
        while True:
            with client.messages.stream(  # stream so a long structured generation can't time out
                model=self.model,
                max_tokens=budget,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                tools=[{"name": tool_name, "description": "Return the structured result.",
                        "input_schema": schema}],
                tool_choice={"type": "tool", "name": tool_name},
            ) as stream:
                resp = stream.get_final_message()
            if resp.stop_reason == "max_tokens":  # output didn't fit -> grow the budget and retry
                if budget >= 32768:
                    raise ValueError(f"structured output still truncated at max_tokens={budget}")
                budget *= 2
                continue
            for block in resp.content:
                if block.type == "tool_use":
                    return block.input
            raise ValueError("model returned no tool call")

    def complete_json(
        self, system: str, user: str, max_tokens: int = 2048, retries: int = 2,
        tools: list | None = None,
    ) -> dict:
        """Completion parsed into a JSON object, re-prompting on malformed output.

        Models occasionally wrap JSON in prose or truncate it. On a parse failure we feed
        the error back and ask again, up to `retries` times, before giving up."""
        prompt, last_error = user, None
        for _ in range(retries + 1):
            raw = self.complete(system, prompt, max_tokens=max_tokens, tools=tools)
            try:
                return extract_json(raw)
            except ValueError as e:  # covers json.JSONDecodeError
                last_error = e
                prompt = (
                    f"{user}\n\nYour previous reply could not be parsed as JSON ({e}). "
                    "Return ONLY a single valid JSON object -- no prose, no code fences."
                )
        raise ValueError(f"no valid JSON after {retries + 1} attempts: {last_error}")
