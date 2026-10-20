"""Provider boundary; tests can inject a callable without network access."""

import json
import os
import time
from typing import Protocol


class JsonProvider(Protocol):
    def __call__(self, prompt: str, payload: dict, schema: dict) -> dict: ...


class IncompleteResponse(RuntimeError):
    """The model hit its output cap before finishing the reply."""


def decode_sequence(text):
    """Every top-level JSON value in text; empty when the leading value is not parseable."""
    decoder, values, index, text = json.JSONDecoder(), [], 0, text.strip()
    while index < len(text):
        try:
            value, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            break
        values.append(value)
        while index < len(text) and text[index].isspace():
            index += 1
    return values


class OpenAIProvider:
    def __init__(self, model=None, client=None, max_output_tokens=48000, reasoning_effort=None):
        from openai import OpenAI

        self.model = model or os.environ.get("FIG_MODEL", "gpt-5.6")
        self.client = client or OpenAI(timeout=600, max_retries=4)
        self.max_output_tokens = max_output_tokens
        self.structured_outputs = False
        self.native_tools = False
        self._native_turns = []
        self._native_pending = []
        self.last_request = None
        self.last_output = None
        self.reasoning_effort = reasoning_effort
        self.last_metadata = {}

    @property
    def generation_metadata(self):
        return {
            "api": "responses",
            "model": self.model,
            "store": False,
            "tools": ['list', 'read', 'write', 'edit', 'run', 'finish'] if self.native_tools else [],
            "max_output_tokens": self.max_output_tokens,
            "response_format": ('native_function_calls' if self.native_tools else
                                'json_schema' if self.structured_outputs else 'json_object'),
            "reasoning_effort": self.reasoning_effort,
            "sampling_settings": "provider defaults; seed not configured",
            "client_configuration": "caller-supplied client or default SDK client; credentials omitted",
        }

    def create(self, **request):
        """Responses call that waits out shared-organization rate limits instead of failing the job.

        The org TPM quota is shared with other workloads, so a 429 says nothing about this
        run's own usage; the SDK's default two retries at the server's tiny retry-after both
        land inside the same burst. Back off up to ~15 minutes, then let the error propagate.
        """
        from openai import RateLimitError

        delay, waited, limit = 2.0, 0.0, 900.0
        while True:
            try:
                return self.client.responses.create(**request)
            except RateLimitError:
                if waited >= limit:
                    raise
                self.rate_limit_waits = getattr(self, 'rate_limit_waits', 0) + 1
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2, 60.0)

    def __call__(self, prompt, payload, schema):
        if self.native_tools:
            from .mutation_provider import call_native
            return call_native(self, prompt, payload, schema)
        self.last_metadata = {}
        self.last_response_text, self.last_response_values = None, []
        options = {'reasoning': {'effort': self.reasoning_effort}} if self.reasoning_effort else {}
        # text.format already carries the schema under structured outputs, so repeating it in the
        # system message only costs tokens and rewrites the cache prefix whenever the caller varies
        # the schema mid-run. Without that enforcement the prose copy is the only statement of it.
        system = prompt if self.structured_outputs else (
            prompt + "\nReturn only JSON matching this schema:\n" + json.dumps(schema)
        )
        response = self.create(
            **options,
            model=self.model,
            store=False,
            tools=[],
            max_output_tokens=self.max_output_tokens,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            text={"format": ({"type": "json_schema", "name": "mutation_reply",
                              "strict": True, "schema": schema}
                             if self.structured_outputs else {"type": "json_object"})},
        )
        self.last_metadata = {
            "model": response.model,
            "response_id": response.id,
            "usage": response.usage.model_dump(mode="json") if response.usage else None,
        }
        self.last_response_text = response.output_text
        self.last_response_values = decode_sequence(response.output_text)
        # metadata is assigned above so callers can still charge the tokens an incomplete reply spent
        if response.status != "completed":
            raise IncompleteResponse(f"Provider response incomplete: {response.status}")
        stripped = response.output_text.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            values = self.last_response_values
            # callers pass object schemas; anything else is not a salvageable action
            if not values or not isinstance(values[0], dict):
                raise exc from None
            end = len(stripped[: exc.pos].rstrip())  # exc.pos sits past any whitespace trailing the first value
            self.last_metadata["recovered_from_extra_data"] = {
                "recovered_characters": end,
                "discarded_characters": len(stripped) - end,
            }
            return values[0]

    def record_tool_results(self, results):
        if self.native_tools:
            from .mutation_provider import record_results
            record_results(self, results)

    def reset_tool_session(self):
        self._native_turns = []
        self._native_pending = []
        self.last_request = None
        self.last_output = None
