"""Model backends.

    OllamaLLM     calls a model served by Ollama on your own hardware. Nothing
                  leaves the machine. Token counts come from the model server.
    AnthropicLLM  calls the Claude API. Token counts come from the API.
    SimLLM        deterministic offline stand-in. Token counts are estimates
                  (characters / 4). Use it for tests and dry runs, not for
                  numbers you intend to publish.

Two call shapes:
    complete()    a single-shot call with no tools. These are the calls the
                  inference cache stores.
    agent_turn()  one model call inside the agent's tool loop.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

# USD per million tokens: input, output, cache read, cache write.
# Claude API list prices as of 2026-11. Check current pricing before quoting.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def cost_usd(self, model: str) -> float | None:
        if model not in PRICES:
            return None
        p_in, p_out, p_read, p_write = PRICES[model]
        return (
            self.input_tokens * p_in
            + self.output_tokens * p_out
            + self.cache_read_tokens * p_read
            + self.cache_write_tokens * p_write
        ) / 1_000_000

    def as_dict(self, model: str) -> dict:
        cost = self.cost_usd(model)
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "model_seconds": round(self.seconds, 3),
            "cost_usd": None if cost is None else round(cost, 6),
        }


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class AgentReply:
    content: list  # assistant content to append to the conversation, unchanged
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str = "end_turn"


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str) -> None:
        import anthropic

        self._anthropic = anthropic
        # Credentials resolve from the environment (ANTHROPIC_API_KEY, or a
        # profile from `ant auth login`). With AIStor Memory, the key comes
        # from the Vault through `aimem secret provision` (see README).
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = os.environ.get("AGENTMEM_EFFORT", "medium")

    def _create(self, **kwargs):
        started = time.perf_counter()
        # Server-side refusal fallback: if a safety classifier declines the
        # request, the API reruns it on a fallback model in the same call.
        response = self.client.beta.messages.create(
            model=self.model,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": self.effort},
            **kwargs,
        )
        u = response.usage
        usage = Usage(
            calls=1,
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            seconds=time.perf_counter() - started,
        )
        return response, usage

    @staticmethod
    def _text(response) -> str:
        if response.stop_reason == "refusal":
            return "[the model declined this request]"
        return "".join(b.text for b in response.content if b.type == "text")

    def complete(self, system: str, prompt: str, max_tokens: int = 2000) -> tuple[str, Usage]:
        response, usage = self._create(
            system=system, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        return self._text(response), usage

    def agent_turn(self, system: str, messages: list, tools: list, max_tokens: int = 4000) -> AgentReply:
        response, usage = self._create(system=system, max_tokens=max_tokens, messages=messages, tools=tools)
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use":
            calls = []
        return AgentReply(response.content, self._text(response), calls, usage, response.stop_reason)


class OllamaLLM:
    """A local model behind Ollama's /api/chat endpoint."""

    name = "ollama"

    def __init__(self, model: str, url: str | None = None) -> None:
        self.model = model
        self.url = (url or os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")).rstrip("/")
        self.num_ctx = int(os.environ.get("AGENTMEM_OLLAMA_NUM_CTX", "8192"))
        self.timeout = float(os.environ.get("AGENTMEM_OLLAMA_TIMEOUT", "600"))

    def _chat(self, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> tuple[dict, Usage]:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # Temperature 0 keeps runs comparable, which the cache benchmark needs.
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        if tools:
            body["tools"] = tools
        request = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Ollama returned HTTP {exc.code} for model {self.model!r}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.url} ({exc.reason}). Start it, or set OLLAMA_URL."
            ) from exc
        usage = Usage(
            calls=1,
            input_tokens=data.get("prompt_eval_count", 0) or 0,
            output_tokens=data.get("eval_count", 0) or 0,
            seconds=time.perf_counter() - started,
        )
        return data.get("message", {}), usage

    def complete(self, system: str, prompt: str, max_tokens: int = 2000) -> tuple[str, Usage]:
        message, usage = self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}], None, max_tokens
        )
        return (message.get("content") or "").strip(), usage

    @staticmethod
    def to_ollama_messages(system: str, messages: list) -> list[dict]:
        """Translate the agent's conversation into Ollama chat messages."""
        out = [{"role": "system", "content": system}]
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                out.append({"role": message["role"], "content": content})
                continue
            for block in content:
                if block.get("type") == "ollama_message":  # an earlier reply from this backend
                    out.append(block["message"])
                elif block.get("type") == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_name": block["tool_use_id"].split("#", 1)[0],
                            "content": block["content"],
                        }
                    )
        return out

    def agent_turn(self, system: str, messages: list, tools: list, max_tokens: int = 4000) -> AgentReply:
        ollama_tools = [
            {
                "type": "function",
                "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
            }
            for t in tools
        ]
        message, usage = self._chat(self.to_ollama_messages(system, messages), ollama_tools, max_tokens)
        calls = []
        for n, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {})
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            calls.append(ToolCall(f"{function.get('name', '')}#{n}", function.get("name", ""), arguments))
        text = (message.get("content") or "").strip()
        content = [{"type": "ollama_message", "message": message}]
        return AgentReply(content, text, calls, usage, "tool_use" if calls else "end_turn")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


class SimLLM:
    """Deterministic stand-in: same input, same output, no network.

    It follows a fixed policy: search memory, summarize a runbook if the
    request names one, then answer from the tool results.
    """

    name = "sim"

    def __init__(self, model: str, latency_ms: float | None = None) -> None:
        self.model = model
        if latency_ms is None:
            latency_ms = float(os.environ.get("AGENTMEM_SIM_LATENCY_MS", "0"))
        self.latency = latency_ms / 1000

    def _usage(self, prompt_text: str, output_text: str) -> Usage:
        if self.latency:
            time.sleep(self.latency)
        return Usage(1, estimate_tokens(prompt_text), estimate_tokens(output_text), 0, 0, self.latency)

    def complete(self, system: str, prompt: str, max_tokens: int = 2000) -> tuple[str, Usage]:
        body = prompt.split("\n\n", 1)[-1]
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(body.split()))
        text = "Summary: " + " ".join(sentences[:3])
        return text, self._usage(system + prompt, text)

    def agent_turn(self, system: str, messages: list, tools: list, max_tokens: int = 4000) -> AgentReply:
        prompt_text = system + json.dumps(messages, default=str) + json.dumps(tools)
        last = messages[-1]["content"]
        if isinstance(last, str):  # a new user request: plan tool calls
            calls = [ToolCall("sim_search", "search_memory", {"query": last, "k": 3})]
            runbooks = next(
                (t["input_schema"]["properties"]["name"]["enum"] for t in tools if t["name"] == "summarize_runbook"),
                [],
            )
            for name in runbooks:
                if name.replace("-", " ") in last.lower() or name in last.lower():
                    calls.append(ToolCall("sim_runbook", "summarize_runbook", {"name": name}))
                    break
            content = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
            return AgentReply(content, "", calls, self._usage(prompt_text, json.dumps(content)), "tool_use")
        results = [b["content"] for b in last if b.get("type") == "tool_result"]
        text = "Here is what I found. " + " ".join(" ".join(r.split())[:160] for r in results)
        content = [{"type": "text", "text": text}]
        return AgentReply(content, text, [], self._usage(prompt_text, text), "end_turn")


def make_llm(backend: str, model: str):
    if backend == "anthropic":
        return AnthropicLLM(model)
    if backend == "ollama":
        return OllamaLLM(os.environ.get("AGENTMEM_OLLAMA_MODEL") or model)
    if backend == "sim":
        return SimLLM(model)
    raise ValueError(f"unknown AGENTMEM_LLM backend {backend!r}; use 'ollama', 'anthropic' or 'sim'")
