"""LLM answer synthesis. Lazy imports — works without any LLM installed."""

from __future__ import annotations

import os
from typing import Any

from askbox.types import Answer, Hit

_PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the user question using ONLY the provided context.
If the context is insufficient, say so. Cite sources by their bracketed number, e.g. [1].

Context:
{context}

Question: {query}
Answer:"""


def _build_context(hits: list[Hit], max_chars: int = 8000) -> str:
    parts: list[str] = []
    used = 0
    for i, h in enumerate(hits, start=1):
        block = f"[{i}] {h.source}\n{h.chunk.text}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def _detect_provider(model: str) -> str | None:
    """Pick a provider based on env vars and model name."""
    name = (model or "").lower()
    if "claude" in name and os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if ("gpt" in name or name.startswith("o")) and os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OLLAMA_HOST") or os.environ.get("OLLAMA_BASE_URL"):
        return "ollama"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def synthesize(query: str, hits: list[Hit], model: str) -> Answer:
    """Synthesize an answer."""
    if not hits:
        return Answer(
            text="I couldn't find anything relevant in the box.",
            citations=[],
            model=None,
        )

    context = _build_context(hits)
    prompt = _PROMPT_TEMPLATE.format(context=context, query=query)
    provider = _detect_provider(model)

    if provider is None:
        return Answer(
            text="<no LLM configured>",
            citations=hits,
            model=None,
        )

    try:
        if provider == "anthropic":
            return _ask_anthropic(prompt, hits, model)
        if provider == "openai":
            return _ask_openai(prompt, hits, model)
        if provider == "ollama":
            return _ask_ollama(prompt, hits, model)
    except Exception as e:
        return Answer(
            text=f"<LLM call failed: {e}>",
            citations=hits,
            model=model,
        )

    return Answer(text="<no LLM configured>", citations=hits, model=None)


def _ask_anthropic(prompt: str, hits: list[Hit], model: str) -> Answer:
    try:
        import anthropic
    except ImportError as e:
        raise ImportError(
            "Anthropic provider requires anthropic. Install with: pip install 'askbox[llm]'"
        ) from e

    client = anthropic.Anthropic()
    model_name = "claude-3-5-sonnet-latest" if "claude-opus-4" in model else model
    resp = client.messages.create(
        model=model_name,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(
        getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
    )
    usage: Any = getattr(resp, "usage", None)
    return Answer(
        text=text.strip(),
        citations=hits,
        model=model_name,
        prompt_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
    )


def _ask_openai(prompt: str, hits: list[Hit], model: str) -> Answer:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError(
            "OpenAI provider requires openai. Install with: pip install 'askbox[llm]'"
        ) from e

    client = OpenAI()
    model_name = "gpt-4o-mini" if "claude" in model.lower() else model
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
    )
    text = resp.choices[0].message.content or ""
    usage: Any = getattr(resp, "usage", None)
    return Answer(
        text=text.strip(),
        citations=hits,
        model=model_name,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
    )


def _ask_ollama(prompt: str, hits: list[Hit], model: str) -> Answer:
    import json
    import urllib.request

    base = (
        os.environ.get("OLLAMA_HOST")
        or os.environ.get("OLLAMA_BASE_URL")
        or "http://localhost:11434"
    )
    if not base.startswith("http"):
        base = f"http://{base}"
    model_name = "llama3" if "claude" in model.lower() else model
    payload = json.dumps(
        {"model": model_name, "prompt": prompt, "stream": False}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return Answer(
        text=str(data.get("response", "")).strip(),
        citations=hits,
        model=model_name,
        prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
        completion_tokens=int(data.get("eval_count", 0) or 0),
    )
