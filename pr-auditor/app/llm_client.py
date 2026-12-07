"""Unified async LLM client supporting OpenAI-compatible, Anthropic, and Azure providers.

Features:
- Automatic provider routing via ``Settings.resolve_llm_config()`` (OpenAI/Codex, Anthropic
  Claude, Google Gemini, DeepSeek, OpenRouter, Azure OpenAI, Ollama, and enterprise gateways).
- Bounded concurrent tool-calling loops (``asyncio.gather`` up to ``MAX_TOOL_ITERATIONS``).
- Strict Pydantic v2 structured JSON output validation with 1 automatic self-correction retry.
- Graceful handling of reasoning models (omitting unsupported ``temperature``) and providers
  that reject ``response_format``.
"""

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

from anthropic import (
    APIConnectionError as AnthropicConnectionError,
)
from anthropic import (
    APIStatusError as AnthropicStatusError,
)
from anthropic import (
    APITimeoutError as AnthropicTimeoutError,
)
from anthropic import (
    AsyncAnthropic,
)
from anthropic import (
    RateLimitError as AnthropicRateLimitError,
)
from openai import (
    APIConnectionError as OpenAIConnectionError,
)
from openai import (
    APIStatusError as OpenAIStatusError,
)
from openai import (
    APITimeoutError as OpenAITimeoutError,
)
from openai import (
    AsyncAzureOpenAI,
    AsyncOpenAI,
    BadRequestError,
)
from openai import (
    RateLimitError as OpenAIRateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.config import ResolvedLLMConfig, Settings, get_settings
from app.schemas import AgentTelemetry
from app.tools import ToolRegistry

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _extract_json_payload(raw_content: str) -> str:
    """Extract a valid JSON object string from optional markdown fences or surrounding prose."""
    stripped = raw_content.strip()
    if not stripped:
        return stripped

    # 1. Try fenced code blocks first (preferring the last valid JSON object block).
    fences = _CODE_FENCE_RE.findall(stripped)
    for block in reversed(fences):
        candidate = block.strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return candidate
        except json.JSONDecodeError:
            continue

    # 2. Try raw string directly if it is already pure JSON.
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return stripped
    except json.JSONDecodeError:
        pass

    # 3. Scan for valid JSON objects with raw_decode so braces in prose (e.g. `{currency}`)
    #    never corrupt extraction; prefer the last valid top-level JSON dict in the response.
    decoder = json.JSONDecoder()
    best_candidate: str | None = None
    idx = 0
    while True:
        brace_pos = stripped.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(stripped, brace_pos)
            if isinstance(obj, dict):
                best_candidate = stripped[brace_pos:end_pos]
            idx = end_pos
        except json.JSONDecodeError:
            idx = brace_pos + 1

    if best_candidate is not None:
        return best_candidate
    return stripped


def _supports_temperature(model_name: str) -> bool:
    """Return False for OpenAI reasoning models that reject explicit temperature values."""
    normalized = model_name.strip().lower().split("/")[-1]
    return not normalized.startswith(_REASONING_MODEL_PREFIXES)


def _build_system_prompt(system_prompt: str, response_model: type[BaseModel]) -> str:
    """Append strict JSON Schema instructions to a specialist or synthesizer system prompt."""
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    return (
        f"{system_prompt.strip()}\n\n"
        "STRICT OUTPUT REQUIREMENT:\n"
        "When you are ready to provide your final answer (without calling further tools), "
        "respond ONLY with a single valid JSON object conforming strictly to this JSON Schema "
        "(no prose, no markdown outside JSON):\n"
        f"{schema_json}"
    )


@asynccontextmanager
async def _resolve_openai_client(
    resolved: ResolvedLLMConfig,
    client: AsyncOpenAI | None = None,
) -> AsyncIterator[AsyncOpenAI]:
    """Yield an injected AsyncOpenAI/AsyncAzureOpenAI client or manage a scoped one."""
    if client is not None:
        yield client
        return

    if not resolved.api_key:
        raise ValueError(
            f"API key is not configured for provider {resolved.provider!r}. "
            "Set LLM_API_KEY (or the provider's standard env var) in your .env file."
        )

    if resolved.protocol == "azure":
        if not resolved.base_url:
            raise ValueError(
                "LLM_BASE_URL (Azure endpoint, e.g. https://<resource>.openai.azure.com) "
                "is required when LLM_PROVIDER=azure."
            )
        async with AsyncAzureOpenAI(
            api_key=resolved.api_key,
            azure_endpoint=resolved.base_url,
            api_version=resolved.api_version,
            timeout=resolved.timeout_seconds,
            max_retries=0,
        ) as azure_client:
            yield azure_client
        return

    async with AsyncOpenAI(
        api_key=resolved.api_key,
        base_url=resolved.base_url,
        timeout=resolved.timeout_seconds,
        max_retries=0,
    ) as managed_client:
        yield managed_client


@asynccontextmanager
async def _resolve_anthropic_client(
    resolved: ResolvedLLMConfig,
    client: AsyncAnthropic | None = None,
) -> AsyncIterator[AsyncAnthropic]:
    """Yield an injected AsyncAnthropic client or manage a scoped one."""
    if client is not None:
        yield client
        return

    if not resolved.api_key:
        raise ValueError(
            "Anthropic API key is not configured. Set LLM_API_KEY or ANTHROPIC_API_KEY in .env."
        )

    kwargs: dict[str, Any] = {
        "api_key": resolved.api_key,
        "timeout": resolved.timeout_seconds,
        "max_retries": 0,
    }
    if resolved.base_url:
        kwargs["base_url"] = resolved.base_url

    async with AsyncAnthropic(**kwargs) as managed_client:
        yield managed_client


async def _execute_openai_tool_calls(
    tool_calls: list[Any],
    tools: ToolRegistry,
) -> list[dict[str, Any]]:
    """Run OpenAI tool_calls concurrently and format OpenAI tool-role messages."""

    async def _run_one(tc: Any) -> dict[str, Any]:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        try:
            parsed_args = json.loads(raw_args)
            if not isinstance(parsed_args, dict):
                raise ValueError("Tool arguments must decode to a JSON object.")
        except (json.JSONDecodeError, ValueError) as exc:
            return {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": f"Invalid JSON arguments for tool {fn_name!r}: {exc}",
            }

        result = await tools.execute(
            tool_call_id=tc.id,
            name=fn_name,
            arguments=parsed_args,
        )
        return {
            "role": "tool",
            "tool_call_id": result.tool_call_id,
            "name": result.name,
            "content": result.output,
        }

    return list(await asyncio.gather(*(_run_one(tc) for tc in tool_calls)))


async def _execute_anthropic_tool_uses(
    tool_use_blocks: list[Any],
    tools: ToolRegistry,
) -> list[dict[str, Any]]:
    """Run Anthropic tool_use blocks concurrently and format Anthropic tool_result blocks."""

    async def _run_one(block: Any) -> dict[str, Any]:
        block_input = getattr(block, "input", {}) or {}
        if not isinstance(block_input, dict):
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"Invalid arguments for tool {block.name!r}: expected JSON object.",
                "is_error": True,
            }

        result = await tools.execute(
            tool_call_id=block.id,
            name=block.name,
            arguments=block_input,
        )
        return {
            "type": "tool_result",
            "tool_use_id": result.tool_call_id,
            "content": result.output,
            "is_error": result.is_error,
        }

    return list(await asyncio.gather(*(_run_one(block) for block in tool_use_blocks)))


_TRANSIENT_ERRORS = (
    OpenAIRateLimitError,
    OpenAIConnectionError,
    OpenAITimeoutError,
    AnthropicRateLimitError,
    AnthropicConnectionError,
    AnthropicTimeoutError,
    TimeoutError,
)


def _is_retryable_llm_error(exc: Exception) -> bool:
    """Return True for transient 429 rate-limit, 5xx server, timeout, or connection errors."""
    if isinstance(exc, _TRANSIENT_ERRORS):
        return True
    if isinstance(exc, (OpenAIStatusError, AnthropicStatusError)):
        status_code = getattr(exc, "status_code", None)
        return isinstance(status_code, int) and (status_code == 429 or status_code >= 500)
    return False


def _compute_retry_delay(exc: Exception, attempt: int, base_delay: float) -> float:
    """Calculate jittered exponential backoff delay, honoring Retry-After when supplied."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed >= 0:
                    return min(parsed, 60.0)
            except ValueError:
                pass
    if base_delay <= 0:
        return 0.0
    jitter = random.uniform(0.75, 1.25)
    return min(base_delay * (2**attempt) * jitter, 60.0)


async def _call_with_retry[R](
    coro_factory: Callable[[], Awaitable[R]],
    *,
    max_retries: int,
    base_delay: float,
) -> R:
    """Execute an async LLM request with exponential backoff on transient 429/5xx errors."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_llm_error(exc):
                raise
            delay = _compute_retry_delay(exc, attempt, base_delay)
            logger.warning(
                "Transient LLM error (%s: %s); retrying attempt %d/%d in %.2fs.",
                type(exc).__name__,
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            if delay > 0:
                await asyncio.sleep(delay)
    raise RuntimeError("Retry loop terminated unexpectedly.")


async def _consume_openai_stream(stream: AsyncIterator[Any]) -> Any:
    """Reassemble an OpenAI SSE chat completion stream into a completion-like object.

    Keeping the HTTP connection active with SSE chunks prevents reverse proxies
    (such as Entra Application Proxy) from dropping long-running GPU inference requests.
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    usage: Any = None

    async for chunk in stream:
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            usage = chunk_usage

        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue

        delta_content = getattr(delta, "content", None)
        if delta_content:
            content_parts.append(delta_content)

        delta_reasoning = getattr(delta, "reasoning_content", None)
        if delta_reasoning:
            reasoning_parts.append(delta_reasoning)

        for tc_delta in getattr(delta, "tool_calls", None) or []:
            idx = getattr(tc_delta, "index", 0)
            if idx is None:
                idx = 0
            acc = tool_calls_by_index.setdefault(
                idx,
                {"id": "", "name": "", "arguments": []},
            )
            if getattr(tc_delta, "id", None):
                acc["id"] = tc_delta.id
            fn = getattr(tc_delta, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    acc["name"] += fn.name
                if getattr(fn, "arguments", None):
                    acc["arguments"].append(fn.arguments)

    assembled_calls = [
        SimpleNamespace(
            id=entry["id"] or f"call_{idx}",
            type="function",
            function=SimpleNamespace(
                name=entry["name"],
                arguments="".join(entry["arguments"]),
            ),
        )
        for idx, entry in sorted(tool_calls_by_index.items())
    ]

    msg_kwargs: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
        "tool_calls": assembled_calls or None,
    }
    if reasoning_parts:
        msg_kwargs["reasoning_content"] = "".join(reasoning_parts)

    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(**msg_kwargs))],
        usage=usage,
    )


async def _create_openai_completion(
    openai_client: AsyncOpenAI,
    request_kwargs: dict[str, Any],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> Any:
    """Invoke OpenAI chat completions with transient retries, SSE assembly, and fallbacks."""

    async def _invoke(kwargs: dict[str, Any]) -> Any:
        raw = await openai_client.chat.completions.create(**kwargs)
        if hasattr(raw, "__aiter__"):
            return await _consume_openai_stream(raw)
        return raw

    try:
        return await _call_with_retry(
            lambda: _invoke(request_kwargs),
            max_retries=max_retries,
            base_delay=base_delay,
        )
    except BadRequestError as exc:
        if "response_format" in str(exc).lower() and "response_format" in request_kwargs:
            logger.debug("Provider rejected response_format; retrying without response_format.")
            fallback_kwargs = {k: v for k, v in request_kwargs.items() if k != "response_format"}
            return await _call_with_retry(
                lambda: _invoke(fallback_kwargs),
                max_retries=max_retries,
                base_delay=base_delay,
            )
        raise


def _serialize_openai_assistant_message(message: Any, tool_calls: list[Any]) -> dict[str, Any]:
    """Serialize an OpenAI-compatible assistant tool-call message preserving provider extras.

    Preserves provider-specific metadata such as Gemini ``extra_content.google.thought_signature``
    and DeepSeek ``reasoning_content`` required for multi-turn tool calling.
    """
    if hasattr(message, "model_dump"):
        dumped: dict[str, Any] = message.model_dump(exclude_none=True)
        dumped.setdefault("role", "assistant")
        return dumped

    serialized_calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        entry: dict[str, Any] = {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments or "{}",
            },
        }
        extra_content = getattr(tc, "extra_content", None)
        if extra_content is not None:
            entry["extra_content"] = extra_content
        serialized_calls.append(entry)

    payload: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": serialized_calls,
    }
    msg_extra = getattr(message, "extra_content", None)
    if msg_extra is not None:
        payload["extra_content"] = msg_extra
    reasoning_content = getattr(message, "reasoning_content", None)
    if reasoning_content:
        payload["reasoning_content"] = reasoning_content
    return payload


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    """Safely extract (input_tokens, output_tokens) from OpenAI or Anthropic SDK responses."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt_tokens is not None or completion_tokens is not None:
        return int(prompt_tokens or 0), int(completion_tokens or 0)
    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    return int(input_tokens), int(output_tokens)


def _build_spark_headers(
    resolved: ResolvedLLMConfig,
    *,
    stage: str | None,
    trace_id: str | None,
) -> dict[str, str] | None:
    """Build Spark by Elenjical ledger & trace attribution headers when provider is Spark."""
    if resolved.provider != "spark":
        return None
    headers: dict[str, str] = {
        "X-Elenjical-Client": "pr-auditor/0.1.0",
        "X-Elenjical-Prompt-Version": "0.1.0",
    }
    if stage:
        headers["X-Elenjical-Prompt"] = f"pr-auditor:{stage}"
    if trace_id:
        headers["X-Elenjical-Trace"] = trace_id
    return headers


async def _run_openai_loop[T: BaseModel](
    *,
    resolved: ResolvedLLMConfig,
    full_system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    tools: ToolRegistry | None,
    max_iterations: int,
    temperature: float,
    client: AsyncOpenAI | None,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    telemetry_stage: str | None = None,
    telemetry_sink: list[AgentTelemetry] | None = None,
    trace_id: str | None = None,
) -> T:
    """Execute bounded tool loop + 1-retry validation over OpenAI-compatible or Azure APIs."""
    started = time.perf_counter()
    llm_calls = 0
    tool_calls_count = 0
    total_in_tokens = 0
    total_out_tokens = 0

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": full_system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    openai_tools = tools.get_openai_schemas() if tools is not None else None
    use_temp = _supports_temperature(resolved.model)
    spark_headers = _build_spark_headers(resolved, stage=telemetry_stage, trace_id=trace_id)

    try:
        async with _resolve_openai_client(resolved, client=client) as openai_client:
            final_content: str | None = None

            for iteration in range(max_iterations + 1):
                allow_tools = openai_tools is not None and iteration < max_iterations
                request_kwargs: dict[str, Any] = {
                    "model": resolved.model,
                    "messages": list(messages),
                }
                if use_temp:
                    request_kwargs["temperature"] = temperature
                if spark_headers:
                    request_kwargs["extra_headers"] = spark_headers
                if resolved.reasoning_effort:
                    request_kwargs["extra_body"] = {
                        "reasoning_effort": resolved.reasoning_effort,
                    }
                if resolved.use_stream:
                    request_kwargs["stream"] = True
                    request_kwargs["stream_options"] = {"include_usage": True}
                if allow_tools:
                    request_kwargs["tools"] = openai_tools
                    request_kwargs["tool_choice"] = "auto"
                else:
                    request_kwargs["response_format"] = {"type": "json_object"}

                response = await _create_openai_completion(
                    openai_client,
                    request_kwargs,
                    max_retries=max_retries,
                    base_delay=retry_base_delay,
                )
                llm_calls += 1
                in_tok, out_tok = _extract_usage_tokens(response)
                total_in_tokens += in_tok
                total_out_tokens += out_tok

                message = response.choices[0].message
                tool_calls = getattr(message, "tool_calls", None) or []

                if allow_tools and tool_calls and tools is not None:
                    tool_calls_count += len(tool_calls)
                    messages.append(_serialize_openai_assistant_message(message, tool_calls))
                    messages.extend(await _execute_openai_tool_calls(tool_calls, tools))

                    if iteration == max_iterations - 1:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "You have reached the maximum number of tool calls. "
                                    "Now return ONLY the final JSON object matching the schema."
                                ),
                            }
                        )
                    continue

                final_content = message.content or ""
                messages.append({"role": "assistant", "content": final_content})
                break

            if final_content is None:
                raise RuntimeError("LLM agent loop exited without producing a final response.")

            last_error: ValidationError | None = None
            candidate_json = _extract_json_payload(final_content)

            for attempt in range(2):
                try:
                    return response_model.model_validate_json(candidate_json)
                except ValidationError as exc:
                    last_error = exc
                    if attempt == 1:
                        break

                    logger.warning(
                        "Structured output validation failed for %s (retrying once): %s",
                        response_model.__name__,
                        exc,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON output failed strict Pydantic schema "
                                f"validation:\n{exc}\n\n"
                                "Fix all schema errors and respond ONLY with a valid JSON object "
                                "matching the schema."
                            ),
                        }
                    )
                    retry_kwargs: dict[str, Any] = {
                        "model": resolved.model,
                        "messages": list(messages),
                        "response_format": {"type": "json_object"},
                    }
                    if use_temp:
                        retry_kwargs["temperature"] = 0.0
                    if spark_headers:
                        retry_kwargs["extra_headers"] = spark_headers
                    if resolved.reasoning_effort:
                        retry_kwargs["extra_body"] = {
                            "reasoning_effort": resolved.reasoning_effort,
                        }
                    if resolved.use_stream:
                        retry_kwargs["stream"] = True
                        retry_kwargs["stream_options"] = {"include_usage": True}
                    retry_response = await _create_openai_completion(
                        openai_client,
                        retry_kwargs,
                        max_retries=max_retries,
                        base_delay=retry_base_delay,
                    )
                    llm_calls += 1
                    in_tok, out_tok = _extract_usage_tokens(retry_response)
                    total_in_tokens += in_tok
                    total_out_tokens += out_tok
                    retry_content = retry_response.choices[0].message.content or ""
                    candidate_json = _extract_json_payload(retry_content)

            raise ValueError(
                f"LLM failed to produce valid {response_model.__name__} JSON after retry: "
                f"{last_error}"
            ) from last_error
    finally:
        if telemetry_sink is not None:
            telemetry_sink.append(
                AgentTelemetry(
                    stage=telemetry_stage or response_model.__name__,
                    provider=resolved.provider,
                    model=resolved.model,
                    duration_seconds=round(time.perf_counter() - started, 2),
                    llm_calls=llm_calls,
                    tool_calls=tool_calls_count,
                    input_tokens=total_in_tokens,
                    output_tokens=total_out_tokens,
                )
            )


def _serialize_anthropic_blocks(blocks: list[Any]) -> list[dict[str, Any]]:
    """Convert Anthropic SDK content blocks into JSON-serializable message dicts."""
    serialized: list[dict[str, Any]] = []
    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            serialized.append({"type": "text", "text": getattr(block, "text", "")})
        elif block_type == "tool_use":
            serialized.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": getattr(block, "input", {}) or {},
                }
            )
    return serialized


def _extract_anthropic_text(blocks: list[Any]) -> str:
    """Concatenate all text blocks from an Anthropic Messages response."""
    return "\n".join(
        getattr(block, "text", "") for block in blocks if getattr(block, "type", None) == "text"
    ).strip()


async def _run_anthropic_loop[T: BaseModel](
    *,
    resolved: ResolvedLLMConfig,
    full_system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    tools: ToolRegistry | None,
    max_iterations: int,
    temperature: float,
    client: AsyncAnthropic | None,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    telemetry_stage: str | None = None,
    telemetry_sink: list[AgentTelemetry] | None = None,
) -> T:
    """Execute bounded tool loop + 1-retry validation over Anthropic's native Messages API."""
    started = time.perf_counter()
    llm_calls = 0
    tool_calls_count = 0
    total_in_tokens = 0
    total_out_tokens = 0

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    anthropic_tools = tools.get_anthropic_schemas() if tools is not None else None

    try:
        async with _resolve_anthropic_client(resolved, client=client) as anthropic_client:
            final_content: str | None = None

            for iteration in range(max_iterations + 1):
                allow_tools = anthropic_tools is not None and iteration < max_iterations
                request_kwargs: dict[str, Any] = {
                    "model": resolved.model,
                    "max_tokens": resolved.max_tokens,
                    "system": full_system_prompt,
                    "messages": list(messages),
                    "temperature": temperature,
                }
                if allow_tools:
                    request_kwargs["tools"] = anthropic_tools

                response = await _call_with_retry(
                    lambda kwargs=request_kwargs: anthropic_client.messages.create(**kwargs),
                    max_retries=max_retries,
                    base_delay=retry_base_delay,
                )
                llm_calls += 1
                in_tok, out_tok = _extract_usage_tokens(response)
                total_in_tokens += in_tok
                total_out_tokens += out_tok

                content_blocks = list(getattr(response, "content", None) or [])
                tool_use_blocks = [
                    b for b in content_blocks if getattr(b, "type", None) == "tool_use"
                ]

                if allow_tools and tool_use_blocks and tools is not None:
                    tool_calls_count += len(tool_use_blocks)
                    messages.append(
                        {
                            "role": "assistant",
                            "content": _serialize_anthropic_blocks(content_blocks),
                        }
                    )
                    tool_results = await _execute_anthropic_tool_uses(tool_use_blocks, tools)
                    if iteration == max_iterations - 1:
                        tool_results.append(
                            {
                                "type": "text",
                                "text": (
                                    "You have reached the maximum number of tool calls. "
                                    "Now return ONLY the final JSON object matching the schema."
                                ),
                            }
                        )
                    messages.append({"role": "user", "content": tool_results})
                    continue

                final_content = _extract_anthropic_text(content_blocks)
                messages.append({"role": "assistant", "content": final_content})
                break

            if final_content is None:
                raise RuntimeError(
                    "Anthropic agent loop exited without producing a final response."
                )

            last_error: ValidationError | None = None
            candidate_json = _extract_json_payload(final_content)

            for attempt in range(2):
                try:
                    return response_model.model_validate_json(candidate_json)
                except ValidationError as exc:
                    last_error = exc
                    if attempt == 1:
                        break

                    logger.warning(
                        "Structured output validation failed for %s on Anthropic "
                        "(retrying once): %s",
                        response_model.__name__,
                        exc,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON output failed strict Pydantic schema "
                                f"validation:\n{exc}\n\n"
                                "Fix all schema errors and respond ONLY with a valid JSON object "
                                "matching the schema."
                            ),
                        }
                    )
                    retry_msg_kwargs = {
                        "model": resolved.model,
                        "max_tokens": resolved.max_tokens,
                        "system": full_system_prompt,
                        "messages": list(messages),
                        "temperature": 0.0,
                    }
                    retry_response = await _call_with_retry(
                        lambda kwargs=retry_msg_kwargs: anthropic_client.messages.create(**kwargs),
                        max_retries=max_retries,
                        base_delay=retry_base_delay,
                    )
                    llm_calls += 1
                    in_tok, out_tok = _extract_usage_tokens(retry_response)
                    total_in_tokens += in_tok
                    total_out_tokens += out_tok
                    retry_blocks = list(getattr(retry_response, "content", None) or [])
                    candidate_json = _extract_json_payload(_extract_anthropic_text(retry_blocks))

            raise ValueError(
                f"Anthropic failed to produce valid {response_model.__name__} JSON after retry: "
                f"{last_error}"
            ) from last_error
    finally:
        if telemetry_sink is not None:
            telemetry_sink.append(
                AgentTelemetry(
                    stage=telemetry_stage or response_model.__name__,
                    provider=resolved.provider,
                    model=resolved.model,
                    duration_seconds=round(time.perf_counter() - started, 2),
                    llm_calls=llm_calls,
                    tool_calls=tool_calls_count,
                    input_tokens=total_in_tokens,
                    output_tokens=total_out_tokens,
                )
            )


async def run_agent_with_tools[T: BaseModel](
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    tools: ToolRegistry | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
    temperature: float = 0.1,
    telemetry_stage: str | None = None,
    telemetry_sink: list[AgentTelemetry] | None = None,
    trace_id: str | None = None,
) -> T:
    """Run an async LLM agent across any supported provider with bounded tool-calling.

    Automatically dispatches to Spark by Elenjical, Anthropic Messages API, Azure OpenAI,
    or any OpenAI-compatible endpoint (OpenAI/Codex, Gemini, DeepSeek, OpenRouter, Ollama,
    enterprise gateways) based on ``settings.resolve_llm_config()``.
    """
    cfg = settings or get_settings()
    resolved = cfg.resolve_llm_config()
    full_system_prompt = _build_system_prompt(system_prompt, response_model)

    if resolved.protocol == "anthropic":
        return await _run_anthropic_loop(
            resolved=resolved,
            full_system_prompt=full_system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            tools=tools,
            max_iterations=cfg.MAX_TOOL_ITERATIONS,
            temperature=temperature,
            client=client,
            max_retries=cfg.LLM_MAX_RETRIES,
            retry_base_delay=cfg.LLM_RETRY_BASE_DELAY,
            telemetry_stage=telemetry_stage,
            telemetry_sink=telemetry_sink,
        )

    return await _run_openai_loop(
        resolved=resolved,
        full_system_prompt=full_system_prompt,
        user_prompt=user_prompt,
        response_model=response_model,
        tools=tools,
        max_iterations=cfg.MAX_TOOL_ITERATIONS,
        temperature=temperature,
        client=client,
        max_retries=cfg.LLM_MAX_RETRIES,
        retry_base_delay=cfg.LLM_RETRY_BASE_DELAY,
        telemetry_stage=telemetry_stage,
        telemetry_sink=telemetry_sink,
        trace_id=trace_id,
    )
