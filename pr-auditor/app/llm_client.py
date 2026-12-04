"""Async LLM client wrapper supporting bounded tool-calling and strict Pydantic v2 JSON outputs."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.tools import ToolRegistry

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _extract_json_payload(raw_content: str) -> str:
    """Strip optional markdown code fences around a JSON payload."""
    stripped = raw_content.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


@asynccontextmanager
async def _resolve_openai_client(
    settings: Settings,
    client: AsyncOpenAI | None = None,
) -> AsyncIterator[AsyncOpenAI]:
    """Yield an injected AsyncOpenAI client or manage a scoped one from settings."""
    if client is not None:
        yield client
        return

    if not settings.LLM_API_KEY:
        raise ValueError(
            "LLM_API_KEY is not configured. Set LLM_API_KEY in your environment or .env file."
        )

    async with AsyncOpenAI(
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
    ) as managed_client:
        yield managed_client


async def _execute_tool_calls(
    tool_calls: list[Any],
    tools: ToolRegistry,
) -> list[dict[str, Any]]:
    """Run all requested tool calls concurrently and format OpenAI tool-role messages."""

    async def _run_one(tc: Any) -> dict[str, Any]:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        try:
            parsed_args = json.loads(raw_args)
            if not isinstance(parsed_args, dict):
                raise ValueError("Tool arguments must decode to a JSON object.")
        except (json.JSONDecodeError, ValueError) as exc:
            content = f"Invalid JSON arguments for tool {fn_name!r}: {exc}"
            return {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": content,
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


async def run_agent_with_tools[T: BaseModel](
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    tools: ToolRegistry | None = None,
    settings: Settings | None = None,
    client: AsyncOpenAI | None = None,
    temperature: float = 0.1,
) -> T:
    """Run an async LLM agent with bounded tool-calling and strict structured JSON validation.

    Executes up to ``MAX_TOOL_ITERATIONS`` tool-calling rounds concurrently via
    ``asyncio.gather`` and validates the final assistant payload against ``response_model``
    with 1 automatic retry if JSON or schema validation fails.
    """
    cfg = settings or get_settings()
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)

    full_system_prompt = (
        f"{system_prompt.strip()}\n\n"
        "STRICT OUTPUT REQUIREMENT:\n"
        "When you are ready to provide your final answer (without calling further tools), "
        "respond ONLY with a single valid JSON object conforming strictly to this JSON Schema "
        "(no prose, no markdown outside JSON):\n"
        f"{schema_json}"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": full_system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    openai_tools = tools.get_openai_schemas() if tools is not None else None
    max_iterations = cfg.MAX_TOOL_ITERATIONS

    async with _resolve_openai_client(cfg, client=client) as openai_client:
        final_content: str | None = None

        for iteration in range(max_iterations + 1):
            allow_tools = openai_tools is not None and iteration < max_iterations
            request_kwargs: dict[str, Any] = {
                "model": cfg.LLM_MODEL,
                "messages": messages,
                "temperature": temperature,
            }
            if allow_tools:
                request_kwargs["tools"] = openai_tools
                request_kwargs["tool_choice"] = "auto"
            else:
                request_kwargs["response_format"] = {"type": "json_object"}

            response = await openai_client.chat.completions.create(**request_kwargs)
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []

            if allow_tools and tool_calls and tools is not None:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                messages.append(assistant_msg)
                tool_messages = await _execute_tool_calls(tool_calls, tools)
                messages.extend(tool_messages)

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

        # Validate structured JSON with 1 automatic self-correction retry on failure.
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
                            "Your previous JSON output failed strict Pydantic schema validation:\n"
                            f"{exc}\n\n"
                            "Fix all schema errors and respond ONLY with a valid JSON object "
                            "matching the schema."
                        ),
                    }
                )
                retry_response = await openai_client.chat.completions.create(
                    model=cfg.LLM_MODEL,
                    messages=messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                retry_content = retry_response.choices[0].message.content or ""
                candidate_json = _extract_json_payload(retry_content)

        raise ValueError(
            f"LLM failed to produce valid {response_model.__name__} JSON after retry: {last_error}"
        ) from last_error
