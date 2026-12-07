"""Sends every Claude API call, with retries, JSON extraction and token accounting.

Ported from the health pipeline's llm_client.py. The retry/backoff, JSON extraction
and token-accounting logic are preserved as-is. Three things changed:

1. BUG FIX, the health pipeline's local PRICING table had no Opus entry, so
   Opus calls were silently costed at Sonnet rates (the most expensive calls
   were the mispriced ones). Pricing now derives from cost_tracker's table,
   which is complete, so the two can no longer drift apart.

2. BUG FIX, compute_cost_summary() returned flat `total_cost_usd` keys while
   callers read `summary["total"]["cost_usd"]`, so cost lines silently printed
   nothing. The return value now carries both shapes.

3. The hardcoded `if step == "step4_tier1_screen"` mock chain is replaced by a
   registry. New steps get mocks by registering them, which is what makes this
   pipeline unit-testable without a patent source.

Stages never import `anthropic` directly. They call `call()`.
"""

import json
import re
import time
from typing import Any, Callable

import config
import cost_tracker
import step9_logger

# Above this ceiling the SDK rejects a non-streaming request outright, on the
# grounds that it could outlive the HTTP idle timeout. Streaming has no downside
# here, the call is still awaited to completion via get_final_message(), so the
# threshold only exists to avoid changing the transport for small calls.
STREAM_ABOVE_MAX_TOKENS = 16000

# Server-side search tool. The _20260209 variant adds dynamic filtering (results
# are filtered by code before entering the context) and is supported on the
# Sonnet 4.6 / Opus 4.6+ generation this pipeline runs on. The health pipeline's
# copy still names web_search_20250305, which is the older basic variant.
WEB_SEARCH_TOOL = "web_search_20260209"

# Anthropic bills web search per request, not per token: $10 per 1,000 searches.
WEB_SEARCH_COST_PER_SEARCH = 10.0 / 1000

# Token tracking (module-level accumulator, reset per run)

_token_log: list[dict] = []


def reset_token_log() -> None:
    global _token_log
    _token_log = []


def get_token_log() -> list[dict]:
    return list(_token_log)


def _standard_pricing(model: str) -> dict:
    """Standard (non-batch) price per million tokens.

    cost_tracker holds batch pricing, which is the 50% discounted rate, and is
    the only complete table in the codebase. Deriving standard pricing from it
    keeps one source of truth. If the fork ever runs via the Batch API, call
    cost_tracker._get_pricing() directly instead of doubling.
    """
    batch = cost_tracker._get_pricing(model)
    return {"input": batch["input"] * 2, "output": batch["output"] * 2}


def compute_cost_summary() -> dict:
    """Cost breakdown by stage and model."""
    by_step: dict[str, dict] = {}
    total_in = total_out = 0
    total_cost = 0.0

    total_searches = 0
    for entry in _token_log:
        step = entry["step"]
        model = entry["model"]
        i_tok = entry["input_tokens"]
        o_tok = entry["output_tokens"]
        searches = entry.get("web_searches", 0) or 0
        p = _standard_pricing(model)
        cost = (
            i_tok * p["input"] + o_tok * p["output"]
        ) / 1_000_000 + searches * WEB_SEARCH_COST_PER_SEARCH

        if step not in by_step:
            by_step[step] = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "web_searches": 0,
                "cost_usd": 0.0,
                "model": model,
            }
        by_step[step]["calls"] += 1
        by_step[step]["input_tokens"] += i_tok
        by_step[step]["output_tokens"] += o_tok
        by_step[step]["web_searches"] += searches
        by_step[step]["cost_usd"] += cost
        total_in += i_tok
        total_out += o_tok
        total_searches += searches
        total_cost += cost

    return {
        "by_step": {
            k: {**v, "cost_usd": round(v["cost_usd"], 4)} for k, v in by_step.items()
        },
        # Flat keys, the shape the health pipeline's own code used.
        "total_calls": len(_token_log),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_web_searches": total_searches,
        "total_cost_usd": round(total_cost, 4),
        # Nested key, the shape callers actually reached for. Both are served
        # so neither convention silently yields nothing.
        "total": {
            "calls": len(_token_log),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "web_searches": total_searches,
            "cost_usd": round(total_cost, 4),
        },
    }


# Mock registry, replaces the health pipeline's hardcoded step name chain

# step name -> callable(step=..., challenge_id=..., candidate_id=..., user_prompt=...) -> dict
_MOCK_REGISTRY: dict[str, Callable[..., dict]] = {}


def register_mock(step: str, fn: Callable[..., dict]) -> None:
    """Register a DRY_RUN response builder for a stage."""
    _MOCK_REGISTRY[step] = fn


def clear_mocks() -> None:
    _MOCK_REGISTRY.clear()


def has_mock(step: str) -> bool:
    return step in _MOCK_REGISTRY


# Public API


def call(
    *,
    step: str,
    challenge_id: str,
    candidate_id: str | None,
    stage: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.1,
    expect_json: bool = True,
    web_search: bool = False,
    web_search_max_uses: int | None = None,
    web_search_allowed_domains: list[str] | None = None,
    web_search_blocked_domains: list[str] | None = None,
) -> dict[str, Any]:
    """
    Call Claude and return a parsed dict.

    expect_json=False returns {"text": <raw response>} without JSON parsing,
    which Stage 8 needs because a proposal is prose, not a JSON object.

    web_search=True attaches Anthropic's server-side search tool. The gate's
    commercialisation check needs it: whether a mechanism is sold as a named
    product today is not in any model's weights, and guessing at it would
    disqualify candidates on a hallucinated product name.

    The domain lists are the cheapest quality control available, because they
    act before results enter the context rather than after: a page that is never
    retrieved costs nothing and cannot be cited. Pass one list or the other; the
    API rejects both together.

    In DRY_RUN mode returns the registered mock for `step`.
    Raises RuntimeError after exhausting retries.
    """
    if config.DRY_RUN:
        return _dry_run_call(
            step=step,
            challenge_id=challenge_id,
            candidate_id=candidate_id,
            stage=stage,
            model=model,
            user_prompt=user_prompt,
        )

    return _live_call(
        step=step,
        challenge_id=challenge_id,
        candidate_id=candidate_id,
        stage=stage,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        expect_json=expect_json,
        web_search=web_search,
        web_search_max_uses=web_search_max_uses,
        web_search_allowed_domains=web_search_allowed_domains,
        web_search_blocked_domains=web_search_blocked_domains,
    )


# Live call, logic carried over from the health pipeline unchanged


def _live_call(
    *,
    step,
    challenge_id,
    candidate_id,
    stage,
    model,
    system_prompt,
    user_prompt,
    max_tokens,
    temperature,
    expect_json,
    web_search: bool = False,
    web_search_max_uses: int | None = None,
    web_search_allowed_domains: list[str] | None = None,
    web_search_blocked_domains: list[str] | None = None,
) -> dict[str, Any]:
    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    last_error = None
    for attempt in range(config.LLM_MAX_RETRIES):
        try:
            t0 = time.monotonic()
            messages = [{"role": "user", "content": user_prompt}]
            kwargs = dict(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=messages,
            )
            if web_search:
                if web_search_allowed_domains and web_search_blocked_domains:
                    raise ValueError(
                        "web search accepts allowed_domains or blocked_domains, "
                        "never both; the API rejects the pair"
                    )
                tool = {
                    "type": WEB_SEARCH_TOOL,
                    "name": "web_search",
                    "max_uses": (web_search_max_uses or config.WEB_SEARCH_MAX_USES),
                }
                if web_search_allowed_domains:
                    tool["allowed_domains"] = web_search_allowed_domains
                elif web_search_blocked_domains:
                    tool["blocked_domains"] = web_search_blocked_domains
                kwargs["tools"] = [tool]

            searches = 0
            # Search results from every turn, not just the last. The loop below
            # rebinds `response` on each resume, so a search that ran before a
            # pause_turn would otherwise be missing from the citation allowlist
            # and its perfectly real results would be rejected as invented.
            all_blocks: list = []
            # A server-side tool loop that hits its iteration cap returns
            # stop_reason="pause_turn" rather than finishing. Re-sending the
            # conversation resumes it; treating a pause as a final answer would
            # read as "the model found nothing", which for the commercialisation
            # check means clearing a candidate that was never actually searched.
            for _ in range(config.WEB_SEARCH_MAX_RESUMES + 1):
                # The SDK refuses a non-streaming request whose max_tokens implies
                # it could outlast the HTTP idle timeout, so a large ceiling must
                # be streamed. Raising TIER_B_MAX_TOKENS to fit a Tier B response
                # that had been silently truncating is what surfaced this.
                if max_tokens >= STREAM_ABOVE_MAX_TOKENS:
                    with client.messages.stream(**kwargs) as stream:
                        response = stream.get_final_message()
                else:
                    response = client.messages.create(**kwargs)
                searches += _search_count(response)
                all_blocks.extend(response.content or [])
                if response.stop_reason != "pause_turn":
                    break
                messages = messages + [
                    {"role": "assistant", "content": response.content}
                ]
                kwargs["messages"] = messages

            latency_ms = int((time.monotonic() - t0) * 1000)
            if not response.content:
                raise ValueError(
                    f"API returned empty content list "
                    f"(stop_reason={response.stop_reason!r}) "
                    f"for step={step} challenge={challenge_id}"
                )
            # With a search tool attached the response interleaves text,
            # server_tool_use and web_search_tool_result blocks, so content[0] is
            # often the model's preamble rather than its answer. Join every text
            # block instead of indexing the first.
            response_text = _all_text(response.content)
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            parsed = (
                _parse_json_response(response_text)
                if expect_json
                else {"text": response_text}
            )
            if web_search:
                # Surfaced on the result so a caller can distinguish "searched
                # and found nothing" from "the search itself failed".
                parsed["_web_searches"] = searches
                parsed["_search_errors"] = search_errors(all_blocks)
                # The allowlist a caller checks citations against.
                parsed["_web_results"] = web_results(all_blocks)

            _token_log.append(
                {
                    "step": step,
                    "challenge_id": challenge_id,
                    "candidate_id": candidate_id,
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                    # Searches are billed per request, not per token, so a cost
                    # summary that only sums tokens under-reports a search-enabled
                    # step by however many searches it ran.
                    "web_searches": searches,
                }
            )

            try:
                step9_logger.get_logger().log_call(
                    step=step,
                    need_id=challenge_id,
                    patent_id=candidate_id,
                    pipeline_tier=stage,
                    model=model,
                    prompt=user_prompt,
                    response_text=response_text,
                    verdict=parsed.get("verdict"),
                    citations_used=_extract_citations(parsed),
                    flags=[],
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    dry_run=False,
                )
            except RuntimeError:
                pass  # Logger not initialised, standalone stage test

            return parsed

        except anthropic.RateLimitError as e:
            last_error = e
            wait = config.LLM_RETRY_BASE_SEC ** (attempt + 2)
            print(
                f"  [llm_client] RateLimitError (attempt {attempt + 1}/"
                f"{config.LLM_MAX_RETRIES}). Waiting {wait:.0f}s..."
            )
            time.sleep(wait)

        except anthropic.BadRequestError as e:
            err_msg = str(e).lower()
            if "context" in err_msg or "too long" in err_msg or "maximum" in err_msg:
                raise RuntimeError(
                    f"Context window exceeded. step={step} challenge={challenge_id}. "
                    f"Error: {e}"
                ) from e
            last_error = e
            if attempt < config.LLM_MAX_RETRIES - 1:
                time.sleep(config.LLM_RETRY_BASE_SEC ** (attempt + 1))

        except Exception as e:  # noqa: BLE001
            last_error = e
            if attempt < config.LLM_MAX_RETRIES - 1:
                sleep_sec = config.LLM_RETRY_BASE_SEC ** (attempt + 1)
                print(
                    f"  [llm_client] attempt {attempt + 1} failed: {e}. "
                    f"Retrying in {sleep_sec:.0f}s..."
                )
                time.sleep(sleep_sec)

    raise RuntimeError(
        f"LLM call failed after {config.LLM_MAX_RETRIES} attempts. "
        f"step={step} challenge={challenge_id}. Last error: {last_error}"
    )


# DRY_RUN


def _dry_run_call(
    *, step, challenge_id, candidate_id, stage, model, user_prompt
) -> dict:
    builder = _MOCK_REGISTRY.get(step)
    if builder is None:
        raise RuntimeError(
            f"DRY_RUN: no mock registered for step={step!r}. "
            f"Register one with llm_client.register_mock({step!r}, fn). "
            f"Registered: {sorted(_MOCK_REGISTRY)}"
        )

    mock = builder(
        step=step,
        challenge_id=challenge_id,
        candidate_id=candidate_id,
        user_prompt=user_prompt,
    )

    try:
        step9_logger.get_logger().log_call(
            step=step,
            need_id=challenge_id,
            patent_id=candidate_id,
            pipeline_tier=stage,
            model=model,
            prompt=user_prompt,
            response_text=json.dumps(mock)[:4000],
            verdict=mock.get("verdict"),
            citations_used=[],
            flags=["dry_run"],
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
            dry_run=True,
        )
    except RuntimeError:
        pass

    return mock


# Helpers, carried over from the health pipeline


def _all_text(content_blocks: Any) -> str:
    """
    Join every text block in a response.

    Without a tool attached the first block is the answer and this is a no-op.
    With web search the response interleaves the model's preamble, its
    server_tool_use calls and the search results, so reading content[0] returns
    "I'll search for that" instead of the verdict.
    """
    parts = []
    for block in content_blocks or []:
        if getattr(block, "type", None) == "text" and getattr(block, "text", ""):
            parts.append(block.text)
    return "\n".join(parts)


def _search_count(response: Any) -> int:
    """How many web searches the API actually ran, for cost accounting."""
    usage = getattr(response, "usage", None)
    server = getattr(usage, "server_tool_use", None) if usage else None
    return int(getattr(server, "web_search_requests", 0) or 0) if server else 0


def web_results(content_blocks: Any) -> list[dict]:
    """
    The pages a server-side search actually returned.

    Counted and then discarded until now, which was fine while the only caller
    asked a yes/no question. A caller that lets the model CITE what it found
    needs the results themselves: a citation is trustworthy exactly when it can
    be checked against the pages the search really returned, and without that
    list a URL in the response is indistinguishable from one the model composed.
    """
    out = []
    for block in content_blocks or []:
        if getattr(block, "type", None) != "web_search_tool_result":
            continue
        content = getattr(block, "content", None)
        if not isinstance(content, list):
            continue  # an error object, not a result list
        for item in content:
            url = getattr(item, "url", None)
            if url:
                out.append(
                    {
                        "url": url,
                        "title": getattr(item, "title", "") or "",
                        "page_age": getattr(item, "page_age", None),
                    }
                )
    return out


def search_errors(content_blocks: Any) -> list[str]:
    """
    Error codes from any failed search.

    Search failures arrive as HTTP 200 with an error object in place of the
    result list, so nothing raises and a failed search otherwise looks exactly
    like a search that found nothing. For the commercialisation check those mean
    opposite things, so the caller has to be able to tell them apart.
    """
    errors = []
    for block in content_blocks or []:
        if getattr(block, "type", None) != "web_search_tool_result":
            continue
        content = getattr(block, "content", None)
        # Success is a list of results; failure is a single error object.
        if isinstance(content, list):
            continue
        code = getattr(content, "error_code", None)
        if code:
            errors.append(str(code))
    return errors


def _parse_json_response(text: str) -> dict[str, Any]:
    """Extract the first JSON object or array from LLM response text."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw_response": text, "_parse_error": True}


_CITATION_KEYS = (
    "supporting_quote",
    "claim_reference",
    "evidence_quote",
    "supporting_evidence",
    "precedent",
    "source_quote",
)


def _extract_citations(parsed: Any) -> list[str]:
    acc: list[str] = []
    _walk(parsed, acc)
    return acc


def _walk(obj: Any, acc: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _CITATION_KEYS and isinstance(v, str) and v:
                acc.append(v)
            else:
                _walk(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _walk(item, acc)
