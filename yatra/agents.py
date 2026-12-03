"""The tool-calling loop shared by the Discovery and Planner agents. Hand-written, no agent framework."""

import logging
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from yatra.llm import FALLBACK_ERRORS, PROVIDER_FALLBACK, invoke_with_feedback, is_bad_generation, log_failure, structured
from yatra.progress import report

logger = logging.getLogger(__name__)

FINAL_ATTEMPTS = 2  # structured final answer: first try + one retry on an unusable reply


def run_tool_call(tools_by_name: dict[str, BaseTool], call: ToolCall) -> ToolMessage:
    """Run one tool call. Errors go back to the model as text so it can fix its arguments or
    give up gracefully; a failed tool never crashes the agent."""
    tool = tools_by_name.get(call["name"])
    if tool is None:
        return ToolMessage(f"Unknown tool {call['name']!r}.", tool_call_id=call["id"], status="error")
    report({"tool": call["name"], "args": call["args"]})  # events.py turns it into a progress step
    try:
        return tool.invoke(call)  # given a whole ToolCall, a LangChain tool returns a ToolMessage
    except Exception as error:  # bad arguments (ValidationError), database down, ...
        log_failure(logger, f"Tool {call['name']} failed", error)
        return ToolMessage(f"Tool error: {error}", tool_call_id=call["id"], status="error")


# Called with the conversation so far; True = the tool results are enough to write the final answer.
Enough = Callable[[list[AnyMessage]], bool]


def run_tool_agent(
    llm: BaseChatModel, tools: list[BaseTool], messages: list[AnyMessage], max_tool_calls: int,
    enough: Enough | None = None,
) -> list[AnyMessage]:
    """Let the model call tools until it stops asking, hits max_tool_calls, or enough() says the
    results are sufficient. Returns the full conversation (input + model replies + tool results).
    enough() saves a call: without it, the model needs one more turn just to say "done"."""
    tools_by_name = {tool.name: tool for tool in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages = list(messages)  # copy: don't change the caller's list
    calls_made = 0

    while True:
        reply: AIMessage = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:  # the model answered without asking for a tool: done
            return messages

        # The API requires an answer to every tool call, so calls over the cap get an error answer.
        for call in reply.tool_calls:
            if calls_made < max_tool_calls:
                messages.append(run_tool_call(tools_by_name, call))
                calls_made += 1
            else:
                messages.append(ToolMessage(
                    "Tool call limit reached; use the results you already have.",
                    tool_call_id=call["id"], status="error",
                ))

        # Every pass through the loop with tool calls uses up at least one call, so this always ends.
        if calls_made >= max_tool_calls or (enough is not None and enough(messages)):
            return messages


# [S: BaseModel] is Python 3.12 generic syntax: S is "some Pydantic model class", and the result has
# that same type (pass DiscoveryResult, get DiscoveryResult back), like <S extends BaseModel> in Java.
def run_agent_to_schema[S: BaseModel](
    provider: str, llm: BaseChatModel, tools: list[BaseTool], prompt: list[AnyMessage],
    max_tool_calls: int, schema: type[S], final_ask: str, enough: Enough | None = None,
    complete: Callable[[list[AnyMessage]], list[AnyMessage]] | None = None,
) -> tuple[list[AnyMessage], S | None]:
    """One full agent run on one model: the tool loop, then a structured final answer.
    complete(conversation): messages to add after the tool loop, before the final answer.
    The final answer uses the same model (no per-call fallback), so providers never mix in one run.
    Returns (conversation, result); result is None if the model's answer stayed unusable."""
    # No tools (e.g. the Planner without an origin): skip the loop, go straight to the answer.
    conversation = run_tool_agent(llm, tools, prompt, max_tool_calls, enough) if tools else list(prompt)
    if complete is not None:
        conversation += complete(conversation)
    try:
        return conversation, invoke_with_feedback(
            structured(provider, llm, schema), [*conversation, HumanMessage(final_ask)], FINAL_ATTEMPTS,
        )
    except Exception as error:
        if not is_bad_generation(error):
            raise  # rate limits etc. reach run_with_fallback, which restarts on the next provider
        # The error's first line is logged; LOG_LEVEL=DEBUG shows the full provider text to diagnose it.
        log_failure(logger, f"{schema.__name__} final answer unusable after {FINAL_ATTEMPTS} attempts", error)
        return conversation, None


def run_with_fallback[T](models: dict[str, BaseChatModel], run: Callable[[str, BaseChatModel], T]) -> T:
    """Whole-run fallback: call run(provider, model) on each model in order. If a provider is
    unavailable (FALLBACK_ERRORS), restart from scratch on the next one, so Groq never sees
    Gemini's content blocks or thought signatures. Any other error surfaces at once."""
    if not models:
        raise ValueError("No models to run on.")
    providers = list(models.items())  # [(provider, model), ...]
    for attempt, (provider, llm) in enumerate(providers, start=1):
        try:
            return run(provider, llm)
        except FALLBACK_ERRORS as error:
            if attempt == len(providers):
                raise  # no provider left
            log_failure(logger, PROVIDER_FALLBACK.format(provider=provider), error)
    raise AssertionError("unreachable: the loop returns or raises")
