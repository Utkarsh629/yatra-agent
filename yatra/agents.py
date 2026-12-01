"""The tool-calling loop shared by the Discovery and Planner agents. Hand-written, no agent framework."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


def run_tool_call(tools_by_name: dict[str, BaseTool], call: ToolCall) -> ToolMessage:
    """Run one tool call. Errors go back to the model as text so it can fix its arguments or
    give up gracefully; a failed tool never crashes the agent."""
    tool = tools_by_name.get(call["name"])
    if tool is None:
        return ToolMessage(f"Unknown tool {call['name']!r}.", tool_call_id=call["id"], status="error")
    try:
        return tool.invoke(call)  # given a whole ToolCall, a LangChain tool returns a ToolMessage
    except Exception as error:  # bad arguments (ValidationError), database down, ...
        logger.warning("Tool %s failed", call["name"], exc_info=True)
        return ToolMessage(f"Tool error: {error}", tool_call_id=call["id"], status="error")


def run_tool_agent(
    llm: BaseChatModel, tools: list[BaseTool], messages: list[AnyMessage], max_tool_calls: int
) -> list[AnyMessage]:
    """Let the model call tools until it stops asking or hits max_tool_calls.
    Returns the full conversation (input + model replies + tool results)."""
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
        if calls_made >= max_tool_calls:
            return messages
