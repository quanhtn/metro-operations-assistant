"""The LangChain agent: prompt, tools and the middleware that keeps it under control.

The model only proposes. Every reply is checked here before anything runs, and
create_incident can run only from a draft that the operator approved.
"""

import json
import time
from dataclasses import dataclass
from typing import NotRequired

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
    hook_config,
)
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.runtime import get_runtime
from ollama import ResponseError
from pydantic import ValidationError

from .config import Settings
from .search import Record
from .tools import IncidentInput, SearchInput, StatusInput, Tools, unavailable

SYSTEM_PROMPT = """\
You assist operators in a metro control centre.

Base every statement about equipment on a tool result from this request. Statuses change, so check again \
even if an earlier answer in this conversation mentions one. A status you could not read is unknown, not healthy.

When equipment is faulty, find the procedure for that fault and follow it, including its severity and its \
advice on whether to raise an incident. Calling create_incident is the only way to propose one: writing about it in \
your answer does nothing. The operator reviews the draft before anything is created, so do not ask for permission \
first. When equipment is healthy, do not propose an incident.

If you do not know which equipment or location the operator means, ask. Finish with a short plain answer: what \
you found, which procedure applies, and what was done."""

# Small models often answer too early: they describe a procedure they never read, or say that an incident was
# proposed without calling the tool. The harness then sends the answer back, once for each gap.
CHECK_PROCEDURE = """\
Automatic check, not from the operator: a status shows a fault, but you have not looked up its procedure. Call \
search_knowledge_base before you answer."""
CHECK_PROPOSAL = """\
Automatic check, not from the operator: statuses show faults in {faults}, and you have proposed {proposals} incident(s). \
Nothing else exists. For each fault without one: if its procedure says to raise an incident, or no procedure fits, call \
create_incident now. If the procedure says not to, answer again and explain that."""

INPUTS = {"get_service_status": StatusInput, "search_knowledge_base": SearchInput, "create_incident": IncidentInput}
RETRYABLE = (TimeoutError, ConnectionError)


@dataclass
class RunContext:
    """What the harness passes to one stretch of a run. The model never sees it."""

    run_id: str
    record: Record
    conversation: str = ""  # what the operator and the agent said, without tool results
    rejections: int = 0
    approval: dict | None = None  # the approval that resumed this run: id and saved draft


class MalformedReplies(Exception):
    """The model kept sending replies that cannot be used."""


class IncidentUnconfirmed(Exception):
    """An approved incident was sent, but the incident system never confirmed it."""


class GuardState(AgentState):
    malformed_replies: NotRequired[int]
    proposals: NotRequired[int]  # valid drafts sent to the operator
    reminders_sent: NotRequired[list[str]]


class GuardMiddleware(AgentMiddleware):
    """Checks every model reply before its tools can run, and traces each model and tool call."""

    state_schema = GuardState

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings

    async def awrap_model_call(self, request, handler):
        record, started = request.runtime.context.record, time.perf_counter()
        try:
            response = await handler(request)
        except ResponseError as error:
            # Ollama answers with an error when it cannot parse the model's tool call.
            if "pars" not in str(error).lower():
                raise
            response = ModelResponse(result=[AIMessage(content="", invalid_tool_calls=[
                {"name": None, "args": None, "id": None, "error": str(error), "type": "invalid_tool_call"}])])
        reply = response.result[-1]
        record("model_reply", duration_ms=elapsed(started), content=reply.text,
               reasoning=reply.additional_kwargs.get("reasoning_content"), usage=reply.usage_metadata,
               tool_calls=[{"name": c["name"], "args": c["args"]} for c in reply.tool_calls])
        return response

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state, runtime):
        reply = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
        context, malformed, refused, drafts = runtime.context, {}, {}, 0
        for call in reply.tool_calls:
            if problem := input_problem(call):
                malformed[call["id"]] = problem
            elif call["name"] == "create_incident":
                drafts += 1
                if context.rejections >= self.settings.max_rejections:
                    refused[call["id"]] = ("Not allowed: the operator has rejected the maximum number of drafts. "
                                           "Finish with an answer and no incident.")
                elif not status_was_checked(state["messages"]):
                    refused[call["id"]] = ("Not proposed: no status was read in this request. Call get_service_status, wait "
                                           "for its result, and write the draft from it.")
                elif drafts > 1:
                    refused[call["id"]] = "Not proposed: propose one incident at a time."
        unusable = bool(reply.invalid_tool_calls) or not (reply.tool_calls or reply.text.strip())

        if not malformed and not unusable:
            count = 0
        else:
            count = state.get("malformed_replies", 0) + 1
            context.record("malformed_reply", in_a_row=count, problems=list(malformed.values())
                           or [c.get("error") for c in reply.invalid_tool_calls] or ["empty reply"])
            if count >= self.settings.max_malformed_replies:
                raise MalformedReplies
        if refused:
            context.record("proposal_refused", reasons=list(refused.values()))

        proposals = state.get("proposals", 0) + any(
            c["name"] == "create_incident" and c["id"] not in {**malformed, **refused} for c in reply.tool_calls)
        update = {"malformed_replies": count, "proposals": proposals, "messages": [
            ToolMessage(content=problem, tool_call_id=call_id, status="error")
            for call_id, problem in {**malformed, **refused}.items()]}
        if unusable and not reply.tool_calls:
            update["messages"] = [HumanMessage("Your last reply was empty or had a tool call that could not be read. "
                                               "Call a tool correctly or give your final answer.")]
            update["jump_to"] = "model"
        elif not reply.tool_calls and context.rejections < self.settings.max_rejections:
            sent = state.get("reminders_sent", [])
            gap, reminder = unfinished(state["messages"], proposals)
            if gap and gap not in sent:
                context.record("answer_sent_back", reason=gap)
                update |= {"reminders_sent": [*sent, gap], "jump_to": "model", "messages": [HumanMessage(reminder)]}
        return update

    async def awrap_tool_call(self, request, handler):
        """Runs once per attempt, because the retry middleware sits outside it."""
        record, started = request.runtime.context.record, time.perf_counter()
        name, args = request.tool_call["name"], request.tool_call["args"]
        try:
            result = await handler(request)
        except Exception as error:
            record("tool_error", duration_ms=elapsed(started), tool=name, args=args, error=repr(error))
            raise
        record("tool_result", duration_ms=elapsed(started), tool=name, args=args, result=result.content)
        return result


class IncidentRetryMiddleware(ToolRetryMiddleware):
    """A second retry policy. LangChain needs each middleware in an agent to have its own name."""


def elapsed(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def input_problem(call: dict) -> str | None:
    """Why this tool call cannot run, in words the model can act on."""
    schema = INPUTS.get(call["name"])
    if schema is None:
        return f"There is no tool named {call['name']!r}. Available tools: {', '.join(INPUTS)}."
    try:
        schema.model_validate(call["args"])
    except ValidationError as error:
        details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors())
        return f"Invalid input for {call['name']}. {details}. Correct it and call the tool again."
    return None


def results_of(messages: list, tool_name: str) -> list[dict]:
    """Results of one tool in this run. LangChain's own error messages are plain text, not results."""
    results = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == tool_name:
            try:
                results.append(json.loads(message.content))
            except json.JSONDecodeError:
                continue
    return results


def status_was_checked(messages: list) -> bool:
    """A draft needs a status from this run. An unreadable status counts, because the fault may still be real."""
    return any(r["result"] in ("found", "unavailable") for r in results_of(messages, "get_service_status"))


def unfinished(messages: list, proposals: int) -> tuple[str | None, str]:
    """What an answer skipped, judged from the tools used and not from its wording."""
    faults = sorted({r["display_name"] for r in results_of(messages, "get_service_status")
                     if r.get("status") in ("degraded", "down")})
    if proposals >= len(faults):
        return None, ""
    if not results_of(messages, "search_knowledge_base"):
        return "procedure not checked", CHECK_PROCEDURE
    return f"{len(faults)} faults, {proposals} proposed", CHECK_PROPOSAL.format(
        faults="; ".join(faults), proposals=proposals)


def needs_approval(request) -> bool:
    """A draft that the guard already answered with an error must not reach the operator."""
    answered = {m.tool_call_id for m in request.state["messages"] if isinstance(m, ToolMessage)}
    return request.tool_call["id"] not in answered


def give_up_reading(error: Exception) -> str:
    return json.dumps(unavailable("timeout" if isinstance(error, TimeoutError) else "connection_error"))


def give_up_creating(error: Exception) -> str:
    raise IncidentUnconfirmed from error


def make_tools(tools: Tools) -> list:
    @tool(args_schema=StatusInput)
    async def get_service_status(service_name: str) -> dict:
        """Read the live status of one piece of equipment. Returns 'candidates' if the words match several."""
        context = get_runtime(RunContext).context
        return await tools.get_service_status(service_name, context.record, context.conversation)

    @tool(args_schema=SearchInput)
    async def search_knowledge_base(query: str) -> dict:
        """Search fault procedures and past delay statistics. Describe the fault that the status shows."""
        return await tools.search_knowledge_base(query, get_runtime(RunContext).context.record)

    @tool(args_schema=IncidentInput)
    async def create_incident(title: str, description: str, severity: str) -> dict:
        """Propose an incident. The operator approves or rejects the draft before it is created."""
        context = get_runtime(RunContext).context
        if context.approval is None:
            raise PermissionError("create_incident was reached without an approval")
        # Run the saved draft that the operator read, not the arguments held in the agent's state.
        approval_id = context.approval["id"]
        result = await tools.create_incident(
            **context.approval["draft"], idempotency_key=approval_id, run_id=context.run_id, approval_id=approval_id)
        with tools.db.connect() as db:
            db.execute("UPDATE approvals SET incident_id=? WHERE id=?", (result["incident_id"], approval_id))
        return result

    return [get_service_status, search_knowledge_base, create_incident]


def build_agent(model, tools: Tools, settings: Settings, checkpointer):
    retry = {"max_retries": settings.tool_retries, "initial_delay": settings.retry_delay_seconds, "retry_on": RETRYABLE}
    return create_agent(
        model, make_tools(tools), system_prompt=SYSTEM_PROMPT, context_schema=RunContext, checkpointer=checkpointer,
        # After a model reply these run from last to first: count it, check it, then ask the operator.
        # Around a tool call they run from first to last: retry on the outside, trace each attempt inside.
        middleware=[
            HumanInTheLoopMiddleware({"create_incident": {
                "allowed_decisions": ["approve", "reject"], "when": needs_approval}}),
            ToolRetryMiddleware(tools=["get_service_status", "search_knowledge_base"],
                                on_failure=give_up_reading, **retry),
            IncidentRetryMiddleware(tools=["create_incident"], on_failure=give_up_creating, **retry),
            GuardMiddleware(settings),
            # Thread limits, because run limits start again when a paused run resumes.
            ToolCallLimitMiddleware(thread_limit=settings.max_tool_calls, exit_behavior="error"),
            ModelCallLimitMiddleware(thread_limit=settings.max_model_calls, exit_behavior="error"),
        ])
