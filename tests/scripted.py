"""A stand-in for Qwen that gives prepared replies, so each test controls what the model does."""

import itertools

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

STATION_5 = "platform-screen-doors-stn05"  # faulty
STATION_6 = "platform-screen-doors-stn06"  # healthy
DRAFT = {"title": "Platform doors not closing at Station 5", "severity": "high",
         "description": "3 of 24 platform doors are not closing in peak service. Procedure PSD-03, severity high."}
_ids = itertools.count()


class ScriptedModel(GenericFakeChatModel):
    seen: list = []  # the messages it was sent, one entry per call

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def model(*replies) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies), seen=[])


def calls(*requests) -> AIMessage:
    """One reply that asks for one or more tools."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{next(_ids)}"} for name, args in requests])


def status(service: str = STATION_5) -> AIMessage:
    return calls(("get_service_status", {"service_name": service}))


def search(query: str = "platform door does not close") -> AIMessage:
    return calls(("search_knowledge_base", {"query": query}))


def propose(**changes) -> AIMessage:
    return calls(("create_incident", {**DRAFT, **changes}))
