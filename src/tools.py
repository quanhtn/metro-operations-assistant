"""The three mock tools. Inputs and outputs are validated with Pydantic.

A tool raises TimeoutError or ConnectionError for faults worth retrying. Every other
outcome is a normal result that tells the agent what it knows and what to do next.
"""

import asyncio
import re
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .config import Settings
from .db import Database, now
from .search import KnowledgeBase, Record, fts_query, named_documents, words

LOCATION = re.compile(r"\b(station|stn|line)\.?\s*0*(\d+)\b", re.I)


ASK_LOCATION = ("The operator has not said where it is. Finish now by asking them which station or line they mean. "
                "Do not pick one yourself, even if only one is listed.")


def text(low: int, high: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=low, max_length=high)]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StatusInput(ToolInput):
    service_name: text(3, 120) = Field(
        description="Equipment and location in plain words, e.g. 'platform doors Station 5', or an exact service_name.")


class SearchInput(ToolInput):
    query: text(3, 300) = Field(description="The problem in plain words, or a document ID such as 'PSD-03'.")


class IncidentInput(ToolInput):
    title: text(5, 120) = Field(description="Short summary: what is faulty and where.")
    description: text(20, 2000) = Field(
        description="Current status with numbers, the effect, the procedure ID used and the reason for the severity.")
    severity: Literal["low", "medium", "high", "critical"]


class ServiceStatus(BaseModel):
    """What the monitoring system must return. Anything else is rejected."""

    service_name: str
    display_name: str
    status: Literal["operational", "degraded", "down"]
    details: str = Field(min_length=1)
    updated_at: datetime


class Incident(BaseModel):
    incident_id: str = Field(pattern=r"^INC-\d+$")
    title: str
    severity: Literal["low", "medium", "high", "critical"]
    created_at: datetime


def unavailable(reason: str, **details) -> dict:
    return {"result": "unavailable", **details, "reason": reason, "message": "This could not be read, so the "
            "answer is unknown. Unknown does not mean healthy. Tell the operator."}


class Tools:
    def __init__(self, db: Database, knowledge: KnowledgeBase, settings: Settings):
        self.db, self.knowledge, self.settings = db, knowledge, settings
        self._failed_once: set[str] = set()

    # get_service_status -------------------------------------------------------

    async def get_service_status(self, service_name: str, record: Record = lambda *a, **k: None,
                                 conversation: str | None = None) -> dict:
        """With `conversation`, read a status only for a location that was mentioned there."""
        found = self.find_service(StatusInput(service_name=service_name).service_name)
        if found["result"] == "found" and conversation is not None:
            number = re.search(r"\d+", found["services"][0]["location"]).group()
            if not re.search(rf"(?<!\d)0*{number}(?!\d)", conversation):  # the model chose the location itself
                found = {"result": "candidates", "services": found["services"], "message": ASK_LOCATION}
        record("service_match", phrase=service_name, result=found["result"],
               services=[s["service_name"] for s in found.get("services", [])])
        if found["result"] != "found":
            return found
        name = found["services"][0]["service_name"]
        async with asyncio.timeout(self.settings.tool_timeout_seconds):
            raw = await self._read_monitoring(name)
        try:
            status = ServiceStatus.model_validate(raw)
        except ValidationError as error:
            record("invalid_tool_output", tool="get_service_status", raw=raw,
                   errors=error.errors(include_url=False, include_context=False))
            return unavailable("invalid_data", service_name=name)
        return {"result": "found", **status.model_dump(mode="json")}

    def find_service(self, phrase: str) -> dict:
        """Find one service without guessing: the location must be named, and every word must match."""
        columns = "s.service_name, s.display_name, s.location"
        with self.db.connect() as db:
            exact = db.execute(f"SELECT {columns} FROM services s WHERE s.service_name=?", (phrase.lower(),)).fetchone()
            if exact:
                return {"result": "found", "services": [dict(exact)]}

            places = {f"{'Line' if kind.lower() == 'line' else 'Station'} {number}"
                      for kind, number in LOCATION.findall(phrase)}
            known = {r[0] for r in db.execute("SELECT DISTINCT location FROM services")}
            if places - known:
                missing = ", ".join(sorted(places - known))
                return {"result": "not_found", "message": f"No equipment is registered at {missing}. The status is "
                        "unknown, not healthy. Ask the operator to confirm the location."}

            where = f"s.location IN ({','.join('?' * len(places))})" if places else "1"
            join = "FROM services_fts JOIN services s USING (service_name) WHERE services_fts MATCH ? AND " + where
            terms = words(LOCATION.sub(" ", phrase))

            def match(operator: str) -> list[dict]:
                return [dict(r) for r in db.execute(f"SELECT {columns} {join} ORDER BY bm25(services_fts)",
                                                    (fts_query(terms, operator), *places))] if terms else []

            full = match("AND")
            if len(full) == 1 and places:
                return {"result": "found", "services": full}
            if places:
                options = full or [dict(r) for r in db.execute(
                    f"SELECT {columns} FROM services s WHERE {where} ORDER BY s.service_name", (*places,))]
            else:
                options = (full or match("OR"))[:5]
        if not options:
            return {"result": "not_found", "message": "No equipment matches. The status is unknown, not healthy. "
                    "Ask the operator what the equipment is and where it is."}
        if places:
            advice = ("No single match. If one of these is clearly what the operator means, call again with its exact service_name. "
                      "Otherwise ask the operator.")
        else:
            advice = ASK_LOCATION
        return {"result": "candidates", "services": options, "message": advice}

    async def _read_monitoring(self, name: str) -> dict:
        """The mock monitoring system, including its deliberate faults."""
        with self.db.connect() as db:
            row = dict(db.execute("SELECT * FROM services WHERE service_name=?", (name,)).fetchone())
        behaviour = row.pop("mock_behaviour")
        if behaviour == "timeout":
            await asyncio.sleep(self.settings.tool_timeout_seconds + 60)
        if behaviour == "flaky" and name not in self._failed_once:
            self._failed_once.add(name)
            raise ConnectionError("monitoring system closed the connection")
        self._failed_once.discard(name)
        if behaviour == "bad_data":
            return {"service_name": name, "status": "???", "details": None}
        return row

    # search_knowledge_base ----------------------------------------------------

    async def search_knowledge_base(self, query: str, record: Record = lambda *a, **k: None) -> dict:
        query = SearchInput(query=query).query
        with self.db.connect() as db:
            named = named_documents(db, query)
        found = {"procedure": [], "history": []}
        for document in named:
            found[document.pop("kind")].append(document)
        if not named:
            found = await self._search(query, record)
        if not found["procedure"] and not found["history"]:
            return {"result": "not_found", "message": "No matching procedure. Do not invent one. Tell the operator. If the "
                    "equipment is faulty, any draft must say 'no procedure found, severity is an estimate'."}
        # Search always returns its closest documents, and rerank scores do not separate good
        # matches from bad ones reliably, so the agent is told to check that a procedure fits.
        return {"result": "found", "procedures": found["procedure"], "history": found["history"], "message":
                "These are the closest matches. Use a procedure only if its 'Applies to' line fits the problem. If none "
                "fits, tell the operator that no procedure was found, and mark any severity as an estimate."}

    async def _search(self, query: str, record: Record) -> dict:
        """Full search, or keywords alone if the models are too slow."""
        late = False

        def record_in_time(kind: str, **data) -> None:
            if not late:  # a slow search cannot be stopped, but it must not write to the trace afterwards
                record(kind, **data)

        async def search(kind: str, limit: int, keywords_only: bool = False) -> list[dict]:
            return await asyncio.to_thread(self.knowledge.search, query, kind, limit,
                                           record if keywords_only else record_in_time, keywords_only)
        try:
            async with asyncio.timeout(self.settings.search_timeout_seconds):
                return {"procedure": await search("procedure", 2), "history": await search("history", 1)}
        except TimeoutError:
            late = True
            record("fallback", component="embedding and reranker", error="too slow")
            return {"procedure": await search("procedure", 2, True), "history": await search("history", 1, True)}

    # create_incident ----------------------------------------------------------

    async def create_incident(self, title: str, description: str, severity: str, *, idempotency_key: str,
                              run_id: str | None = None, approval_id: str | None = None) -> dict:
        """Create an incident once per idempotency key. Only the harness calls this, after approval."""
        draft = IncidentInput(title=title, description=description, severity=severity)
        async with asyncio.timeout(self.settings.tool_timeout_seconds):
            with self.db.connect() as db:
                db.execute("""INSERT INTO incidents (run_id, approval_id, idempotency_key, title, description,
                    severity, created_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT (idempotency_key) DO NOTHING""",
                    (run_id, approval_id, idempotency_key, draft.title, draft.description, draft.severity, now()))
                row = db.execute("SELECT * FROM incidents WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if self.settings.mock_incident_behaviour == "timeout_after_create":
                await asyncio.sleep(self.settings.tool_timeout_seconds + 60)
        incident = Incident(incident_id=f"INC-{1000 + row['number']}", **{
            k: row[k] for k in ("title", "severity", "created_at")})
        return {"result": "created", **incident.model_dump(mode="json"),
                "message": "The operator approved this incident and it now exists."}
