"""The HTTP API and the web page."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .db import Database, only_one_server
from .harness import Conflict, Harness, NotFound
from .search import FlashReranker, KnowledgeBase, OllamaEmbedder
from .tools import Tools, text

log = logging.getLogger("metro")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: text(1, 2000) = Field(examples=["Platform doors at Station 5 aren't closing properly."])
    session_id: str | None = Field(None, description="Leave out to start a new session.")


class ChatAccepted(BaseModel):
    session_id: str
    run_id: str
    status: str


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approval_id: str = Field(description="The draft you read. A newer draft needs its own decision.")
    decision: Literal["approved", "rejected"]
    note: text(0, 500) = Field("", description="On a rejection, the agent reads this.")


class DecisionAccepted(BaseModel):
    run_id: str
    status: str


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                 "level": record.levelname, "event": record.getMessage(), **getattr(record, "event", {})}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


def set_up_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.handlers, log.propagate = [handler], False
    log.setLevel(logging.INFO)


def chat_model(settings: Settings):
    from langchain_ollama import ChatOllama

    return ChatOllama(model=settings.chat_model, base_url=settings.ollama_base_url, temperature=0,
                      num_ctx=settings.context_tokens, reasoning=settings.chat_thinking)


def create_app(settings: Settings | None = None, model=None, knowledge: KnowledgeBase | None = None) -> FastAPI:
    """Tests pass in a scripted model and a knowledge base without embeddings."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The lock comes first: recovery would mark the runs of a server that is still working as failed.
        # Checkpoints have their own file. In a shared one, the checkpointer could hold the write lock
        # while waiting for the event loop, and the harness could block that loop waiting for the lock.
        with only_one_server(settings.database_path.with_suffix(".lock.db")):
            async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)) as checkpointer:
                db = Database(settings.database_path)
                db.load_dataset()
                search = knowledge or KnowledgeBase(
                    db, OllamaEmbedder(settings.embedding_model, settings.ollama_base_url),
                    FlashReranker(settings.reranker_model))
                chat = model or chat_model(settings)
                app.state.harness = Harness(db, Tools(db, search, settings), chat, settings, checkpointer)
                app.state.harness.recover()
                warm_up = None if model else asyncio.create_task(prepare(search, chat))
                yield
                if warm_up:
                    warm_up.cancel()
                await app.state.harness.close()

    app = FastAPI(title="Metro Operations Assistant", version="1.0", lifespan=lifespan,
                  description="Agent harness for a fictional metro. The agent proposes; the operator decides.")

    def harness() -> Harness:
        return app.state.harness

    @app.exception_handler(NotFound)
    async def not_found(request: Request, error: NotFound):
        return JSONResponse({"detail": str(error)}, 404)

    @app.exception_handler(Conflict)
    async def conflict(request: Request, error: Conflict):
        return JSONResponse({"detail": str(error)}, 409)

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.post("/chat", status_code=202)
    async def send_message(body: ChatRequest) -> ChatAccepted:
        """Give the agent an objective. It works in the background; read GET /runs/{run_id} for progress."""
        return ChatAccepted(**harness().start(body.message, body.session_id))

    @app.get("/chat")
    async def list_sessions() -> list[dict]:
        return harness().sessions()

    @app.get("/chat/{session_id}")
    async def get_session(session_id: str) -> dict:
        """One session with all its runs."""
        return harness().session(session_id)

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> dict:
        """Status, final answer and any drafts of one run."""
        return harness().run(run_id)

    @app.get("/runs/{run_id}/events")
    async def get_events(run_id: str) -> list[dict]:
        """The full trace of one run, in order."""
        return harness().events(run_id)

    @app.post("/runs/{run_id}/approval", status_code=202)
    async def decide(run_id: str, body: Decision) -> DecisionAccepted:
        """Approve or reject a draft incident. Each draft can be decided once."""
        return DecisionAccepted(**harness().decide(run_id, body.approval_id, body.decision, body.note))

    @app.get("/incidents")
    async def list_incidents() -> list[dict]:
        return harness().incidents()

    @app.get("/health")
    async def health() -> dict:
        """Whether the server is up and Ollama has both models."""
        needed = {settings.chat_model, settings.embedding_model}
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                response = (await client.get(f"{settings.ollama_base_url}/api/tags")).raise_for_status()
            missing = sorted(needed - {m["name"] for m in response.json()["models"]})
        except httpx.HTTPError:
            return {"status": "degraded", "problem": "Ollama cannot be reached"}
        return {"status": "degraded", "problem": f"Ollama is missing {', '.join(missing)}"} if missing else {"status": "ok"}

    return app


async def prepare(search: KnowledgeBase, chat) -> None:
    """Load every model and embed new documents, so the first request is not slow."""
    steps = {"embeddings": lambda: asyncio.to_thread(search.build_embeddings),
             "reranker": lambda: asyncio.to_thread(search.reranker.load), "chat model": lambda: chat.ainvoke("Hi")}
    for name, step in steps.items():
        try:
            await step()
            log.info(f"{name} ready")
        except Exception as error:
            log.warning(f"{name} not ready", extra={"event": {"error": repr(error)}})
