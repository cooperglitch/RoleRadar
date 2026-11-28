"""FastAPI app: chat agent, search, job details, feedback, stats, catalog export + web UI."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import snapshot
from .agent import Agent, AgentConfig
from .config import settings
from .db import connect, init_db, now, session
from .embeddings import vector_index
from .indexer import refresh
from .llm import DailyQuotaExceeded, LLMUnavailable
from .search import Filters, get_job, search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("roleradar.api")
STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="RoleRadar", version="1.0",
              description="Conversational job-search agent over a live index of career pages.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_refresh_state = {"running": False, "last": None, "error": None}


def _refresh_loop():
    first = True
    while True:
        # On a restart with a fresh restored snapshot, serve it immediately and refresh later.
        if not first or settings.refresh_on_start or _open_count() == 0:
            _refresh_state["running"] = True
            try:
                last = refresh()
                _refresh_state["last"] = last
                _refresh_state["error"] = None
                if last["new"] or last["updated"] or last["closed"]:
                    snapshot.save()          # only upload when the index actually changed
            except Exception as e:
                log.exception("refresh failed")
                _refresh_state["error"] = repr(e)
            finally:
                _refresh_state["running"] = False
        first = False
        time.sleep(settings.refresh_minutes * 60)


def _open_count() -> int:
    with session() as con:
        return con.execute("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL").fetchone()[0]


@app.on_event("startup")
def _startup():
    snapshot.restore()
    init_db()
    with session() as con:
        vector_index.load(con)
    if settings.indexer_in_app:
        threading.Thread(target=_refresh_loop, daemon=True).start()
    else:
        log.info("serve-only mode: index is refreshed by the scheduled job and restored at boot")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "open_jobs": _open_count(), "refreshing": _refresh_state["running"]}


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    user_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str | None = None
    config: dict | None = None   # ablation switches, see AgentConfig


@app.post("/api/chat")
def chat_endpoint(body: ChatIn):
    cfg = AgentConfig(**{k: v for k, v in (body.config or {}).items()
                         if k in AgentConfig.__dataclass_fields__})
    session_id = body.session_id or uuid.uuid4().hex[:12]
    con = connect()
    try:
        out = Agent(con, body.user_id, session_id, cfg).run(body.message)
    except LLMUnavailable as e:
        raise HTTPException(503, str(e))
    except DailyQuotaExceeded:
        raise HTTPException(503, "this free demo has used today's AI quota. Search still works; "
                                 "please try the chat again later.")
    finally:
        con.close()
    return {"user_id": body.user_id, "session_id": session_id, **out}


@app.get("/api/search")
def search_endpoint(q: str, country: list[str] = Query(default=[]),
                    workplace: list[str] = Query(default=[]),
                    seniority: list[str] = Query(default=[]),
                    mode: str = "hybrid", hide_ghost: bool = True, limit: int = 20):
    f = Filters(countries=country, workplace=workplace, seniority=seniority,
                max_ghost_score=0.6 if hide_ghost else None)
    with session() as con:
        return {"jobs": search(con, q, f, mode=mode, limit=min(limit, 50))}


@app.get("/api/jobs/{job_id}")
def job_endpoint(job_id: int):
    with session() as con:
        j = get_job(con, job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return j


class FeedbackIn(BaseModel):
    user_id: str
    job_id: int
    signal: int = Field(ge=-1, le=1)
    reason: str | None = None


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    if body.signal == 0:
        raise HTTPException(422, "signal must be -1 or 1")
    with session() as con:
        con.execute("INSERT INTO feedback (user_id, job_id, signal, reason, created_at) "
                    "VALUES (?, ?, ?, ?, ?)", (body.user_id, body.job_id, body.signal,
                                               body.reason, now()))
    return {"ok": True}


@app.get("/api/profile/{user_id}")
def get_profile(user_id: str):
    from .memory import load
    with session() as con:
        return load(con, user_id).model_dump()


@app.delete("/api/profile/{user_id}")
def delete_profile(user_id: str):
    with session() as con:
        con.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
    return {"ok": True}


@app.get("/api/stats")
def stats():
    with session() as con:
        q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
        top = con.execute("""SELECT c.name, COUNT(*) n FROM jobs j JOIN companies c
                             ON c.id = j.company_id WHERE j.closed_at IS NULL
                             GROUP BY c.name ORDER BY n DESC LIMIT 10""").fetchall()
        last = con.execute("SELECT * FROM refresh_runs WHERE finished_at IS NOT NULL "
                           "ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "open_jobs": q("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL"),
            "closed_jobs_tracked": q("SELECT COUNT(*) FROM jobs WHERE closed_at IS NOT NULL"),
            "companies": q("SELECT COUNT(*) FROM companies WHERE last_status = 'ok'"),
            "india_jobs": q("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL AND country = 'India'"),
            "remote_jobs": q("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL AND workplace = 'remote'"),
            "likely_ghost_jobs": q("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL AND ghost_score >= 0.3"),
            "top_companies": [dict(r) for r in top],
            "last_refresh": dict(last) if last else None,
            "refreshing": _refresh_state["running"],
        }


@app.get("/api/export/catalog")
def export_catalog():
    """Compact structured catalog of open jobs (used by evaluation harnesses as ground truth)."""
    with session() as con:
        rows = con.execute("""SELECT j.id, c.name AS company, j.title, j.title_norm, j.country,
                              j.city, j.workplace, j.seniority, j.skills, j.salary_min, j.salary_max,
                              j.salary_currency, j.posted_at, j.first_seen_at, j.ghost_score,
                              j.department FROM jobs j JOIN companies c ON c.id = j.company_id
                              WHERE j.closed_at IS NULL""").fetchall()
    return {"generated_at": now(), "jobs": [dict(r) for r in rows]}
