"""The RoleRadar agent: an LLM tool-use loop with typed tools, persistent user memory and
a grounded final answer. Ablation switches (retrieval mode, rerank, memory, ghost filter)
let CareerSim benchmark variants of the same agent."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from .config import settings
from .db import now
from . import match, memory
from .llm import chat
from .search import Filters, get_job, search


@dataclass
class AgentConfig:
    retrieval: str = "hybrid"         # bm25 | dense | hybrid
    rerank: bool = True
    use_memory: bool = True
    hide_ghost_jobs: bool = True
    model: str | None = None


SYSTEM = """You are RoleRadar, a job-search assistant with access to a LIVE index of {n_open} open
postings scraped directly from company career pages (refreshed every few hours).

Rules:
- Use tools for every fact about jobs. Never invent jobs, companies, salaries, locations or
  requirements. If a field is missing in the tool result, say it is not listed.
- Refer to jobs as "#<id>" (e.g. #1234) together with title and company.
- Turn hard requirements (country, city, remote/hybrid/onsite, seniority, companies to avoid,
  minimum salary) into search_jobs filters. `query` must name the role (e.g. "backend engineer")
  plus key skills.
- Only save or filter on preferences the user actually stated; never guess (e.g. do not add
  workplace "onsite" unless they said so).
- Match seniority to experience: 0-2 years -> seniority ["intern","junior","mid"]; 3-6 years ->
  ["mid","senior"]; 7+ -> ["senior","staff","lead","principal"]. Do not recommend roles whose
  title clearly belongs to another function (e.g. support, sales) when the user asked for engineering.
- When the user states durable facts or preferences about themselves (skills, experience,
  locations, salary floor, dealbreakers, companies to avoid), call update_profile, including
  excluded_companies for any company they want to avoid.
- Only say a job uses a skill if that skill is in the job's `skills` list from the tool result.
- ghost_score is a risk estimate, not proof: never call a listing "real" or "fake". Mention risk
  when ghost_score >= 0.3, with the reason.
- Search first: if you can form any reasonable query (e.g. "backend roles in Pune"), call
  search_jobs and show results, then optionally ask ONE question to refine. Ask before
  searching only when there is no role or skill at all (e.g. "find me a job").
- Write plain text (no markdown, no asterisks). At most 5 recommendations, one line each on
  why it fits.

Known user profile (long-term memory): {profile}
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_jobs",
        "description": "Search open job postings. Returns compact job cards.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "role, skills and keywords"},
            "countries": {"type": "array", "items": {"type": "string"},
                          "description": "full country names, e.g. India, United States"},
            "cities": {"type": "array", "items": {"type": "string"}},
            "workplace": {"type": "array", "items": {"type": "string",
                                                     "enum": ["remote", "hybrid", "onsite"]}},
            "seniority": {"type": "array", "items": {"type": "string", "enum": [
                "intern", "junior", "mid", "senior", "staff", "lead", "principal", "manager",
                "director", "executive"]}},
            "companies": {"type": "array", "items": {"type": "string"}},
            "exclude_companies": {"type": "array", "items": {"type": "string"}},
            "posted_within_days": {"type": "integer"},
            "min_salary": {"type": "number"},
            "limit": {"type": "integer", "default": 8}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_job_details",
        "description": "Full details and description of one job by id.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}},
                       "required": ["job_id"]}}},
    {"type": "function", "function": {
        "name": "explain_match",
        "description": "Evidence-backed fit analysis of a job against the user's profile "
                       "(matched skills and gaps, each with a verified quote).",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "integer"}},
                       "required": ["job_id"]}}},
    {"type": "function", "function": {
        "name": "compare_jobs",
        "description": "Side-by-side comparison of 2-4 jobs.",
        "parameters": {"type": "object", "properties": {
            "job_ids": {"type": "array", "items": {"type": "integer"}}},
            "required": ["job_ids"]}}},
    {"type": "function", "function": {
        "name": "update_profile",
        "description": "Save durable facts/preferences about the user to long-term memory. "
                       "List fields are merged; use remove_<field> to delete items.",
        "parameters": {"type": "object", "properties": {
            "target_roles": {"type": "array", "items": {"type": "string"}},
            "skills": {"type": "array", "items": {"type": "string"}},
            "years_experience": {"type": "number"},
            "seniority": {"type": "array", "items": {"type": "string"}},
            "countries": {"type": "array", "items": {"type": "string"}},
            "cities": {"type": "array", "items": {"type": "string"}},
            "workplace": {"type": "array", "items": {"type": "string"}},
            "min_salary": {"type": "number"},
            "salary_currency": {"type": "string"},
            "dealbreakers": {"type": "array", "items": {"type": "string"}},
            "excluded_companies": {"type": "array", "items": {"type": "string"}},
            "liked_companies": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}},
            "remove_skills": {"type": "array", "items": {"type": "string"}},
            "remove_excluded_companies": {"type": "array", "items": {"type": "string"}}}}}},
]

COMPARE_FIELDS = ["id", "title", "company", "location_raw", "workplace", "seniority", "salary_min",
                  "salary_max", "salary_currency", "posted_at", "ghost_score", "skills"]


class Agent:
    def __init__(self, con, user_id: str, session_id: str, cfg: AgentConfig | None = None):
        self.con, self.user_id, self.session_id = con, user_id, session_id
        self.cfg = cfg or AgentConfig()
        self.profile = memory.load(con, user_id) if self.cfg.use_memory else memory.Profile()
        self.seen_cards: dict[int, dict] = {}
        self.trace: list[dict] = []

    # ------------------------------------------------------------------ tools
    def _search_jobs(self, args: dict) -> dict:
        p = self.profile
        f = Filters(
            countries=args.get("countries") or [], cities=args.get("cities") or [],
            workplace=args.get("workplace") or [], seniority=args.get("seniority") or [],
            companies=args.get("companies") or [],
            exclude_companies=list({*(args.get("exclude_companies") or []),
                                    *p.excluded_companies}),
            posted_within_days=args.get("posted_within_days"),
            min_salary=args.get("min_salary"),
            max_ghost_score=0.6 if self.cfg.hide_ghost_jobs else None)
        limit = max(1, min(int(args.get("limit") or 8), 15))
        cards = search(self.con, args["query"], f, mode=self.cfg.retrieval,
                       rerank=self.cfg.rerank, limit=limit, profile_text=p.summary())
        for c in cards:
            self.seen_cards[c["id"]] = c
        return {"count": len(cards), "jobs": [{
            "id": c["id"], "title": c["title"], "company": c["company"],
            "location": c["location_raw"], "workplace": c["workplace"], "seniority": c["seniority"],
            "salary": _salary(c), "posted": (c["posted_at"] or c["first_seen_at"] or "")[:10],
            "ghost_score": c["ghost_score"], "ghost_reasons": c["ghost_reasons"],
            "skills": c["skills"][:8]} for c in cards]}

    def _get_job_details(self, args: dict) -> dict:
        j = get_job(self.con, int(args["job_id"]))
        if not j:
            return {"error": f"job {args['job_id']} not found"}
        self.seen_cards[j["id"]] = j
        out = {k: j[k] for k in COMPARE_FIELDS if k in j}
        out["salary"] = _salary(j)
        out["url"] = j["url"]
        out["description"] = j["description"][:3500]
        return out

    def _explain_match(self, args: dict) -> dict:
        j = get_job(self.con, int(args["job_id"]))
        if not j:
            return {"error": f"job {args['job_id']} not found"}
        self.seen_cards[j["id"]] = j
        return match.explain(j, self.profile)

    def _compare_jobs(self, args: dict) -> dict:
        rows = []
        for i in (args.get("job_ids") or [])[:4]:
            j = get_job(self.con, int(i))
            if j:
                self.seen_cards[j["id"]] = j
                rows.append({k: j[k] for k in COMPARE_FIELDS})
        return {"jobs": rows}

    def _update_profile(self, args: dict) -> dict:
        if not self.cfg.use_memory:
            return {"ok": True, "note": "memory disabled in this configuration"}
        self.profile, changed = memory.apply_patch(self.profile, args)
        memory.save(self.con, self.user_id, self.profile)
        return {"ok": True, "updated_fields": changed, "profile": self.profile.model_dump()}

    def call_tool(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"_{name}", None)
        t0 = time.time()
        ok = True
        try:
            out = fn(args) if fn else {"error": f"unknown tool {name}"}
            ok = fn is not None and "error" not in out
        except Exception as e:  # tool errors are returned to the model, not raised
            out, ok = {"error": f"{type(e).__name__}: {e}"}, False
        ms = int((time.time() - t0) * 1000)
        self.con.execute("INSERT INTO tool_calls (session_id, tool, arguments, ok, latency_ms, "
                         "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                         (self.session_id, name, json.dumps(args), int(ok), ms, now()))
        self.trace.append({"tool": name, "arguments": args, "ok": ok, "ms": ms})
        return out

    # ------------------------------------------------------------------ loop
    def run(self, user_message: str) -> dict:
        n_open = self.con.execute("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL").fetchone()[0]
        msgs = [{"role": "system", "content": SYSTEM.format(n_open=f"{n_open:,}",
                                                            profile=self.profile.summary())}]
        msgs += memory.history(self.con, self.session_id)
        msgs.append({"role": "user", "content": user_message})
        memory.log_message(self.con, self.session_id, self.user_id, "user", user_message)

        reply = ""
        for _ in range(settings.max_agent_steps):
            resp = chat(msgs, tools=TOOLS, model=self.cfg.model)
            m = resp.choices[0].message
            if not m.tool_calls:
                reply = m.content or ""
                break
            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [tc.model_dump() for tc in m.tool_calls]})
            for tc in m.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                out = self.call_tool(tc.function.name, args)
                msgs.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(out, ensure_ascii=False, default=str)[:12000]})
        else:
            msgs.append({"role": "user", "content": "Summarise your findings for me now."})
            reply = chat(msgs, model=self.cfg.model).choices[0].message.content or ""

        reply = reply.replace("**", "").replace("‑", "-").strip()   # plain-text UI
        memory.log_message(self.con, self.session_id, self.user_id, "assistant", reply)
        self.con.commit()
        cited = [int(x) for x in re.findall(r"#(\d+)", reply)]
        jobs = [self.seen_cards[i] for i in dict.fromkeys(cited) if i in self.seen_cards]
        return {"reply": reply, "jobs": [_public(c) for c in jobs], "cited_job_ids": cited,
                "tool_trace": self.trace, "profile": self.profile.model_dump()}


def _salary(c: dict) -> str | None:
    if not c.get("salary_min"):
        return None
    cur = c.get("salary_currency") or ""
    return f"{cur} {c['salary_min']:,.0f}-{(c.get('salary_max') or c['salary_min']):,.0f}"


def _public(c: dict) -> dict:
    keep = ["id", "title", "company", "location_raw", "workplace", "seniority", "posted_at",
            "first_seen_at", "ghost_score", "ghost_reasons", "url", "skills"]
    d = {k: c.get(k) for k in keep}
    d["salary"] = _salary(c)
    return d
