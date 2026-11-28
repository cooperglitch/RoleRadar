"""Hybrid retrieval: SQL hard filters -> BM25 (FTS5) + dense (BGE) -> reciprocal-rank fusion
-> optional LLM listwise rerank -> ghost-job penalty."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel

from .embeddings import embed_query, vector_index

RRF_K = 60


@dataclass
class Filters:
    countries: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    workplace: list[str] = field(default_factory=list)       # remote / hybrid / onsite
    seniority: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    exclude_companies: list[str] = field(default_factory=list)
    posted_within_days: int | None = None
    min_salary: float | None = None
    max_ghost_score: float | None = None
    exclude_ids: list[int] = field(default_factory=list)

    def sql(self) -> tuple[str, list]:
        w, p = ["j.closed_at IS NULL"], []

        def in_list(col, vals, lower=True):
            vals = [v.lower() if lower else v for v in vals if v]
            if vals:
                w.append(f"{'LOWER(' + col + ')' if lower else col} IN ({','.join('?' * len(vals))})")
                p.extend(vals)

        in_list("j.country", self.countries)
        if self.cities:
            w.append("(" + " OR ".join("LOWER(j.city) = ? OR LOWER(j.location_raw) LIKE ?"
                                       for _ in self.cities) + ")")
            for c in self.cities:
                p += [c.lower(), f"%{c.lower()}%"]
        if self.workplace:
            vals = [v.lower() for v in self.workplace]
            if "remote" in vals:   # 'unknown' locations that mention remote are already mapped
                pass
            in_list("j.workplace", vals, lower=False)
        in_list("j.seniority", self.seniority)
        in_list("c.name", self.companies)
        if self.exclude_companies:
            vals = [v.lower() for v in self.exclude_companies]
            w.append(f"LOWER(c.name) NOT IN ({','.join('?' * len(vals))})")
            p.extend(vals)
        if self.posted_within_days:
            w.append("COALESCE(j.posted_at, j.first_seen_at) >= datetime('now', ?)")
            p.append(f"-{int(self.posted_within_days)} days")
        if self.min_salary:
            w.append("j.salary_max >= ?")
            p.append(self.min_salary)
        if self.max_ghost_score is not None:
            w.append("COALESCE(j.ghost_score, 0) <= ?")
            p.append(self.max_ghost_score)
        if self.exclude_ids:
            w.append(f"j.id NOT IN ({','.join('?' * len(self.exclude_ids))})")
            p.extend(self.exclude_ids)
        return " AND ".join(w), p


CARD_SQL = """
SELECT j.id, j.title, c.name AS company, j.location_raw, j.city, j.country, j.workplace,
       j.seniority, j.salary_min, j.salary_max, j.salary_currency, j.posted_at, j.first_seen_at,
       j.ghost_score, j.ghost_reasons, j.url, j.skills, j.department, SUBSTR(j.description, 1, 600) AS snippet
FROM jobs j JOIN companies c ON c.id = j.company_id
"""


def card(row) -> dict:
    d = dict(row)
    d["skills"] = json.loads(d.get("skills") or "[]")
    d["ghost_reasons"] = json.loads(d.get("ghost_reasons") or "[]")
    return d


def fts_query(q: str) -> str:
    toks = re.findall(r"[A-Za-z0-9+#]{2,}", q.lower())
    stop = {"and", "or", "the", "for", "with", "in", "at", "of", "to", "a", "an", "job", "jobs",
            "role", "roles", "position", "looking", "want", "me", "my", "i"}
    toks = [t for t in toks if t not in stop][:16]
    return " OR ".join(f'"{t}"' for t in toks)


def bm25(con, query: str, where: str, params: list, k: int) -> list[tuple[int, float]]:
    fq = fts_query(query)
    if not fq:
        return []
    sql = (f"SELECT j.id, bm25(jobs_fts, 6.0, 1.5, 0.5, 3.0, 1.0) AS s FROM jobs_fts "
           f"JOIN jobs j ON j.id = jobs_fts.rowid JOIN companies c ON c.id = j.company_id "
           f"WHERE jobs_fts MATCH ? AND {where} ORDER BY s LIMIT ?")
    return [(r[0], -r[1]) for r in con.execute(sql, [fq, *params, k])]


def allowed_ids(con, where: str, params: list) -> np.ndarray:
    rows = con.execute(f"SELECT j.id FROM jobs j JOIN companies c ON c.id = j.company_id "
                       f"WHERE {where}", params).fetchall()
    return np.array([r[0] for r in rows], dtype=np.int64)


def rrf(*ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
    agg: dict[int, float] = {}
    for lst in ranked:
        for rank, (i, _) in enumerate(lst):
            agg[i] = agg.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(agg.items(), key=lambda kv: -kv[1])


class RerankOut(BaseModel):
    ranking: list[int]


def llm_rerank(query: str, cards: list[dict], profile_text: str, top: int) -> list[dict]:
    from .llm import structured
    lines = [f"[{c['id']}] {c['title']} @ {c['company']} | {c['location_raw']} | "
             f"{c['seniority']} | skills: {', '.join(c['skills'][:10])}" for c in cards]
    prompt = (f"Rank these job postings by how well they match the job seeker.\n"
              f"Seeker request: {query}\nSeeker profile: {profile_text or 'n/a'}\n\n"
              + "\n".join(lines)
              + f'\n\nReturn JSON {{"ranking": [ids best first]}} with the best {top} ids.')
    try:
        out = structured(prompt, RerankOut, fast=True)
        order = [i for i in out.ranking if any(c["id"] == i for c in cards)]
    except Exception:
        return cards[:top]
    by_id = {c["id"]: c for c in cards}
    ranked = [by_id[i] for i in dict.fromkeys(order)]
    ranked += [c for c in cards if c["id"] not in set(order)]
    return ranked[:top]


def search(con, query: str, filters: Filters | None = None, *, mode: str = "hybrid",
           rerank: bool = False, limit: int = 8, profile_text: str = "",
           ghost_penalty: float = 0.5) -> list[dict]:
    filters = filters or Filters()
    where, params = filters.sql()
    pool = max(50, limit * 6)
    lex = bm25(con, query, where, params, pool) if mode in ("bm25", "hybrid") else []
    dense = []
    if mode in ("dense", "hybrid"):
        allowed = allowed_ids(con, where, params)
        dense = vector_index.search(embed_query(query), allowed, pool)
    fused = rrf(lex, dense) if mode == "hybrid" else (lex or dense)
    ids = [i for i, _ in fused[:pool]]
    if not ids:
        return []
    rows = con.execute(f"{CARD_SQL} WHERE j.id IN ({','.join('?' * len(ids))})", ids).fetchall()
    by_id = {r["id"]: card(r) for r in rows}
    score = {i: s for i, s in fused}
    cards = []
    for i in ids:
        if i in by_id:
            c = by_id[i]
            c["score"] = score[i] * (1 - ghost_penalty * (c["ghost_score"] or 0))
            cards.append(c)
    cards.sort(key=lambda c: -c["score"])
    if rerank:
        return llm_rerank(query, cards[:max(20, limit * 2)], profile_text, limit)
    return cards[:limit]


def get_job(con, job_id: int) -> dict | None:
    r = con.execute(f"{CARD_SQL} WHERE j.id = ?", (job_id,)).fetchone()
    if not r:
        return None
    d = card(r)
    d["description"] = con.execute("SELECT description FROM jobs WHERE id = ?", (job_id,)).fetchone()[0]
    return d
