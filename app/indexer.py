"""Incremental refresh of the live jobs index.

Each run: fetch every company board concurrently -> insert new postings, version changed
ones, close postings that disappeared, re-embed what changed, rebuild FTS, rescore ghosts.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import numpy as np

from . import ghost
from .config import settings
from .db import connect, init_db, now
from .embeddings import embed_docs, job_text, vector_index
from .normalize import content_hash, extract_skills, normalise_title, parse_location, seniority
from .sources import FETCHERS, make_client

log = logging.getLogger("roleradar.indexer")


def load_companies(con) -> list[dict]:
    seeds = json.loads(settings.companies_file.read_text())
    for c in seeds:
        con.execute("INSERT OR IGNORE INTO companies (slug, ats, name) VALUES (?, ?, ?)",
                    (c["slug"], c["ats"], c["name"]))
    con.commit()
    return [dict(r) for r in con.execute("SELECT id, slug, ats, name FROM companies")]


async def _fetch_all(companies: list[dict]):
    sem = asyncio.Semaphore(settings.fetch_concurrency)

    async def one(client, c):
        async with sem:
            try:
                name, jobs = await FETCHERS[c["ats"]](client, c["slug"])
                return c, name, jobs, "ok"
            except Exception as e:  # one broken board must not stop the refresh
                return c, c["name"], None, f"error: {type(e).__name__}"

    async with make_client() as client:
        return await asyncio.gather(*(one(client, c) for c in companies))


# Display names: boards report names like "Rubrik Job Board", and slug-derived names lose
# casing ("Openai"). Strip board suffixes and fix known brand casing.
BRAND_CASE = {"openai": "OpenAI", "elevenlabs": "ElevenLabs", "hackerrank": "HackerRank",
              "fampay": "FamPay", "mindtickle": "MindTickle", "cred": "CRED", "doordash usa": "DoorDash"}


def clean_company_name(name: str) -> str:
    n = re.sub(r"\s+(job board|careers|jobs|remote jobs|hiring)\s*$", "", name.strip(), flags=re.I)
    return BRAND_CASE.get(n.lower(), n)


def _upsert_company(con, c, name, jobs, status, ts, stats):
    name = clean_company_name(name)
    con.execute("UPDATE companies SET name = ?, last_fetch_at = ?, last_status = ? WHERE id = ?",
                (name, ts, status, c["id"]))
    if jobs is None:
        return
    existing = {r["external_id"]: r for r in con.execute(
        "SELECT id, external_id, content_hash, n_versions, closed_at FROM jobs WHERE company_id = ?",
        (c["id"],))}
    seen = set()
    for j in jobs:
        if not j.title:
            continue
        seen.add(j.external_id)
        city, country, workplace = parse_location(j.location_raw, j.country_hint, j.workplace_hint)
        h = content_hash(j.title, j.description, j.location_raw)
        old = existing.get(j.external_id)
        if old is not None and old["content_hash"] == h and old["closed_at"] is None:
            # Unchanged posting: skip the expensive parsing (skills regexes ~11 ms/job), but
            # refresh cheap location fields so parser fixes still reach old rows.
            con.execute("UPDATE jobs SET last_seen_at = ?, city = ?, country = ?, workplace = ? "
                        "WHERE id = ?", (ts, city, country, workplace, old["id"]))
            continue
        skills = extract_skills(f"{j.title}\n{j.description}")
        smin, smax, scur = j.salary
        fields = dict(title=j.title, title_norm=normalise_title(j.title), department=j.department,
                      location_raw=j.location_raw, city=city, country=country, workplace=workplace,
                      seniority=seniority(j.title), employment_type=j.employment_type,
                      salary_min=smin, salary_max=smax, salary_currency=scur,
                      skills=json.dumps(skills), description=j.description, url=j.url,
                      posted_at=j.posted_at)
        if old is None:
            cols = ", ".join(fields)
            con.execute(
                f"INSERT INTO jobs (company_id, external_id, {cols}, first_seen_at, last_seen_at, "
                f"content_hash) VALUES (?, ?, {', '.join('?' * len(fields))}, ?, ?, ?)",
                (c["id"], j.external_id, *fields.values(), ts, ts, h))
            stats["new"] += 1
        else:   # changed content, or a closed posting that reappeared
            sets = ", ".join(f"{k} = ?" for k in fields)
            con.execute(
                f"UPDATE jobs SET {sets}, last_seen_at = ?, closed_at = NULL, content_hash = ?, "
                f"n_versions = n_versions + ?, embedding = NULL WHERE id = ?",
                (*fields.values(), ts, h, int(old["content_hash"] != h), old["id"]))
            stats["updated"] += 1
    gone = [r["id"] for k, r in existing.items() if k not in seen and r["closed_at"] is None]
    con.executemany("UPDATE jobs SET closed_at = ? WHERE id = ?", [(ts, i) for i in gone])
    stats["closed"] += len(gone)


def embed_pending(con, batch: int = 256) -> int:
    rows = con.execute("SELECT id, title, department, skills, description FROM jobs "
                       "WHERE closed_at IS NULL AND embedding IS NULL").fetchall()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        vecs = embed_docs([job_text(r["title"], r["department"],
                                    ", ".join(json.loads(r["skills"] or "[]")), r["description"])
                           for r in chunk])
        con.executemany("UPDATE jobs SET embedding = ? WHERE id = ?",
                        [(v.astype(np.float32).tobytes(), r["id"]) for v, r in zip(vecs, chunk)])
        con.commit()
        log.info("embedded %d/%d", min(i + batch, len(rows)), len(rows))
    return len(rows)


def refresh() -> dict:
    t0 = time.time()
    init_db()
    con = connect()
    ts = now()
    run_id = con.execute("INSERT INTO refresh_runs (started_at) VALUES (?)", (ts,)).lastrowid
    companies = load_companies(con)
    stats = {"new": 0, "updated": 0, "closed": 0}
    ok_boards = 0
    # Fetch and upsert in batches so peak memory stays small (free hosts have 512 MB RAM):
    # only one batch of raw postings is held at a time.
    batch = max(4, settings.fetch_concurrency)
    for i in range(0, len(companies), batch):
        for c, name, jobs, status in asyncio.run(_fetch_all(companies[i:i + batch])):
            _upsert_company(con, c, name, jobs, status, ts, stats)
            ok_boards += jobs is not None
        con.commit()
    # Triggers keep FTS in sync incrementally; a full rebuild is only needed if the FTS index
    # is out of step with the table (first run on an old database).
    n_fts = con.execute("SELECT COUNT(*) FROM jobs_fts_docsize").fetchone()[0]
    n_jobs = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    if n_fts != n_jobs:
        log.info("FTS out of sync (%d vs %d rows): rebuilding once", n_fts, n_jobs)
        con.execute("INSERT INTO jobs_fts(jobs_fts) VALUES ('rebuild')")
        con.commit()
    n_emb = embed_pending(con)
    n_scored = ghost.rescore_all(con)
    open_total = con.execute("SELECT COUNT(*) FROM jobs WHERE closed_at IS NULL").fetchone()[0]
    con.execute("UPDATE refresh_runs SET finished_at = ?, companies = ?, new_jobs = ?, updated = ?, "
                "closed = ?, open_total = ? WHERE id = ?",
                (now(), ok_boards, stats["new"],
                 stats["updated"], stats["closed"], open_total, run_id))
    con.commit()
    vector_index.load(con)
    con.close()
    out = dict(stats, embedded=n_emb, scored=n_scored, open_total=open_total,
               seconds=round(time.time() - t0, 1))
    log.info("refresh done: %s", out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    print(refresh())
