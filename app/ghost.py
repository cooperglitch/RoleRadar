"""Ghost-job risk: is this posting likely to be a real, actively-filled opening?

Ghost postings are real listings from real companies with no active opening behind them
(evergreen "talent pool" reqs, postings left up for months, reposted reqs). Estimates put
them at 14-27% of online listings. RoleRadar scores each open posting from signals that
only a *history-keeping* index can see, and returns the reasons so users can judge.

Signals (weights are transparent heuristics, documented in the README):
  age          days since the ATS says it was posted (or since first seen)
  repost       same company + normalised title + country previously closed and reopened
  clones       many simultaneously open postings with near-identical title at one company
  evergreen    wording such as "talent pool", "future opportunities", "evergreen"
  churn        description edited many times while staying open
  vague        very short description
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone

EVERGREEN = re.compile(
    r"talent (pool|community|network)|future (opportunit|openings|roles)|evergreen|"
    r"pipeline (role|req)|general application|express (your )?interest|"
    r"not (currently )?(an )?active (opening|role)|always (looking|hiring)", re.I)


def _days(ts: str | None, now: datetime) -> float | None:
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (now - t).total_seconds() / 86400)


def score_row(row: sqlite3.Row, reposts: int, clones: int, now: datetime) -> tuple[float, list[str]]:
    reasons: list[str] = []
    s = 0.0
    age = _days(row["posted_at"] or row["first_seen_at"], now)
    if age is not None:
        if age > 180:
            s += 0.35
            reasons.append(f"open for {age:.0f} days")
        elif age > 90:
            s += 0.2
            reasons.append(f"open for {age:.0f} days")
        elif age > 60:
            s += 0.08
    if reposts:
        s += min(0.3, 0.15 * reposts)
        reasons.append(f"reposted {reposts}x after closing")
    if clones >= 4:
        s += min(0.2, 0.04 * clones)
        reasons.append(f"{clones} identical openings in the same city")
    text = f"{row['title']}\n{row['description'][:4000]}"
    if EVERGREEN.search(text):
        s += 0.3
        reasons.append("evergreen / talent-pool wording")
    if row["n_versions"] >= 4:
        s += 0.08
        reasons.append(f"description edited {row['n_versions'] - 1}x while open")
    if len(row["description"]) < 400:
        s += 0.1
        reasons.append("very short description")
    return round(min(1.0, s), 3), reasons


def rescore_all(con: sqlite3.Connection) -> int:
    now = datetime.now(timezone.utc)
    reposts = {(r["company_id"], r["title_norm"], r["country"]): r["n"] for r in con.execute(
        """SELECT company_id, title_norm, country, COUNT(*) AS n FROM jobs
           WHERE closed_at IS NOT NULL GROUP BY company_id, title_norm, country""")}
    # Same title in *different* cities is normal multi-location hiring, so clones are
    # counted per company + title + city.
    clones = {(r["company_id"], r["title_norm"], r["city"]): r["n"] for r in con.execute(
        """SELECT company_id, title_norm, city, COUNT(*) AS n FROM jobs
           WHERE closed_at IS NULL GROUP BY company_id, title_norm, city""")}
    rows = con.execute(
        """SELECT id, company_id, title, title_norm, country, city, description, posted_at,
                  first_seen_at, n_versions FROM jobs WHERE closed_at IS NULL""").fetchall()
    updates = []
    for r in rows:
        sc, why = score_row(r, reposts.get((r["company_id"], r["title_norm"], r["country"]), 0),
                            clones.get((r["company_id"], r["title_norm"], r["city"]), 0), now)
        updates.append((sc, json.dumps(why), r["id"]))
    con.executemany("UPDATE jobs SET ghost_score = ?, ghost_reasons = ? WHERE id = ?", updates)
    return len(updates)
