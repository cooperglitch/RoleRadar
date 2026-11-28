"""Long-term user memory: a structured, versioned profile the agent reads every turn and
updates through the `update_profile` tool (MemGPT-style self-editing memory, but typed)."""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from .db import now


class Profile(BaseModel):
    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    seniority: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    cities: list[str] = Field(default_factory=list)
    workplace: list[str] = Field(default_factory=list)
    min_salary: float | None = None
    salary_currency: str | None = None
    dealbreakers: list[str] = Field(default_factory=list)
    excluded_companies: list[str] = Field(default_factory=list)
    liked_companies: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{k}: {v}" for k, v in self.model_dump().items() if v not in (None, [], "")]
        return "; ".join(parts) or "(empty: nothing known about the user yet)"


LIST_FIELDS = {k for k, f in Profile.model_fields.items() if "list" in str(f.annotation)}


def load(con, user_id: str) -> Profile:
    r = con.execute("SELECT profile FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    return Profile.model_validate_json(r[0]) if r else Profile()


def save(con, user_id: str, p: Profile) -> None:
    con.execute("INSERT INTO user_profiles (user_id, profile, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET profile = excluded.profile, "
                "updated_at = excluded.updated_at", (user_id, p.model_dump_json(), now()))


def apply_patch(p: Profile, patch: dict) -> tuple[Profile, list[str]]:
    """List fields are merged (add / remove via 'remove_<field>'); scalars are overwritten."""
    data = p.model_dump()
    changed = []
    for k, v in patch.items():
        if v in (None, "", []):
            continue
        if k.startswith("remove_") and k[7:] in LIST_FIELDS:
            f = k[7:]
            drop = {str(x).lower() for x in (v if isinstance(v, list) else [v])}
            data[f] = [x for x in data[f] if str(x).lower() not in drop]
            changed.append(k)
        elif k in LIST_FIELDS:
            vals = v if isinstance(v, list) else [v]
            seen = {str(x).lower() for x in data[k]}
            data[k] += [x for x in vals if str(x).lower() not in seen]
            changed.append(k)
        elif k in data:
            data[k] = v
            changed.append(k)
    return Profile.model_validate(data), changed


def history(con, session_id: str, limit: int = 16) -> list[dict]:
    rows = con.execute("SELECT role, content FROM messages WHERE session_id = ? "
                       "ORDER BY id DESC LIMIT ?", (session_id, limit)).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def log_message(con, session_id: str, user_id: str, role: str, content: str) -> None:
    con.execute("INSERT INTO messages (session_id, user_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?, ?)", (session_id, user_id, role, content, now()))


def profile_json(p: Profile) -> str:
    return json.dumps(p.model_dump(), ensure_ascii=False)
