"""Grounded fit explanations: every matched skill and every gap must be backed by a verbatim
quote from the job description. Quotes that cannot be found in the text are dropped, so the
explanation cannot invent requirements (a FActScore-style atomic check, done in code)."""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .llm import structured
from .memory import Profile


class Evidence(BaseModel):
    point: str = Field(description="short claim, e.g. 'Python' or '5+ years backend'")
    quote: str = Field(description="exact phrase copied from the job description")


class FitReport(BaseModel):
    fit_score: int = Field(ge=0, le=100)
    matches: list[Evidence]
    gaps: list[Evidence]
    summary: str


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w+#.%/ ]", " ", s.lower())).strip()


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def quote_supported(quote: str, text_norm: str, threshold: float = 0.85) -> bool:
    """True if the quote appears verbatim, or >= 85% of its words (light plural stemming)
    occur inside one window of the job description of similar length. Words must co-occur
    locally, so scattered common words cannot "support" an invented requirement."""
    q = _norm(quote)
    if len(q) < 4:
        return False
    if q in text_norm:
        return True
    qt = [_stem(t) for t in q.split()]
    tt = [_stem(t) for t in text_norm.split()]
    w = len(qt) + 4
    need = set(qt)
    best = 0.0
    for i in range(0, max(1, len(tt) - w + 1)):
        window = set(tt[i:i + w])
        cov = sum(1 for t in qt if t in window) / len(qt)
        if cov > best:
            best = cov
            if best >= threshold:
                return True
    return best >= threshold and bool(need)


def explain(job: dict, profile: Profile) -> dict:
    desc = job["description"][:7000]
    prompt = (
        f"Job: {job['title']} at {job['company']} ({job['location_raw']})\n"
        f"Job description:\n\"\"\"\n{desc}\n\"\"\"\n\n"
        f"Candidate profile: {profile.summary()}\n\n"
        "Assess fit. For each match and each gap, copy an EXACT phrase from the job description "
        "as the quote. Do not paraphrase quotes. fit_score is 0-100.")
    rep = structured(prompt, FitReport)
    text_norm = _norm(desc)
    kept_m = [e for e in rep.matches if quote_supported(e.quote, text_norm)]
    kept_g = [e for e in rep.gaps if quote_supported(e.quote, text_norm)]
    total = len(rep.matches) + len(rep.gaps)
    return {
        "job_id": job["id"], "fit_score": rep.fit_score, "summary": rep.summary,
        "matches": [e.model_dump() for e in kept_m], "gaps": [e.model_dump() for e in kept_g],
        "claims_total": total, "claims_dropped_unsupported": total - len(kept_m) - len(kept_g),
    }
