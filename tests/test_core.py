"""Unit tests for the deterministic parts: parsing, ghost scoring, filters, memory, grounding."""
from datetime import datetime, timezone

from app.ghost import score_row
from app.match import _norm, quote_supported
from app.memory import Profile, apply_patch
from app.normalize import (extract_salary, extract_skills, html_to_text, normalise_title,
                           parse_location, seniority)
from app.search import Filters, fts_query, rrf


def test_location_does_not_treat_words_as_country_codes():
    assert parse_location("Hybrid in Santa Clara or Mountain View, CA")[1] == "United States"
    assert parse_location("Bengaluru, India") == ("Bengaluru", "India", "onsite")
    assert parse_location("Remote")[2] == "remote"
    assert parse_location("Anywhere", "IN", "remote") == ("Anywhere", "India", "remote")


def test_seniority_and_title_normalisation():
    assert seniority("Senior Backend Engineer") == "senior"
    assert seniority("Software Engineering Intern") == "intern"
    assert seniority("Backend Engineer") == "mid"
    assert normalise_title("Software Engineer II - Bengaluru") == "software engineer"


def test_skills_and_salary():
    s = extract_skills("We use Python, FastAPI and Postgres on AWS. Java a plus, not JavaScript.")
    assert {"python", "fastapi", "postgres", "aws", "java"} <= set(s)
    assert extract_salary("Base pay $140,000 - $180,000 per year") == (140000.0, 180000.0, "USD")
    assert extract_salary("CTC ₹18 LPA - ₹24 LPA")[2] == "INR"
    assert extract_salary("10 - 20 people") == (None, None, None)


def test_html_to_text_unescapes_greenhouse_content():
    assert "Build APIs" in html_to_text("&lt;p&gt;Build APIs&lt;/p&gt;")


def _row(**kw):
    base = dict(title="Backend Engineer", description="x" * 2000, posted_at=None,
                first_seen_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), n_versions=1)
    base.update(kw)
    return base


def test_ghost_score_signals():
    now = datetime.now(timezone.utc)
    fresh, why = score_row(_row(), 0, 1, now)
    assert fresh == 0 and why == []
    old, why = score_row(_row(posted_at="2024-01-01T00:00:00Z",
                              description="Join our talent pool for future opportunities. " + "x" * 2000),
                         reposts=2, clones=5, now=now)
    assert old >= 0.6
    assert any("talent-pool" in w for w in why) and any("reposted" in w for w in why)


def test_filters_build_parameterised_sql():
    where, params = Filters(countries=["India"], workplace=["remote"], exclude_companies=["Acme"],
                            max_ghost_score=0.6).sql()
    assert "?" in where and "India".lower() in params and "acme" in params
    assert "'" not in where.replace("'now'", "")      # values never interpolated into SQL


def test_fts_query_and_rrf():
    assert fts_query("Looking for backend roles with C++ and Go") == '"backend" OR "c++" OR "go"'
    fused = rrf([(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)])
    assert fused[0][0] == 2                          # appears high in both lists


def test_memory_patch_merges_lists_and_removes():
    p, changed = apply_patch(Profile(skills=["Python"]), {"skills": ["python", "Go"], "min_salary": 2e6})
    assert p.skills == ["Python", "Go"] and p.min_salary == 2e6 and "skills" in changed
    p, _ = apply_patch(p, {"remove_skills": ["go"]})
    assert p.skills == ["Python"]


def test_quote_verification_rejects_invented_requirements():
    jd = _norm("You have 3+ years of experience building REST APIs in Python and Postgres.")
    assert quote_supported("3+ years of experience building REST APIs", jd)
    assert quote_supported("building REST API in Python", jd)          # fuzzy: minor variation
    assert not quote_supported("PhD in machine learning required", jd)


def test_company_name_cleanup():
    from app.indexer import clean_company_name
    assert clean_company_name("Rubrik Job Board") == "Rubrik"
    assert clean_company_name("Openai") == "OpenAI"
    assert clean_company_name("Stripe") == "Stripe"
