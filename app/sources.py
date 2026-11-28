"""Fetchers for public applicant-tracking-system (ATS) job-board APIs.

All three are official, unauthenticated, public endpoints that companies use to power
their own careers pages:
  Greenhouse  https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true
  Lever       https://api.lever.co/v0/postings/{slug}?mode=json
  Ashby       https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

from .normalize import extract_salary, html_to_text

UA = {"User-Agent": "RoleRadar/1.0 (open-source job search research project)"}


@dataclass
class RawJob:
    external_id: str
    title: str
    description: str
    url: str
    department: str | None = None
    location_raw: str | None = None
    country_hint: str | None = None
    workplace_hint: str | None = None
    employment_type: str | None = None
    posted_at: str | None = None
    salary: tuple = field(default_factory=lambda: (None, None, None))


def _iso(ts) -> str | None:
    if ts is None or ts == "":
        return None
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")) \
            .astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


async def fetch_greenhouse(client: httpx.AsyncClient, slug: str) -> tuple[str, list[RawJob]]:
    r = await client.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs",
                         params={"content": "true"})
    r.raise_for_status()
    name = slug
    try:
        meta = await client.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}")
        if meta.status_code == 200:
            name = meta.json().get("name") or slug
    except httpx.HTTPError:
        pass
    jobs = []
    for j in r.json().get("jobs", []):
        desc = html_to_text(j.get("content"))
        jobs.append(RawJob(
            external_id=str(j["id"]), title=j.get("title", "").strip(), description=desc,
            url=j.get("absolute_url", ""),
            department=", ".join(d["name"] for d in j.get("departments", []) if d.get("name")) or None,
            location_raw=(j.get("location") or {}).get("name"),
            posted_at=_iso(j.get("first_published") or j.get("updated_at")),
            salary=extract_salary(desc),
        ))
    return name, jobs


async def fetch_lever(client: httpx.AsyncClient, slug: str) -> tuple[str, list[RawJob]]:
    r = await client.get(f"https://api.lever.co/v0/postings/{slug}", params={"mode": "json"})
    r.raise_for_status()
    jobs = []
    for j in r.json():
        cat = j.get("categories") or {}
        parts = [j.get("descriptionPlain") or ""]
        for lst in j.get("lists") or []:
            parts.append(f"{lst.get('text', '')}\n{html_to_text(lst.get('content'))}")
        parts.append(j.get("additionalPlain") or "")
        desc = "\n\n".join(p for p in parts if p).strip()
        sr = j.get("salaryRange") or {}
        sal = (sr.get("min"), sr.get("max"), sr.get("currency")) if sr.get("min") else extract_salary(desc)
        jobs.append(RawJob(
            external_id=j["id"], title=(j.get("text") or "").strip(), description=desc,
            url=j.get("hostedUrl", ""), department=cat.get("team") or cat.get("department"),
            location_raw=cat.get("location"), country_hint=j.get("country"),
            workplace_hint=j.get("workplaceType"), employment_type=cat.get("commitment"),
            posted_at=_iso(j.get("createdAt")), salary=sal,
        ))
    return slug.replace("-", " ").title(), jobs


async def fetch_ashby(client: httpx.AsyncClient, slug: str) -> tuple[str, list[RawJob]]:
    r = await client.get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}",
                         params={"includeCompensation": "true"})
    r.raise_for_status()
    jobs = []
    for j in r.json().get("jobs", []):
        if j.get("isListed") is False:
            continue
        desc = j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml"))
        addr = ((j.get("address") or {}).get("postalAddress") or {})
        sal = (None, None, None)
        for comp in ((j.get("compensation") or {}).get("summaryComponents") or []):
            if comp.get("compensationType") == "Salary" and comp.get("minValue"):
                sal = (comp.get("minValue"), comp.get("maxValue"), comp.get("currencyCode"))
                break
        if sal[0] is None:
            sal = extract_salary(desc)
        wp = j.get("workplaceType") or ("Remote" if j.get("isRemote") else None)
        jobs.append(RawJob(
            external_id=j["id"], title=(j.get("title") or "").strip(), description=desc,
            url=j.get("jobUrl", ""), department=j.get("department") or j.get("team"),
            location_raw=j.get("location"), country_hint=addr.get("addressCountry"),
            workplace_hint=wp, employment_type=j.get("employmentType"),
            posted_at=_iso(j.get("publishedAt")), salary=sal,
        ))
    return slug.replace("-", " ").title(), jobs


FETCHERS = {"greenhouse": fetch_greenhouse, "lever": fetch_lever, "ashby": fetch_ashby}


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(headers=UA, timeout=httpx.Timeout(40.0, connect=15.0),
                             follow_redirects=True)
