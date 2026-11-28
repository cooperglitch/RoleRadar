"""Turn messy ATS fields into clean, queryable columns (text, location, seniority, skills, pay)."""
from __future__ import annotations

import hashlib
import html
import re

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\r\f\v]+")
_BLOCK = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr)[^>]*>", re.I)


def html_to_text(s: str | None) -> str:
    if not s:
        return ""
    s = html.unescape(html.unescape(s))          # Greenhouse double-escapes content
    s = _BLOCK.sub("\n", s)
    s = _TAG.sub(" ", s)
    s = _WS.sub(" ", s)
    lines = [ln.strip() for ln in s.split("\n")]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def content_hash(*parts: str | None) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update((p or "").encode("utf-8", "ignore"))
        h.update(b"\x1f")
    return h.hexdigest()


# --------------------------------------------------------------------------- titles
_LEVEL = re.compile(r"\b(i{1,3}|iv|v|l\d|level \d|\d)\b")
_PAREN = re.compile(r"\(.*?\)|\[.*?\]")


def normalise_title(title: str) -> str:
    t = _PAREN.sub(" ", title.lower())
    t = re.split(r"\s[-–|,]\s", t)[0]            # drop " - Bengaluru", " | Remote"
    t = _LEVEL.sub(" ", t)
    t = re.sub(r"[^a-z0-9+#/ ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


SENIORITY_RULES = [
    ("intern", r"\b(intern|internship|trainee|apprentice)\b"),
    ("executive", r"\b(vp|vice president|chief|cto|ceo|cfo|head of)\b"),
    ("director", r"\bdirector\b"),
    ("manager", r"\b(manager|mgr)\b"),
    ("principal", r"\b(principal|distinguished|fellow|architect)\b"),
    ("staff", r"\bstaff\b"),
    ("lead", r"\b(lead|tech lead)\b"),
    ("senior", r"\b(senior|sr\.?|sde ?iii|sde ?3|l5|l6)\b"),
    ("junior", r"\b(junior|jr\.?|associate|entry|graduate|new grad|fresher|sde ?i\b|sde ?1)\b"),
]


def seniority(title: str) -> str:
    t = title.lower()
    for label, pat in SENIORITY_RULES:
        if re.search(pat, t):
            return label
    return "mid"


# --------------------------------------------------------------------------- location
# No bare 2-letter aliases ("in", "us"): they match ordinary words ("Hybrid in Santa Clara",
# "join us") and mislabel countries. ISO codes are only trusted from structured ATS fields.
COUNTRY_ALIASES = {
    "india": "India", "bengaluru": "India", "bangalore": "India",
    "gurugram": "India", "gurgaon": "India", "hyderabad": "India", "pune": "India",
    "mumbai": "India", "chennai": "India", "noida": "India", "delhi": "India",
    "new delhi": "India", "kolkata": "India", "ahmedabad": "India", "jaipur": "India",
    "united states": "United States", "usa": "United States",
    "u.s.": "United States", "new york": "United States", "san francisco": "United States",
    "santa clara": "United States", "mountain view": "United States", "palo alto": "United States",
    "remote - us": "United States", "remote, us": "United States",
    "seattle": "United States", "austin": "United States", "boston": "United States",
    "chicago": "United States", "los angeles": "United States", "denver": "United States",
    "united kingdom": "United Kingdom", "uk": "United Kingdom", "london": "United Kingdom",
    "canada": "Canada", "toronto": "Canada", "vancouver": "Canada", "montreal": "Canada",
    "germany": "Germany", "berlin": "Germany", "munich": "Germany",
    "ireland": "Ireland", "dublin": "Ireland", "france": "France", "paris": "France",
    "netherlands": "Netherlands", "amsterdam": "Netherlands", "spain": "Spain",
    "madrid": "Spain", "barcelona": "Spain", "singapore": "Singapore",
    "australia": "Australia", "sydney": "Australia", "melbourne": "Australia",
    "japan": "Japan", "tokyo": "Japan", "brazil": "Brazil", "sao paulo": "Brazil",
    "mexico": "Mexico", "poland": "Poland", "warsaw": "Poland", "israel": "Israel",
    "tel aviv": "Israel", "uae": "United Arab Emirates", "dubai": "United Arab Emirates",
    "portugal": "Portugal", "lisbon": "Portugal", "sweden": "Sweden",
    "stockholm": "Sweden", "switzerland": "Switzerland", "zurich": "Switzerland",
}
ISO2 = {"IN": "India", "US": "United States", "GB": "United Kingdom", "CA": "Canada",
        "DE": "Germany", "IE": "Ireland", "FR": "France", "NL": "Netherlands",
        "ES": "Spain", "SG": "Singapore", "AU": "Australia", "JP": "Japan", "BR": "Brazil",
        "MX": "Mexico", "PL": "Poland", "IL": "Israel", "AE": "United Arab Emirates",
        "PT": "Portugal", "SE": "Sweden", "CH": "Switzerland"}
INDIA_CITIES = {"bengaluru": "Bengaluru", "bangalore": "Bengaluru", "gurugram": "Gurugram",
                "gurgaon": "Gurugram", "hyderabad": "Hyderabad", "pune": "Pune",
                "mumbai": "Mumbai", "chennai": "Chennai", "noida": "Noida", "delhi": "Delhi",
                "new delhi": "Delhi", "kolkata": "Kolkata", "ahmedabad": "Ahmedabad",
                "jaipur": "Jaipur"}


def parse_location(raw: str | None, country_hint: str | None = None,
                   workplace_hint: str | None = None) -> tuple[str | None, str | None, str]:
    """Return (city, country, workplace)."""
    text = (raw or "").lower()
    country = ISO2.get((country_hint or "").upper()) or (country_hint if country_hint and
                                                          len(country_hint) > 2 else None)
    city = None
    for k, v in INDIA_CITIES.items():
        if re.search(rf"\b{re.escape(k)}\b", text):
            city = v
            break
    if not country:
        for k, v in sorted(COUNTRY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", text):
                country = v
                break
    wp = (workplace_hint or "").lower().replace("-", "").replace("_", "")
    if wp in ("remote",):
        workplace = "remote"
    elif wp in ("hybrid",):
        workplace = "hybrid"
    elif wp in ("onsite", "inoffice", "office"):
        workplace = "onsite"
    elif "remote" in text:
        workplace = "remote"
    elif "hybrid" in text:
        workplace = "hybrid"
    else:
        workplace = "unknown" if not text else "onsite"
    if city is None and raw:
        city = raw.split(",")[0].strip()[:60] or None
    return city, country, workplace


# --------------------------------------------------------------------------- skills
SKILLS = {
    "python": r"python", "java": r"java(?!script)", "javascript": r"javascript|\bjs\b",
    "typescript": r"typescript", "go": r"\bgolang\b|\bgo\b(?= developer| engineer|,|/)",
    "rust": r"\brust\b", "c++": r"c\+\+", "c#": r"c#|\.net", "kotlin": r"kotlin",
    "swift": r"\bswift\b", "scala": r"\bscala\b", "ruby": r"\bruby\b|rails", "php": r"\bphp\b",
    "sql": r"\bsql\b", "postgres": r"postgres", "mysql": r"mysql", "mongodb": r"mongo",
    "redis": r"\bredis\b", "kafka": r"kafka", "spark": r"\bspark\b|pyspark",
    "airflow": r"airflow", "dbt": r"\bdbt\b", "snowflake": r"snowflake", "bigquery": r"bigquery",
    "elasticsearch": r"elasticsearch|opensearch", "react": r"\breact\b|react\.js",
    "next.js": r"next\.js|nextjs", "vue": r"\bvue\b", "angular": r"angular",
    "node.js": r"node\.?js|\bnode\b", "django": r"django", "fastapi": r"fastapi",
    "flask": r"\bflask\b", "spring": r"\bspring\b", "graphql": r"graphql", "grpc": r"grpc",
    "rest api": r"rest(ful)? api", "microservices": r"microservice",
    "aws": r"\baws\b|amazon web services", "gcp": r"\bgcp\b|google cloud", "azure": r"azure",
    "docker": r"docker", "kubernetes": r"kubernetes|\bk8s\b", "terraform": r"terraform",
    "ci/cd": r"ci/cd|continuous integration", "linux": r"\blinux\b",
    "machine learning": r"machine learning|\bml\b", "deep learning": r"deep learning",
    "pytorch": r"pytorch", "tensorflow": r"tensorflow", "scikit-learn": r"scikit|sklearn",
    "llm": r"\bllms?\b|large language model", "rag": r"\brag\b|retrieval[- ]augmented",
    "nlp": r"\bnlp\b|natural language", "computer vision": r"computer vision",
    "recommender systems": r"recommend(er|ation) system|recsys|ranking system",
    "search": r"\bsearch (engine|infrastructure|ranking|relevance)\b|information retrieval",
    "embeddings": r"embedding", "vector database": r"vector (db|database|store)|pinecone|qdrant|weaviate|pgvector",
    "langchain": r"langchain|llamaindex", "prompt engineering": r"prompt engineering",
    "data analysis": r"data analysis|analytics", "statistics": r"statistic",
    "excel": r"\bexcel\b", "tableau": r"tableau|power bi", "figma": r"figma",
    "product management": r"product management|roadmap", "sales": r"\bquota\b|account executive",
    "ios": r"\bios\b", "android": r"android", "distributed systems": r"distributed system",
    "system design": r"system design", "security": r"security|appsec|infosec",
}
_SKILL_RE = {k: re.compile(v, re.I) for k, v in SKILLS.items()}


def extract_skills(text: str) -> list[str]:
    return sorted(k for k, rx in _SKILL_RE.items() if rx.search(text))


# --------------------------------------------------------------------------- salary
_SAL = re.compile(
    r"(?P<cur>\$|USD|₹|INR|Rs\.?|€|EUR|£|GBP)\s?(?P<a>\d[\d,\.]*)\s?(?P<ka>[kKmM]|lpa|LPA|lakhs?)?"
    r"\s?(?:-|–|to)\s?(?:\$|USD|₹|INR|Rs\.?|€|EUR|£|GBP)?\s?(?P<b>\d[\d,\.]*)\s?(?P<kb>[kKmM]|lpa|LPA|lakhs?)?")
_CUR = {"$": "USD", "USD": "USD", "₹": "INR", "INR": "INR", "RS": "INR", "RS.": "INR",
        "€": "EUR", "EUR": "EUR", "£": "GBP", "GBP": "GBP"}


def _scale(v: str, unit: str | None) -> float:
    x = float(v.replace(",", ""))
    u = (unit or "").lower()
    if u == "k":
        x *= 1e3
    elif u == "m":
        x *= 1e6
    elif u.startswith("lpa") or u.startswith("lakh"):
        x *= 1e5
    return x


def extract_salary(text: str) -> tuple[float | None, float | None, str | None]:
    m = _SAL.search(text or "")
    if not m:
        return None, None, None
    try:
        a = _scale(m["a"], m["ka"] or m["kb"])
        b = _scale(m["b"], m["kb"] or m["ka"])
    except ValueError:
        return None, None, None
    if a <= 0 or b < a or b > 50 * a or a < 1000:
        return None, None, None
    return a, b, _CUR.get(m["cur"].upper(), m["cur"])
