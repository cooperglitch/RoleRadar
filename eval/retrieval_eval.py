"""Offline retrieval evaluation: BM25 vs dense vs hybrid (no LLM needed).

Queries describe the *work* in plain language ("keep production reliable, on-call, Kubernetes")
instead of repeating job titles, which is how people actually search conversationally.
A result is relevant if its title belongs to the intended role family (auditable regexes
below). Filters are applied as SQL, so they hold by construction; the eval measures ranking.

Metrics: Precision@10, nDCG@10 (binary gains), MRR. 95% bootstrap CIs over queries.

    python -m eval.retrieval_eval            -> eval/RETRIEVAL.md
"""
from __future__ import annotations

import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.db import connect  # noqa: E402
from app.embeddings import vector_index  # noqa: E402
from app.search import Filters, search  # noqa: E402

FAMILY = {
    "backend": r"back ?end|server|platform engineer|api|distributed systems|software engineer.*(infra|core|payments|platform)",
    "frontend": r"front ?end|ui engineer|web engineer|react",
    "ml": r"machine learning|\bml\b|\bai\b|applied scien|research (engineer|scientist)|llm|nlp|deep learning|computer vision|inference",
    "data_eng": r"data engineer|analytics engineer|data platform|data infrastructure|etl",
    "data_sci": r"data scien|analytics|data analyst|decision scien|business intelligence",
    "sre": r"\bsre\b|site reliability|devops|infrastructure engineer|cloud engineer|production engineer|reliability",
    "security": r"security|appsec|infosec|detection|threat|offensive|vulnerability",
    "mobile": r"\bios\b|android|mobile",
    "design": r"designer|\bux\b|design lead|design engineer",
    "sales": r"account executive|sales|business development|\bbdr\b|\bsdr\b|account manager",
    "recruiting": r"recruit|talent acquisition|sourcer|talent partner",
    "pm": r"product manager|product lead|group product|head of product",
}
QUERIES = [
    ("backend", "build server-side APIs and microservices that handle high traffic"),
    ("backend", "design scalable distributed systems in Go or Java"),
    ("backend", "payments infrastructure engineering, idempotent APIs"),
    ("frontend", "build polished web interfaces in React and TypeScript"),
    ("frontend", "browser performance, design systems and component libraries"),
    ("ml", "train and deploy large language models"),
    ("ml", "applied AI work: fine-tuning, evaluation and inference optimisation"),
    ("ml", "computer vision models in production"),
    ("data_eng", "build pipelines with Spark, Airflow and dbt"),
    ("data_eng", "own the data warehouse and ETL reliability"),
    ("data_sci", "run A/B tests and build dashboards for product decisions"),
    ("data_sci", "statistical modelling and experimentation for growth"),
    ("sre", "keep production reliable, on-call, Kubernetes and Terraform"),
    ("sre", "cloud infrastructure automation and incident response"),
    ("security", "find vulnerabilities and harden our cloud"),
    ("security", "detection engineering and threat hunting"),
    ("mobile", "ship iOS apps in Swift"),
    ("mobile", "Android development with Kotlin"),
    ("design", "UX research and interaction design for SaaS"),
    ("design", "craft product experiences in Figma"),
    ("sales", "close enterprise deals and own a revenue quota"),
    ("sales", "outbound prospecting and pipeline generation"),
    ("recruiting", "hire engineers: sourcing and closing candidates"),
    ("recruiting", "run full-cycle hiring for go-to-market teams"),
    ("pm", "own the product roadmap and work with engineering"),
]
FILTERS = [("any", Filters()), ("India", Filters(countries=["India"])),
           ("remote", Filters(workplace=["remote"]))]
RX = {k: re.compile(v, re.I) for k, v in FAMILY.items()}


def ndcg10(rels: list[int]) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:10]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, sum(rels) or 0)))
    return dcg / ideal if ideal else 0.0


def ci(xs: list[float], n: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main() -> None:
    con = connect()
    vector_index.load(con)
    modes = ["bm25", "dense", "hybrid"]
    scores = {m: {"p10": [], "ndcg": [], "mrr": []} for m in modes}
    n_q = 0
    for fam, q in QUERIES:
        for fname, f in FILTERS:
            pool = con.execute(  # skip combos with < 10 relevant jobs available (not answerable)
                f"SELECT j.title FROM jobs j JOIN companies c ON c.id = j.company_id WHERE {f.sql()[0]}",
                f.sql()[1]).fetchall()
            if sum(1 for (t,) in pool if RX[fam].search(t)) < 10:
                continue
            n_q += 1
            for m in modes:
                res = search(con, q, f, mode=m, limit=10, ghost_penalty=0.0)
                rels = [int(bool(RX[fam].search(r["title"]))) for r in res] + [0] * (10 - len(res))
                scores[m]["p10"].append(sum(rels) / 10)
                scores[m]["ndcg"].append(ndcg10(rels))
                first = next((i for i, r in enumerate(rels) if r), None)
                scores[m]["mrr"].append(0 if first is None else 1 / (first + 1))
    lines = ["# RoleRadar retrieval evaluation\n",
             f"{n_q} query × filter combinations ({len(QUERIES)} paraphrased queries × any / India / remote; "
             "combinations with < 10 relevant jobs skipped). Relevance = title in the intended role family. "
             "95% bootstrap CIs.\n",
             "| Retrieval | Precision@10 | nDCG@10 | MRR |", "|---|---|---|---|"]
    for m in modes:
        s = scores[m]
        cells = []
        for k in ("p10", "ndcg", "mrr"):
            mean = sum(s[k]) / len(s[k])
            lo, hi = ci(s[k])
            cells.append(f"{mean:.3f} ({lo:.3f}-{hi:.3f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "RETRIEVAL.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
