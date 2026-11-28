"""Ablation: which job text should be embedded for dense retrieval?

Compares dense-only and hybrid retrieval when jobs are embedded as
  A) title + department + skills + first 450 chars of description   (current)
  B) title + department + skills                                     (no description)
  C) title only
using the same queries / relevance rule as retrieval_eval.py.

    python -m eval.embed_text_ablation     -> eval/EMBED_ABLATION.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.db import connect  # noqa: E402
from app.embeddings import embed_docs, job_text, vector_index  # noqa: E402
from app.search import search  # noqa: E402
from eval.retrieval_eval import FILTERS, QUERIES, RX, ci, ndcg10  # noqa: E402

VARIANTS = {
    "A: title+dept+skills+450 chars": lambda r: job_text(r["title"], r["department"],
                                                         ", ".join(json.loads(r["skills"] or "[]")), r["description"]),
    "B: title+dept+skills": lambda r: f"{r['title']}. {r['department'] or ''}. Skills: "
                                      f"{', '.join(json.loads(r['skills'] or '[]'))}",
    "C: title only": lambda r: r["title"],
}


def evaluate(con, mode: str) -> dict:
    out = {"ndcg": [], "p10": []}
    for fam, q in QUERIES:
        for _, f in FILTERS:
            where, params = f.sql()
            pool = con.execute(f"SELECT j.title FROM jobs j JOIN companies c ON c.id = j.company_id "
                               f"WHERE {where}", params).fetchall()
            if sum(1 for (t,) in pool if RX[fam].search(t)) < 10:
                continue
            res = search(con, q, f, mode=mode, limit=10, ghost_penalty=0.0)
            rels = [int(bool(RX[fam].search(r["title"]))) for r in res] + [0] * (10 - len(res))
            out["ndcg"].append(ndcg10(rels))
            out["p10"].append(sum(rels) / 10)
    return out


def main() -> None:
    con = connect()
    rows = con.execute("SELECT id, title, department, skills, description FROM jobs "
                       "WHERE closed_at IS NULL").fetchall()
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    lines = ["# Which text to embed? (dense and hybrid retrieval)\n",
             "| Embedded text | Dense nDCG@10 | Dense P@10 | Hybrid nDCG@10 | Hybrid P@10 |",
             "|---|---|---|---|---|"]
    for name, fn in VARIANTS.items():
        mat = embed_docs([fn(r) for r in rows])
        vector_index.ids, vector_index.mat = ids, mat
        vector_index.pos = {int(i): k for k, i in enumerate(ids)}
        cells = []
        for mode in ("dense", "hybrid"):
            s = evaluate(con, mode)
            for k in ("ndcg", "p10"):
                m = sum(s[k]) / len(s[k])
                lo, hi = ci(s[k])
                cells.append(f"{m:.3f} ({lo:.2f}-{hi:.2f})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
    (ROOT / "eval" / "EMBED_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
