"""Probe candidate company slugs against Greenhouse, Lever and Ashby; keep the live boards.

    python scripts/discover_companies.py            # writes data/companies.json
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.normalize import parse_location  # noqa: E402
from app.sources import FETCHERS, make_client  # noqa: E402

CANDIDATES = """
stripe airbnb coinbase databricks figma gitlab robinhood dropbox lyft pinterest reddit discord
cloudflare datadog mongodb elastic twilio okta asana airtable gusto brex instacart samsara
scaleai anthropic postman vercel phonepe browserstack druva rubrik thoughtspot mindtickle
innovaccer hackerrank sharechat inmobi zeta observeai uniphore chargebee clevertap whatfix
moengage harnessinc confluent notion openai linear ramp supabase perplexity perplexity-ai cohere
elevenlabs sarvam sarvam-ai palantir spotify cred meesho razorpay upstox nykaa zoox mistral
kraken plaid groww zepto swiggy zomato dream11 paytm slice sliceit jupiter-money cleartax
khatabook unacademy vedantu physicswallah urbancompany ola olaelectric rapido delhivery
lenskart boat freshworks zoho sprinklr postman-inc hasura appsmith tooljet chargebee
setu fi-money fampay jar smallcase zerodha coindcx coinswitch polygon polygon-technology
dunzo licious cars24 spinny acko digit policybazaar pharmeasy practo cultfit healthifyme
navi mpl winzo games24x7 junglee pocketfm kukufm sharechat-in glance inmobi-glance
hubspot atlassian canva intercom zapier webflow retool posthog sentry grafanalabs
hashicorp snyk wiz rippling deel remote remotecom oysterhr gitpod replit sourcegraph
huggingface weightsandbiases wandb anyscale modal together togetherai fireworksai groq
cerebras sambanova runway pika character characterai midjourney jasper writer glean
harvey hebbia sierra decagon cursor anysphere cognition poolside magic adept
duolingo coursera udemy chegg grammarly calendly loom miro clickup monday smartsheet
toast square block affirm chime sofi marqeta checkout adyen wise revolut monzo n26
nubank klarna klarnajobs mercury carta pilot deliveroo bolt grab gojek shopee sea
agoda booking expedia tripadvisor airbnbjobs uber doordash doordashusa gopuff faire
flexport benchling tempus color veeva iqvia
""".split()


async def probe(client, sem, ats, slug):
    async with sem:
        try:
            name, jobs = await FETCHERS[ats](client, slug)
        except Exception:
            return None
    if not jobs:
        return None
    india = sum(parse_location(j.location_raw, j.country_hint)[1] == "India" for j in jobs)
    remote = sum(parse_location(j.location_raw, j.country_hint, j.workplace_hint)[2] == "remote"
                 for j in jobs)
    return {"ats": ats, "slug": slug, "name": name, "jobs": len(jobs), "india": india,
            "remote": remote}


async def main():
    sem = asyncio.Semaphore(16)
    slugs = sorted(set(CANDIDATES))
    async with make_client() as client:
        tasks = [probe(client, sem, ats, s) for s in slugs for ats in FETCHERS]
        found = [r for r in await asyncio.gather(*tasks) if r]
    # if a slug is live on several ATSs keep the one with most jobs
    best = {}
    for r in found:
        k = r["name"].lower()
        if k not in best or r["jobs"] > best[k]["jobs"]:
            best[k] = r
    out = sorted(best.values(), key=lambda r: (-r["india"], -r["jobs"]))
    path = Path(__file__).resolve().parent.parent / "data" / "companies.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{k: r[k] for k in ("ats", "slug", "name")} for r in out], indent=1))
    print(f"{len(out)} live boards, {sum(r['jobs'] for r in out)} jobs, "
          f"{sum(r['india'] for r in out)} in India, {sum(r['remote'] for r in out)} remote")
    for r in out[:40]:
        print(f"  {r['ats']:<10} {r['slug']:<22} jobs={r['jobs']:<5} india={r['india']}")


if __name__ == "__main__":
    asyncio.run(main())
