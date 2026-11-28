"""Offline refresh job (run by GitHub Actions on a schedule).

restore latest snapshot -> refresh all boards -> embed new/changed jobs -> rescore ghosts
-> upload a new snapshot if anything changed. The web app only serves and restores snapshots,
which keeps it well inside a 512 MB free instance.

    python -m app.refresh_job
"""
from __future__ import annotations

import logging
import sys

from . import snapshot
from .indexer import refresh


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log = logging.getLogger("roleradar.job")
    if not snapshot.enabled():
        log.error("HF_TOKEN and SNAPSHOT_REPO must be set")
        return 1
    snapshot.restore()
    stats = refresh()
    log.info("refresh stats: %s", stats)
    if stats["new"] or stats["updated"] or stats["closed"]:
        snapshot.save()
    else:
        log.info("no changes; snapshot not uploaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
