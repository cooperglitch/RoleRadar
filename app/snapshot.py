"""Persist the index across restarts of a stateless host (e.g. a free Hugging Face Space).

After each refresh the SQLite file is uploaded to a private HF *dataset* repo; on startup it is
downloaded before the first refresh, so the app serves 17k+ embedded jobs within seconds instead
of re-fetching and re-embedding for ~10 minutes. Enabled only when HF_TOKEN and SNAPSHOT_REPO
are set; otherwise a no-op.
"""
from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from .config import settings

log = logging.getLogger("roleradar.snapshot")
REPO = os.environ.get("SNAPSHOT_REPO", "").strip()     # e.g. "username/roleradar-index"
TOKEN = os.environ.get("HF_TOKEN", "").strip()
FILE = "roleradar.db"


def enabled() -> bool:
    return bool(REPO and TOKEN)


def restore() -> bool:
    if not enabled() or settings.db_path.exists():
        return False
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(REPO, FILE, repo_type="dataset", token=TOKEN)
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        # copyfile (not copy): the HF cache file is read-only, and copying its mode made the
        # restored DB read-only -> "attempt to write a readonly database" on the first write.
        shutil.copyfile(p, settings.db_path)
        os.chmod(settings.db_path, 0o644)
        log.info("restored index snapshot from %s", REPO)
        return True
    except Exception as e:  # first deploy: no snapshot yet
        log.warning("no snapshot restored (%s)", e)
        return False


def save() -> None:
    if not enabled():
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=TOKEN)
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / FILE
            src = sqlite3.connect(settings.db_path)
            dst = sqlite3.connect(copy)
            src.backup(dst)                       # consistent copy while the app keeps reading
            dst.close()
            src.close()
            api.upload_file(path_or_fileobj=str(copy), path_in_repo=FILE, repo_id=REPO,
                            repo_type="dataset", commit_message="index snapshot")
        log.info("snapshot saved to %s", REPO)
    except Exception:
        log.exception("snapshot upload failed")
