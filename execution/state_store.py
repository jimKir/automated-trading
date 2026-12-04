"""
Durable bot state + single-instance lock.

State files are written locally and, when S3_DATA_BUCKET is set, mirrored to
s3://<bucket>/bot_state/<namespace>/<name>. Reads prefer S3 so state survives
Fargate task replacement (the container's /tmp is wiped every restart).

The lock is one S3 object per broker account, created with a conditional
put (If-None-Match: *), so two tasks sharing the same Alpaca keys can never
both trade. A lock whose heartbeat is older than `stale_after` is taken over.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from utils.logger import get_logger

log = get_logger(__name__)


def account_namespace(api_key: str) -> str:
    """Stable, non-secret id for a broker account (hash of the key id)."""
    key = api_key if isinstance(api_key, str) and api_key else "local"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


class StateStore:
    def __init__(
        self,
        namespace: str,
        local_dir: Path | None = None,
        bucket: str | None = None,
        s3_client: Any = None,
    ):
        self.local_dir = local_dir or Path(
            os.environ.get("TRADING_BOT_STATE_DIR", "/tmp/trading_bot_state")  # noqa: S108
        )
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.bucket = bucket if bucket is not None else os.environ.get("S3_DATA_BUCKET") or None
        self.prefix = f"bot_state/{namespace}"
        self._s3 = s3_client
        if self.bucket and self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3")

    # ── JSON state ────────────────────────────────────────────────────────

    def write(self, name: str, data: dict) -> None:
        body = json.dumps(data)
        (self.local_dir / name).write_text(body)
        if self.bucket:
            try:
                self._s3.put_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}", Body=body)
            except Exception as e:
                log.warning(f"[STATE] S3 write failed for {name}: {e}")

    def read(self, name: str) -> dict | None:
        if self.bucket:
            try:
                obj = self._s3.get_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}")
                return json.loads(obj["Body"].read())
            except Exception as e:
                if "NoSuchKey" not in type(e).__name__ and "NoSuchKey" not in str(e):
                    log.warning(f"[STATE] S3 read failed for {name}: {e}")
        path = self.local_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    # ── Single-instance lock ──────────────────────────────────────────────

    def acquire_lock(self, stale_after: timedelta = timedelta(minutes=10)) -> bool:
        """Return True if this process now holds the lock (always True without S3)."""
        if not self.bucket:
            return True
        self.owner = f"{socket.gethostname()}:{uuid.uuid4().hex[:8]}"
        key = f"{self.prefix}/instance.lock"
        try:
            self._s3.put_object(
                Bucket=self.bucket, Key=key, Body=self._lock_body(), IfNoneMatch="*"
            )
            log.info(f"[LOCK] Acquired {key} as {self.owner}")
            return True
        except Exception as e:
            if "PreconditionFailed" not in str(e) and "ConditionalRequestConflict" not in str(e):
                raise
        held = self.read("instance.lock") or {}
        try:
            age = datetime.now(UTC) - datetime.fromisoformat(held["heartbeat"])
        except Exception:
            age = stale_after  # unreadable lock → treat as stale
        if age < stale_after:
            log.error(
                f"[LOCK] Held by {held.get('owner')} (heartbeat {age} ago) — refusing to start"
            )
            return False
        log.warning(f"[LOCK] Taking over stale lock from {held.get('owner')} ({age} old)")
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=self._lock_body())
        return True

    def heartbeat(self) -> bool:
        """Refresh the lock. Return False if another instance has taken it over."""
        if not (self.bucket and getattr(self, "owner", None)):
            return True
        try:
            held = self.read("instance.lock") or {}
            if held.get("owner") not in (None, self.owner):
                log.error(f"[LOCK] Lost to {held.get('owner')} — this instance must stop")
                return False
            self._s3.put_object(
                Bucket=self.bucket, Key=f"{self.prefix}/instance.lock", Body=self._lock_body()
            )
        except Exception as e:
            log.warning(f"[LOCK] Heartbeat failed: {e}")
        return True

    def release_lock(self) -> None:
        if self.bucket and getattr(self, "owner", None):
            held = self.read("instance.lock") or {}
            if held.get("owner") == self.owner:
                self._s3.delete_object(Bucket=self.bucket, Key=f"{self.prefix}/instance.lock")
                log.info("[LOCK] Released")

    def _lock_body(self) -> str:
        return json.dumps({"owner": self.owner, "heartbeat": datetime.now(UTC).isoformat()})
