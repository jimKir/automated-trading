"""StateStore: S3-mirrored state and single-instance lock."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import boto3
import pytest
from moto import mock_aws

from execution.state_store import StateStore, account_namespace

BUCKET = "test-bucket"


@pytest.fixture
def s3():
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket=BUCKET)
        yield c


def _store(s3, tmp_path, ns="acct"):
    return StateStore(ns, local_dir=tmp_path, bucket=BUCKET, s3_client=s3)


def test_state_survives_lost_local_dir(s3, tmp_path):
    _store(s3, tmp_path / "a").write("x.json", {"v": 1})
    # New container: empty /tmp, same bucket
    assert _store(s3, tmp_path / "b").read("x.json") == {"v": 1}


def test_local_only_without_bucket(tmp_path, monkeypatch):
    monkeypatch.delenv("S3_DATA_BUCKET", raising=False)
    st = StateStore("acct", local_dir=tmp_path)
    st.write("x.json", {"v": 2})
    assert st.read("x.json") == {"v": 2}
    assert st.read("missing.json") is None
    assert st.acquire_lock() is True


def test_second_instance_refused(s3, tmp_path):
    assert _store(s3, tmp_path / "a").acquire_lock() is True
    assert _store(s3, tmp_path / "b").acquire_lock() is False


def test_different_accounts_do_not_conflict(s3, tmp_path):
    assert _store(s3, tmp_path / "a", ns=account_namespace("KEY1")).acquire_lock()
    assert _store(s3, tmp_path / "b", ns=account_namespace("KEY2")).acquire_lock()


def test_stale_lock_taken_over(s3, tmp_path):
    old = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    s3.put_object(
        Bucket=BUCKET,
        Key="bot_state/acct/instance.lock",
        Body=json.dumps({"owner": "dead", "heartbeat": old}),
    )
    assert _store(s3, tmp_path).acquire_lock() is True


def test_release_allows_next_instance(s3, tmp_path):
    a = _store(s3, tmp_path / "a")
    assert a.acquire_lock()
    a.release_lock()
    assert _store(s3, tmp_path / "b").acquire_lock() is True


def test_namespace_is_not_the_key():
    ns = account_namespace("PKSECRETKEYID")
    assert "PKSECRET" not in ns
    assert len(ns) == 12


def test_heartbeat_detects_takeover(s3, tmp_path):
    a = _store(s3, tmp_path / "a")
    assert a.acquire_lock()
    s3.put_object(
        Bucket=BUCKET,
        Key="bot_state/acct/instance.lock",
        Body=json.dumps({"owner": "other", "heartbeat": datetime.now(UTC).isoformat()}),
    )
    assert a.heartbeat() is False
    assert a.read("instance.lock")["owner"] == "other"  # did not overwrite
