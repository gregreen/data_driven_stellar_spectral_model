"""Offline tests for the TAP layer's authentication and query-mode choice.

No network: the two execution routes are replaced by recorders, so what is
checked is the decision -- *whether* a block goes synchronous or as a UWS job,
and whether the request carries a logged-in session -- not the archive's reply.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from ssm import tap


@pytest.fixture(autouse=True)
def _no_cached_login(monkeypatch):
    """Every test starts logged out.

    Only the cache is cleared: the tests below either use a URL that cannot log
    in, or replace ``_gaia_login`` themselves, so nothing reaches the network.
    """
    monkeypatch.setattr(tap, "_gaia_session", None)


# ---------------------------------------------------------------------------
# Query mode
# ---------------------------------------------------------------------------
def _client(tmp_path, monkeypatch, calls):
    """A client whose two routes record the call instead of running it."""

    def fake_sync(self, adql, uploads, maxrec):
        calls.append("sync")
        return Table({"x": np.arange(3)})

    def fake_async(self, adql, uploads, maxrec):
        calls.append("async")
        return Table({"x": np.arange(3)})

    monkeypatch.setattr(tap.TAPClient, "_run_sync", fake_sync)
    monkeypatch.setattr(tap.TAPClient, "_run_async", fake_async)
    return tap.TAPClient("https://example.invalid/tap", cache_dir=tmp_path)


def test_a_small_upload_goes_synchronous(tmp_path, monkeypatch):
    calls: list[str] = []
    client = _client(tmp_path, monkeypatch, calls)
    upload = {"ids": Table({"source_id": np.arange(100)})}
    client.query("SELECT 1", uploads=upload)
    assert calls == ["sync"]


def test_a_wide_upload_goes_asynchronous(tmp_path, monkeypatch):
    """A synchronous query over this many ids is aborted by the server.

    32 000 ids finish inside the archive's 60 s execution cap; 64 000 do not.
    Anything above :data:`tap.TAP_SYNC_MAX_ROWS` must therefore be submitted as
    a job, not attempted synchronously and then retried.
    """
    calls: list[str] = []
    client = _client(tmp_path, monkeypatch, calls)
    upload = {"ids": Table({"source_id": np.arange(tap.TAP_SYNC_MAX_ROWS + 1)})}
    client.query("SELECT 1", uploads=upload)
    assert calls == ["async"]


def test_the_caller_can_force_either_mode(tmp_path, monkeypatch):
    calls: list[str] = []
    client = _client(tmp_path, monkeypatch, calls)
    small = {"ids": Table({"source_id": np.arange(10)})}
    # Distinct ADQL: the cache is keyed on it, so repeating the string would
    # answer the second call from disk and record nothing.
    client.query("SELECT 1", uploads=small, async_mode=True)
    client.query("SELECT 2", uploads=small, async_mode=False)
    assert calls == ["async", "sync"]


def test_the_mode_decision_is_per_query_not_per_client(tmp_path, monkeypatch):
    """An explicit threshold that depends on the block, not on call order."""
    calls: list[str] = []
    client = _client(tmp_path, monkeypatch, calls)
    wide = {"ids": Table({"source_id": np.arange(tap.TAP_SYNC_MAX_ROWS + 1)})}
    small = {"ids": Table({"source_id": np.arange(10)})}
    client.query("SELECT 1", uploads=wide)
    client.query("SELECT 2", uploads=small)
    assert calls == ["async", "sync"]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def test_a_non_gaia_endpoint_is_never_asked_to_log_in(monkeypatch):
    monkeypatch.setattr(tap, "_gaia_session", None)
    assert tap.gaia_session("https://dc.g-vo.org/tap") is None


def test_missing_credentials_downgrade_to_anonymous(monkeypatch, caplog):
    """No account is a warning, not a crash: small blocks still work."""
    from ssm import gaia_xp

    monkeypatch.setattr(tap, "_gaia_session", None)
    monkeypatch.setattr(gaia_xp, "credentials_path", lambda *a, **k: None)
    with caplog.at_level("WARNING"):
        assert tap.gaia_session(tap.GAIA_ARCHIVE) is None
    assert "anonymous" in caplog.text


def test_the_login_result_is_cached_so_workers_do_not_relogin(monkeypatch):
    """Three parallel block workers must share one session, one cookie.

    Logging in again can invalidate the session the other threads are already
    using, so the login is serialised and cached.
    """
    sentinel = object()
    logins = []

    def fake_login():
        logins.append(1)
        monkeypatch.setattr(tap, "_gaia_session", sentinel)
        return sentinel

    monkeypatch.setattr(tap, "_gaia_session", None)
    monkeypatch.setattr(tap, "_gaia_login", fake_login)
    results = [tap.gaia_session(tap.GAIA_ARCHIVE) for _ in range(3)]
    assert results == [sentinel] * 3
    assert len(logins) == 1
