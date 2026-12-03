"""Offline tests for the Gaia Archive backend, the sampler and the merger.

No network: ``GaiaArchive`` takes any object that quacks like ``astroquery.gaia``
(``launch_job``, ``remove_jobs``, ``load_data``), so the DR3 -> DR4 mapping, the
job cleanup and the credential handling can all be checked locally.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from ssm import gaia_xp


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
def test_credentials_are_read_from_the_documented_location(tmp_path, monkeypatch):
    monkeypatch.delenv(gaia_xp.CREDENTIALS_ENV, raising=False)
    path = tmp_path / "gaia_cred"
    path.write_text("someone\nsecret\n")
    monkeypatch.setattr(gaia_xp, "CREDENTIALS_CANDIDATES", (path,))
    assert gaia_xp._require_credentials() == path


def test_credentials_can_come_from_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "cred"
    path.write_text("user\npass\n")
    monkeypatch.setenv(gaia_xp.CREDENTIALS_ENV, str(path))
    assert gaia_xp._require_credentials() == path


def test_a_missing_credential_file_explains_what_to_create(monkeypatch, tmp_path):
    monkeypatch.delenv(gaia_xp.CREDENTIALS_ENV, raising=False)
    monkeypatch.setattr(gaia_xp, "CREDENTIALS_CANDIDATES", (tmp_path / "nope",))
    with pytest.raises(RuntimeError, match="gaia_cred"):
        gaia_xp._require_credentials()


def test_a_one_line_credential_file_is_rejected(tmp_path):
    path = tmp_path / "gaia_cred"
    path.write_text("only-a-username\n")
    with pytest.raises(RuntimeError, match="two lines"):
        gaia_xp._require_credentials(path)


def test_the_error_never_contains_the_password(tmp_path, monkeypatch):
    path = tmp_path / "gaia_cred"
    path.write_text("user\nhunter2\n")
    monkeypatch.setattr(gaia_xp, "CREDENTIALS_CANDIDATES", (path,))
    with pytest.raises(RuntimeError) as excinfo:
        gaia_xp._require_credentials(tmp_path / "missing")
    assert "hunter2" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# A stand-in for astroquery.gaia
# ---------------------------------------------------------------------------
class _Job:
    def __init__(self, table, jobid=None):
        self.table = table
        self.jobid = jobid

    def get_results(self):
        return self.table


class _Bundle:
    def __init__(self, table):
        self.table = table

    def to_table(self):
        return self.table


class _FakeGaia:
    def __init__(self, tables=(), bundle=None):
        self.tables = list(tables)
        self.bundle = bundle
        self.removed = []
        self.loaded = []
        self.queries = []

    def launch_job(self, adql):
        self.queries.append(adql)
        return _Job(self.tables.pop(0), jobid="job-1")

    def remove_jobs(self, job_ids):
        self.removed.append(list(job_ids))

    def load_data(self, ids=None, **kwargs):
        self.loaded.append(list(ids))
        return {"bundle": [_Bundle(self.bundle)]}


def _neighbourhood(rows):
    table = Table(names=("source_id", "dr3_source_id", "angular_distance", "probable_match"),
                  dtype=("i8", "i8", "f8", "bool"))
    for dr4, dr3, separation, probable in rows:
        table.add_row((dr4, dr3, separation, probable))
    return table


# ---------------------------------------------------------------------------
# DR3 -> DR4 mapping
# ---------------------------------------------------------------------------
def test_mapping_prefers_the_probable_match_then_the_nearest():
    table = _neighbourhood(
        [
            (1001, 1, 1.0e-6, True),     # 0.36 arcsec, probable
            (1002, 1, 1.0e-8, False),    # nearest but not probable
            (1003, 2, 5.0e-6, False),    # only candidate for id 2
            (1004, 3, 2.0e-6, True),
            (1005, 3, 1.0e-6, True),     # nearer probable match for id 3
        ]
    )
    client = gaia_xp.GaiaArchive(gaia=_FakeGaia([table]), logged_in=True)
    mapping = client.map_ids([1, 2, 3, 4])

    assert mapping["dr3_source_id"].tolist() == [1, 2, 3]
    # id 1 keeps the probable match even though 1002 is nearer.
    assert mapping["source_id"].tolist() == [1001, 1003, 1005]
    assert mapping["probable_match"].tolist() == [True, False, True]
    # id 4 has no counterpart at all and is dropped.
    assert 4 not in mapping["dr3_source_id"]


def test_mapping_returns_dr4_ids_in_the_requested_order():
    table = _neighbourhood([(10, 7, 1e-9, True), (20, 5, 1e-9, True)])
    client = gaia_xp.GaiaArchive(gaia=_FakeGaia([table]), logged_in=True)
    mapping = client.map_ids([5, 7])
    assert mapping["dr3_source_id"].tolist() == [5, 7]
    assert mapping["source_id"].tolist() == [20, 10]


def test_mapping_queries_in_blocks():
    """A long id list is split so the ADQL text stays a sane size."""
    table = _neighbourhood([(i, i, 1e-9, True) for i in (1, 2, 3)])
    fake = _FakeGaia([table, table])   # one reply per block
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True, map_block=2)
    mapping = client.map_ids([1, 2, 3])
    assert len(fake.queries) == 2
    assert mapping["source_id"].tolist() == [1, 2, 3]


# ---------------------------------------------------------------------------
# Quota hygiene and the spectra fetch
# ---------------------------------------------------------------------------
def test_a_synchronous_query_still_frees_an_existing_job():
    """The account holds only so much result space, so jobs must not pile up."""
    table = Table({"source_id": [1, 2]})
    fake = _FakeGaia([table])
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True)
    client.tap("SELECT 1")
    assert fake.removed == [["job-1"]]


def test_no_removal_is_attempted_when_the_job_has_no_id():
    class NoId(_Job):
        pass

    table = Table({"source_id": [1]})
    fake = _FakeGaia([table])
    fake.launch_job = lambda adql: NoId(table, jobid=None)
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True)
    client.tap("SELECT 1")
    assert fake.removed == []


def test_fetch_block_returns_the_first_table_of_the_bundle():
    delivered = Table({"source_id": [7, 8], "bp_coefficients": [np.ones(3), np.zeros(3)]})
    fake = _FakeGaia(bundle=delivered)
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True)
    table, label = client.fetch_block([7, 8])
    assert label == "archive"
    assert len(table) == 2
    assert fake.loaded == [[7, 8]]


def test_the_archive_client_requests_the_dr4_mean_spectra():
    client = gaia_xp.GaiaArchive(gaia=_FakeGaia(), logged_in=True)
    assert client.retrieval_type == "MEAN_SPECTRUM_XP"
    assert client.data_structure == "DATAMODEL_GAIA"
    assert client.release == "Gaia DR4"


# ---------------------------------------------------------------------------
# Merging shards
# ---------------------------------------------------------------------------
def test_merging_shards_deduplicates_and_sorts(tmp_path):
    from ssm import io as ssm_io

    first = tmp_path / "a.h5"
    second = tmp_path / "b.h5"
    ssm_io.write_h5(
        first,
        {"source_id": np.array([5, 1]), "bp_coefficients": np.ones((2, 2))},
        attrs={"x": 1},
    )
    ssm_io.write_h5(
        second,
        {"source_id": np.array([3, 5]), "bp_coefficients": np.zeros((2, 2))},
        attrs={"x": 2},
    )
    out = gaia_xp.merge_xp_files([first, second], tmp_path / "merged.h5")
    data = gaia_xp.load_xp(out)
    assert data["source_id"].tolist() == [1, 3, 5]
    assert data["bp_coefficients"].shape == (3, 2)


def test_merging_is_skipped_when_the_output_exists(tmp_path):
    from ssm import io as ssm_io

    shard = tmp_path / "a.h5"
    ssm_io.write_h5(shard, {"source_id": np.array([1])})
    out = gaia_xp.merge_xp_files([shard], tmp_path / "merged.h5")
    again = gaia_xp.merge_xp_files([shard], out)
    assert again == out


class _DroppingGaia(_FakeGaia):
    """Drops any retrieval larger than ``tolerated`` ids, like the gateway does."""

    def __init__(self, bundle, tolerated):
        super().__init__(bundle=bundle)
        self.tolerated = tolerated

    def load_data(self, ids=None, **kwargs):
        if len(ids) > self.tolerated:
            raise ConnectionError("Remote end closed connection without response")
        return super().load_data(ids=ids, **kwargs)


def test_a_dropped_retrieval_is_split_instead_of_lost():
    delivered = Table({"source_id": [1]})
    fake = _DroppingGaia(delivered, tolerated=4)
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True, attempts=1)
    client.fetch_block(list(range(16)))

    # 16 -> 8 -> 4, and every id is still requested
    assert client.batch_cap == 4
    assert sorted(i for call in fake.loaded for i in call) == list(range(16))
    assert all(len(call) <= 8 for call in fake.loaded)


def test_the_smaller_retrieval_size_is_kept_for_later_calls():
    delivered = Table({"source_id": [1]})
    fake = _DroppingGaia(delivered, tolerated=4)
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True, attempts=1)

    client.fetch_block(list(range(16)))
    dropped = len(fake.loaded)
    client.fetch_block(list(range(100, 116)))
    # no further oversize attempt: the client starts at the size that worked
    assert len(fake.loaded) - dropped == 4
    assert all(len(call) <= 4 for call in fake.loaded[dropped:])


def test_a_single_unretrievable_source_still_raises():
    fake = _DroppingGaia(Table({"source_id": [1]}), tolerated=0)
    client = gaia_xp.GaiaArchive(gaia=fake, logged_in=True, attempts=1)
    with pytest.raises(RuntimeError, match="archive retrieval"):
        client.fetch_block([5])
