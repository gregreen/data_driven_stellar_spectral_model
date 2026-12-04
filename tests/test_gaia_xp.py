"""Offline tests for the Gaia XP download path and the projection observable.

No network: the DDS is replaced by a fake session that returns a small VOTable,
so the request construction, polling, parsing and storage can all be checked
while the real service is busy.
"""

from __future__ import annotations

import io

import h5py
import numpy as np
import pytest
from astropy.table import Table

from ssm import gaia_xp
from ssm.observables.gaia_xp import (
    FLUX_UNIT_W_M2_NM,
    XPObservation,
    box_projection,
    observations_from_table,
    projection_matrix,
    residual,
)


# ---------------------------------------------------------------------------
# Token resolution
# ---------------------------------------------------------------------------
def test_load_token_from_file(tmp_path, monkeypatch):
    path = tmp_path / "token"
    path.write_text("  abcdef123\n")
    monkeypatch.delenv("AIP_TOKEN", raising=False)
    assert gaia_xp.load_token(path) == "abcdef123"


def test_load_token_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AIP_TOKEN", "from-env")
    assert gaia_xp.load_token() == "from-env"


def test_load_token_missing_explains_where_to_put_it(monkeypatch, tmp_path):
    monkeypatch.delenv("AIP_TOKEN", raising=False)
    monkeypatch.setattr(
        gaia_xp, "TOKEN_CANDIDATES", (tmp_path / "nope", tmp_path / "also-nope")
    )
    with pytest.raises(RuntimeError, match="~/.config/ssm/aip_token"):
        gaia_xp.load_token()


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------
class _Session:
    """Just enough of ``requests.Session`` for the client's constructor."""

    def __init__(self):
        self.headers = {}


def test_adql_selects_the_source_ids_and_the_defaults_are_dr4():
    client = gaia_xp.GaiaDDS(token="t", session=_Session())
    assert client.source_table == "gaiadr4.gaia_source"
    assert client.table_name == "xp_continuous_mean_spectrum"
    assert "TAP_UPLOAD.ids" in client.adql([1, 2, 3])


def test_the_query_never_carries_the_ids_themselves():
    """A thousand ids in the query text is 20 KB the server must parse per job."""
    client = gaia_xp.GaiaDDS(token="t", session=_Session())
    ids = [1021313540470998016 + i for i in range(1000)]
    query = client.adql(ids)

    assert "IN (" not in query
    assert str(ids[0]) not in query
    assert len(query) < 200
    # ... they travel as a table instead
    upload = client.upload(ids)
    assert upload["data"]["UPLOAD"] == "ids,param:{}".format(client.upload_field)
    name, payload, mime = upload["files"][client.upload_field]
    assert mime == "application/x-votable+xml"
    assert str(ids[0]).encode() in payload


def test_requests_are_chunked_at_the_service_limit():
    blocks = gaia_xp._chunks(list(range(2500)), gaia_xp.MAX_ROWS)
    assert gaia_xp.MAX_ROWS == 1000
    assert [len(b) for b in blocks] == [1000, 1000, 500]


def test_the_session_gets_the_token_header():
    session = _Session()
    gaia_xp.GaiaDDS(token="secret", session=session)
    assert session.headers["Authorization"] == "Token secret"


# ---------------------------------------------------------------------------
# Normalising the delivered table
# ---------------------------------------------------------------------------
def _delivery_table(n: int = 2, n_coeff: int = 55) -> Table:
    rng = np.random.default_rng(0)
    table = Table()
    table["source_id"] = np.arange(n, dtype=np.int64) + 100
    table["solution_id"] = np.full(n, 7, dtype=np.int64)
    for kind in ("bp", "rp"):
        table[f"{kind}_coefficients"] = rng.normal(size=(n, n_coeff)).astype("f4")
        table[f"{kind}_coefficient_errors"] = np.full((n, n_coeff), 0.01, "f4")
        corr = np.tile(np.eye(n_coeff).ravel(), (n, 1)).astype("f4")
        table[f"{kind}_coefficient_correlations"] = corr
        table[f"{kind}_n_relevant_bases"] = np.full(n, n_coeff, dtype=np.int64)
    table["spec_proc_flag"] = np.full(n, 2, dtype=np.int64)
    return table


def test_table_to_arrays_squares_the_correlations():
    arrays = gaia_xp.table_to_arrays(_delivery_table(n=2, n_coeff=5))
    assert arrays["source_id"].tolist() == [100, 101]
    assert arrays["bp_coefficients"].shape == (2, 5)
    assert arrays["bp_correlations"].shape == (2, 5, 5)
    assert arrays["rp_coefficients"].shape == (2, 5)
    assert "spec_proc_flag" in arrays


def test_coefficient_covariance_scales_by_the_errors():
    arrays = gaia_xp.table_to_arrays(_delivery_table(n=1, n_coeff=4))
    arrays["bp_errors"] = np.array([[2.0, 3.0, 4.0, 5.0]])
    arrays["bp_correlations"] = np.eye(4)[None, :, :]
    cov = gaia_xp.coefficient_covariance(arrays, "bp", 0)
    assert np.allclose(np.diag(cov), [4.0, 9.0, 16.0, 25.0])


# ---------------------------------------------------------------------------
# Download driver with a fake client
# ---------------------------------------------------------------------------
class _FakeClient:
    def __init__(self, table):
        self.table = table
        self.table_name = "xp_continuous_mean_spectrum"
        self.calls = []

    def fetch_block(self, ids):
        self.calls.append(list(ids))
        return self.table, "job-1"


def test_download_xp_writes_hdf5(tmp_path):
    client = _FakeClient(_delivery_table(n=2, n_coeff=5))
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([100, 101], out=out, client=client, keep_raw=False, force=True)
    data = gaia_xp.load_xp(out)
    assert data["source_id"].tolist() == [100, 101]
    assert data["bp_coefficients"].shape == (2, 5)
    assert client.calls == [[100, 101]]


def test_download_xp_keeps_going_when_a_block_fails(tmp_path):
    class Flaky(_FakeClient):
        def fetch_block(self, ids):
            if not self.calls:
                self.calls.append(list(ids))
                raise RuntimeError("gateway timeout")
            return super().fetch_block(ids)

    client = Flaky(_delivery_table(n=2, n_coeff=5))
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp(
        [100, 101, 200, 201],
        out=out,
        client=client,
        keep_raw=False,
        force=True,
        max_rows=2,
    )
    data = gaia_xp.load_xp(out)
    assert len(data["source_id"]) == 2  # only the surviving block


def test_download_xp_reuses_the_cached_blocks(tmp_path):
    client = _FakeClient(_delivery_table(n=2, n_coeff=5))
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([100, 101], out=out, client=client, keep_raw=False, force=True)
    out.unlink()

    class Offline(_FakeClient):
        def fetch_block(self, ids):
            raise RuntimeError("archive down")

    offline = Offline(client.table)
    gaia_xp.download_xp([100, 101], out=out, client=offline, keep_raw=False)
    data = gaia_xp.load_xp(out)
    assert data["source_id"].tolist() == [100, 101]
    assert offline.calls == []  # nothing was asked of the archive


# ---------------------------------------------------------------------------
# Observable
# ---------------------------------------------------------------------------
def test_box_projection_rows_average_the_model_bins():
    lam_model = np.linspace(300.0, 1100.0, 801)
    lam_samples = np.array([400.0, 500.0, 600.0])
    matrix = box_projection(lam_model, lam_samples)
    assert matrix.shape == (3, 801)
    filled = matrix.sum(axis=1)
    assert np.allclose(filled, 1.0)          # every sample sees some bins
    assert np.all(matrix >= 0.0)


def test_projection_matrix_reads_a_file_when_present(tmp_path):
    lam_model = np.linspace(300.0, 1100.0, 801)
    lam_samples = np.linspace(400.0, 600.0, 5)
    real = np.ones((5, 801)) / 801.0
    path = tmp_path / "P_bp.npy"
    np.save(path, real)
    matrix = projection_matrix("bp", lam_model, lam_samples, path=path)
    assert np.allclose(matrix, real)


class _Spectrum:
    def __init__(self, ln_f, lam):
        self.ln_f = np.asarray(ln_f, dtype=float)
        self.lam = np.asarray(lam, dtype=float)


def test_residual_whitens_by_the_covariance(tmp_path, monkeypatch):
    # The placeholder path must be used here: the real matrices only apply to
    # the model grid, and an installed one would (correctly) refuse this grid.
    monkeypatch.setattr(
        "ssm.observables.gaia_xp.PROJECTION_DIR", tmp_path / "no-matrices"
    )
    lam_model = np.linspace(300.0, 1100.0, 801)
    samples = np.linspace(400.0, 600.0, 4)
    flat = np.log(1.0 / FLUX_UNIT_W_M2_NM) * np.ones_like(lam_model)
    spectrum = _Spectrum(flat, lam_model)

    flux = np.full(4, 1.0)
    cov = np.eye(4) * 0.25
    obs = XPObservation(flux=flux, covariance=cov, wavelength=samples)

    r = np.asarray(residual(spectrum, obs, "bp"))
    # Prediction is 1.0 up to float32 rounding (JAX runs in float32 by
    # default), so the residual is the whitened zero-vector.
    assert np.allclose(r, 0.0, atol=1e-4)

    shifted = XPObservation(flux=flux + 0.5, covariance=cov, wavelength=samples)
    r = np.asarray(residual(spectrum, shifted, "bp"))
    # sigma = 0.5, offset 0.5 -> every whitened residual is 1.
    assert np.allclose(r, 1.0, atol=1e-4)


def test_observations_from_table_skips_rows_without_spectra():
    data = {
        "bp_flux": np.ones((2, 3)),
        "bp_cov": np.tile(np.eye(3), (2, 1, 1)),
        "bp_wavelength": np.array([1.0, 2.0, 3.0]),
        "rp_flux": np.full((2, 3), np.nan),
        "rp_cov": np.tile(np.eye(3), (2, 1, 1)),
        "rp_wavelength": np.array([1.0, 2.0, 3.0]),
    }
    obs = observations_from_table(data, 0)
    assert "bp" in obs and "rp" not in obs


def test_observations_from_stored_coefficients():
    """The columns ``download-xp`` writes feed the observable directly."""
    from ssm.observables.gaia_xp import observations_from_coefficients

    n, width = 2, 5
    packed = np.tile(np.full(width * (width - 1) // 2, 0.2), (n, 1))
    data = {
        "bp_coefficients": np.ones((n, width)),
        "bp_errors": np.full((n, width), 0.1),
        "bp_correlations": packed,
        "rp_coefficients": np.full((n, width), np.nan),   # unmeasured star
        "rp_errors": np.full((n, width), 0.1),
        "rp_correlations": packed,
    }
    obs = observations_from_coefficients(data, 0)
    assert set(obs) == {"bp"}                             # RP is all-NaN
    assert obs["bp"].flux.shape == (width,)
    chol = obs["bp"].cholesky
    assert chol.shape == (width, width)
    assert np.all(np.isfinite(chol))
    assert observations_from_table(data, 0)["bp"].flux.shape == (width,)


# ---------------------------------------------------------------------------
# What the archive really delivers
# ---------------------------------------------------------------------------
def _packed_index(i, j):
    """Position of the lower-triangle entry ``(i, j)`` (``i > j``) in the pack."""
    rows, columns = np.tril_indices(max(i, j) + 1, -1)
    return int(np.where((rows == i) & (columns == j))[0][0])


def test_packed_correlations_are_unpacked_into_a_symmetric_matrix():
    side = 4
    rows, columns = np.tril_indices(side, -1)
    rho = np.arange(1.0, len(rows) + 1) / 10.0            # 6 values per source
    packed = np.tile(rho, (2, 1))
    out = gaia_xp._unpack_correlations(packed, side)
    assert out.shape == (2, side, side)
    assert np.allclose(np.diagonal(out, axis1=1, axis2=2), 1.0)
    assert np.allclose(out, np.transpose(out, (0, 2, 1)))
    assert np.allclose(out[0, rows, columns], rho)
    # The mirror image of a packed value is the same number.
    assert np.isclose(out[0, 0, 3], rho[_packed_index(3, 0)])


def test_real_delivery_shapes_round_trip(tmp_path):
    """51 BP / 55 RP coefficients and the packed triangles of the archive."""
    n, bp, rp = 3, 51, 55
    table = Table()
    table["source_id"] = np.arange(n, dtype=np.int64)
    for kind, width in (("bp", bp), ("rp", rp)):
        table[f"{kind}_coefficients"] = np.ones((n, width))
        table[f"{kind}_coefficient_errors"] = np.full((n, width), 0.1)
        # Object column of variable-length arrays, as astropy reads a VOTable.
        packed = [np.ones(width * (width - 1) // 2, dtype=float)] * n
        column = np.empty(n, dtype=object)
        for i, value in enumerate(packed):
            column[i] = value
        table[f"{kind}_coefficient_correlations"] = column
        table[f"{kind}_n_relevant_bases"] = np.full(n, width)
    table["spec_proc_flag"] = np.full(n, 2)

    arrays = gaia_xp.table_to_arrays(table)
    assert arrays["bp_correlations"].shape == (n, bp, bp)
    assert arrays["rp_correlations"].shape == (n, rp, rp)
    covariance = gaia_xp.coefficient_covariance(arrays, "rp", 0)
    assert covariance.shape == (rp, rp)
    assert np.allclose(np.diag(covariance), 0.01)


def test_a_submission_reply_yields_the_job_id():
    class Reply:
        def __init__(self, text="", headers=None):
            self.text = text
            self.headers = headers or {}

    xml = "<uws:job><uws:jobId>2f0b2a54-0be4-4ec9-9fb6-1b40a0d4ac4f</uws:jobId></uws:job>"
    assert gaia_xp._job_id_from_response(Reply(xml)) == "2f0b2a54-0be4-4ec9-9fb6-1b40a0d4ac4f"
    redirect = Reply(headers={"Location": "https://gaia.aip.de/tap/async/abc-123"})
    assert gaia_xp._job_id_from_response(redirect) == "abc-123"


# ---------------------------------------------------------------------------
# Incremental downloads: ask only for what is not on disk
# ---------------------------------------------------------------------------
def _table_for(ids, n_coeff: int = 5) -> Table:
    """A delivery table holding exactly ``ids``."""
    ids = list(ids)
    n = len(ids)
    table = Table()
    table["source_id"] = np.asarray(ids, dtype=np.int64)
    rng = np.random.default_rng(len(ids))
    for kind in ("bp", "rp"):
        table[f"{kind}_coefficients"] = rng.normal(size=(n, n_coeff)).astype("f4")
        table[f"{kind}_coefficient_errors"] = np.full((n, n_coeff), 0.01, "f4")
        table[f"{kind}_coefficient_correlations"] = np.tile(
            np.eye(n_coeff).ravel(), (n, 1)
        ).astype("f4")
        table[f"{kind}_n_relevant_bases"] = np.full(n, n_coeff, dtype=np.int64)
    table["spec_proc_flag"] = np.full(n, 2, dtype=np.int64)
    return table


class _IdClient:
    """Fake service that serves whatever ids it is asked for."""

    table_name = "fake"
    release = "gaiadr4"

    def __init__(self, withhold=()):
        self.calls = []
        self.withhold = set(withhold)

    def fetch_block(self, ids):
        self.calls.append(list(ids))
        return _table_for([i for i in ids if i not in self.withhold]), "job"


def test_a_second_run_requests_nothing(tmp_path):
    client = _IdClient()
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=client, keep_raw=False)
    assert client.calls == [[1, 2, 3, 4]]

    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=client, keep_raw=False)
    assert client.calls == [[1, 2, 3, 4]]          # unchanged: nothing was missing
    assert gaia_xp.stored_source_ids(out).tolist() == [1, 2, 3, 4]


def test_a_growing_sample_only_fetches_the_delta(tmp_path):
    client = _IdClient()
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([1, 2], out=out, client=client, keep_raw=False)
    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=client, keep_raw=False, max_rows=2)
    assert client.calls == [[1, 2], [3, 4]]
    assert gaia_xp.stored_source_ids(out).tolist() == [1, 2, 3, 4]


def test_a_lost_block_is_filled_in_by_the_next_run(tmp_path):
    """The overnight failure: one block is skipped, so a rerun must notice."""
    out = tmp_path / "xp.h5"
    lossy = _IdClient(withhold={3})
    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=lossy, keep_raw=False)
    assert gaia_xp.stored_source_ids(out).tolist() == [1, 2, 4]

    healthy = _IdClient()
    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=healthy, keep_raw=False)
    assert healthy.calls == [[3]]
    assert gaia_xp.stored_source_ids(out).tolist() == [1, 2, 3, 4]


def test_cached_blocks_supply_stars_the_output_file_lacks(tmp_path):
    """A previous differently-blocked run left spectra behind: reuse them."""
    from ssm import io as ssm_io

    out = tmp_path / "xp.h5"
    cache = tmp_path / "xp_blocks"
    cache.mkdir()
    piece = gaia_xp.table_to_arrays(_table_for([3, 4]))
    ssm_io.write_h5(cache / "block_0000_deadbeef.h5", piece)
    np.save(cache / "block_0000_deadbeef.ids.npy", piece["source_id"])

    client = _IdClient()
    gaia_xp.download_xp([1, 2, 3, 4], out=out, client=client, keep_raw=False)
    assert client.calls == [[1, 2]]                # 3 and 4 came from the cache
    assert gaia_xp.stored_source_ids(out).tolist() == [1, 2, 3, 4]


def test_force_ignores_what_is_already_there(tmp_path):
    client = _IdClient()
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([1, 2], out=out, client=client, keep_raw=False)
    gaia_xp.download_xp([1, 2], out=out, client=client, keep_raw=False, force=True)
    assert client.calls == [[1, 2], [1, 2]]


def test_an_already_complete_sample_makes_no_request(tmp_path):
    client = _IdClient()
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([7], out=out, client=client, keep_raw=False)
    gaia_xp.download_xp([7], out=out, client=client, keep_raw=False)
    assert len(client.calls) == 1


def test_deliveries_are_stored_as_hdf5_not_ascii_votable(tmp_path):
    """keep_raw must not inflate a binary delivery into text (see write_delivery)."""
    import os

    table = _delivery_table(n=200, n_coeff=51)
    path = gaia_xp.write_delivery(tmp_path / "block_0000.h5", table)

    assert path.suffix == ".h5"
    with h5py.File(path, "r") as handle:
        assert handle.attrs["n_rows"] == 200
        assert list(handle.attrs["columns"][:3]) == [
            b"source_id",
            b"solution_id",
            b"bp_coefficients",
        ]
        # array columns keep the delivered shape and width
        assert handle["bp_coefficients"].shape == (200, 51)
        assert handle["bp_coefficients"].dtype == np.dtype("f4")
        assert handle["bp_coefficient_correlations"].shape == (200, 51 * 51)

    # the point of the change: the bytes on disk are the delivered numbers
    n_values = 200 * ((51 + 51 + 51 * 51) + (55 + 55 + 55 * 55))
    assert os.path.getsize(path) < 1.2 * n_values * 4


def test_download_xp_keeps_raw_blocks_as_hdf5(tmp_path, monkeypatch):
    monkeypatch.setattr(gaia_xp, "RAW_DIR", tmp_path / "raw")
    out = tmp_path / "xp.h5"
    gaia_xp.download_xp([1, 2], out=out, client=_IdClient(), keep_raw=True)
    raw_dir = tmp_path / "raw" / "gaia_xp" / "gaiadr4"
    kept = list(raw_dir.glob("delivery_*.h5"))
    assert kept, "the delivered table should be kept as HDF5"
    assert not list(raw_dir.glob("*.vot")), "no ASCII VOTable any more"
    # the name carries the provider and a digest of the ids, so two providers
    # (or two workers) never overwrite each other's delivery
    assert kept[0].name.startswith("delivery_")
    assert len(kept[0].stem.split("_")) == 4


def test_ragged_deliveries_are_padded_and_their_lengths_kept(tmp_path):
    """A row whose arrays differ in length cannot share one HDF5 dataset."""
    from ssm import io as ssm_io

    table = Table()
    table["source_id"] = np.array([1, 2], dtype=np.int64)
    table["bp_coefficients"] = np.array(
        [np.zeros(3, "f4"), np.arange(5, dtype="f4")], dtype=object
    )
    path = gaia_xp.write_delivery(tmp_path / "block_0000.h5", table)

    stored = ssm_io.read_h5(path)  # plain datasets: the shared reader handles them
    assert stored["source_id"].tolist() == [1, 2]
    assert stored["bp_coefficients"].shape == (2, 5)
    assert stored["bp_coefficients.lengths"].tolist() == [3, 5]
    assert np.isnan(stored["bp_coefficients"][0, 3])


def test_masked_columns_keep_their_mask(tmp_path):
    table = _delivery_table(n=3, n_coeff=4)
    table["spec_proc_flag"] = np.ma.array(
        [2, 2, 2], mask=[False, True, False], dtype=np.int64
    )
    path = gaia_xp.write_delivery(tmp_path / "block_0000.h5", table)
    with h5py.File(path, "r") as handle:
        assert handle["spec_proc_flag.masked"][:].tolist() == [False, True, False]


def test_narrowing_to_float32_only_happens_when_it_is_lossless(tmp_path):
    table = Table()
    table["exact"] = np.zeros((2, 2), dtype=np.float64)  # exactly representable
    table["inexact"] = np.full((2, 2), 0.1, dtype=np.float64)
    table["inexact"][0, 0] = 1.0 / 3.0
    path = gaia_xp.write_delivery(tmp_path / "d.h5", table)
    with h5py.File(path, "r") as handle:
        assert handle["exact"].dtype == np.dtype("f4")
        assert handle["inexact"].dtype == np.dtype("f8")


# ---------------------------------------------------------------------------
# Clearing the job backlog before submitting (AIP holds a connection per job)
# ---------------------------------------------------------------------------
def _minutes_ago(minutes: float) -> str:
    from datetime import datetime, timedelta, timezone

    stamp = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class _JobClient(gaia_xp.GaiaDDS):
    """AIP client whose job list and aborts are local."""

    def __init__(self, jobs, **kwargs):
        super().__init__(token="t", session=_Session(), **kwargs)
        self._jobs = list(jobs)
        self.aborted = []
        self.destroyed = []
        self.submitted = []

    def jobs(self):
        return [dict(job) for job in self._jobs]

    def abort_job(self, job_url):
        self.aborted.append(job_url.rsplit("/", 1)[-1])
        return True

    def destroy_job(self, job_id):
        self.destroyed.append(job_id)
        return True

    def _request(self, what, method, url, **kwargs):
        if method == "POST" and url.endswith("/async"):
            self.submitted.append(kwargs["data"]["QUERY"])

            class _R:
                status_code = 303
                headers = {"Location": "https://gaia.aip.de/tap/async/job-new"}
                text = ""

            return _R()
        raise AssertionError(f"unexpected request: {method} {url}")


def test_a_stale_pending_job_is_aborted_before_a_new_submission():
    client = _JobClient(
        [
            {"id": "old-pending", "phase": "PENDING", "creation": _minutes_ago(45)},
            {"id": "fresh-pending", "phase": "PENDING", "creation": _minutes_ago(1)},
            {"id": "done", "phase": "COMPLETED", "creation": _minutes_ago(300)},
        ]
    )
    client.submit_query("SELECT 1")

    assert client.aborted == ["old-pending"]
    assert client.submitted == ["SELECT 1"]


def test_a_running_job_is_only_aborted_when_it_looks_hung():
    client = _JobClient(
        [
            {"id": "slow-but-working", "phase": "EXECUTING", "creation": _minutes_ago(20)},
            {"id": "hung", "phase": "EXECUTING", "creation": _minutes_ago(200)},
        ]
    )
    client.drain_stale_jobs()
    assert client.aborted == ["hung"]


def test_an_unparsable_creation_time_is_left_alone():
    client = _JobClient([{"id": "mystery", "phase": "PENDING", "creation": ""}])
    assert client.drain_stale_jobs() == []


def test_a_failing_job_list_does_not_block_the_submission():
    class _Blind(_JobClient):
        def jobs(self):
            raise RuntimeError("HTTP 504")

    client = _Blind([])
    assert client.drain_stale_jobs() == []
    client.submit_query("SELECT 2")
    assert client.submitted == ["SELECT 2"]


def test_the_sweep_runs_at_most_once_per_interval(monkeypatch):
    client = _JobClient(
        [{"id": "old", "phase": "PENDING", "creation": _minutes_ago(45)}],
        drain_interval=120.0,
    )
    clock = iter([1000.0, 1030.0, 1400.0])
    monkeypatch.setattr(gaia_xp.time, "monotonic", lambda: next(clock))

    client._maybe_drain()   # first call: drains
    client._maybe_drain()   # 30 s later: skipped
    client._maybe_drain()   # 400 s later: drains again
    assert client.aborted == ["old", "old"]


def test_job_ages_come_from_the_creation_time():
    assert gaia_xp._job_age_minutes("") is None
    assert gaia_xp._job_age_minutes("not-a-date") is None
    age = gaia_xp._job_age_minutes(_minutes_ago(30))
    assert 29.5 < age < 30.5


def test_finished_jobs_are_deleted_so_their_results_stop_counting():
    client = _JobClient(
        [
            {"id": "done-old", "phase": "COMPLETED", "creation": _minutes_ago(120)},
            {"id": "done-new", "phase": "COMPLETED", "creation": _minutes_ago(2)},
            {"id": "errored-old", "phase": "ERROR", "creation": _minutes_ago(90)},
        ],
        keep_minutes=30.0,
    )
    freed = client.drain_stale_jobs()

    assert client.destroyed == ["done-old", "errored-old"]
    assert "done-new" not in client.destroyed
    assert sorted(freed) == ["done-old", "errored-old"]


def test_a_job_that_cannot_be_deleted_is_not_reported_as_freed():
    class _Stubborn(_JobClient):
        def destroy_job(self, job_id):
            return False

    client = _Stubborn(
        [{"id": "done", "phase": "COMPLETED", "creation": _minutes_ago(120)}]
    )
    assert client.drain_stale_jobs() == []


def test_prefetch_reports_progress_while_it_works(tmp_path):
    """A batch can take hours; the caller must hear about it before it ends."""
    from ssm.xp_dispatch import prefetch_parallel

    seen = []
    prefetch_parallel(
        [1, 2, 3],
        plan="aip:1:3",
        cache_dir=tmp_path,
        client_factory=lambda *a, **k: _IdClient(),
        progress=seen.append,
    )
    assert seen and seen[-1] == 3


def test_a_batch_that_returns_far_less_than_it_asked_for_is_flagged():
    """The check that would have caught a whole night of DR3 ids hitting DR4."""
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from xp_harvest import yield_is_suspicious

    assert yield_is_suspicious(5, 1000)     # the night's signature
    assert yield_is_suspicious(51, 4000)
    assert not yield_is_suspicious(900, 1000)
    assert not yield_is_suspicious(0, 50)    # queue remainders are not evidence
