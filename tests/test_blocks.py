"""The block store that makes a long survey run resumable."""

from __future__ import annotations

import numpy as np

from ssm.blocks import EMPTY, BlockStore


def test_blocks_round_trip_and_report_what_is_done(tmp_path):
    store = BlockStore(tmp_path, "unwise")
    assert store.count() == 0
    assert not store.done(0)

    store.write(0, {"sid": np.arange(3), "w1": np.ones(3)})
    store.write(1, {"sid": np.arange(3, 6), "w1": np.full(3, 2.0)})

    assert store.done(0) and store.done(1)
    assert store.indices() == [0, 1]
    assert store.count() == 2

    stacked = store.stack()
    assert stacked["sid"].tolist() == [0, 1, 2, 3, 4, 5]
    assert stacked["w1"].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]


def test_an_empty_block_is_recorded_so_it_is_not_retried(tmp_path):
    store = BlockStore(tmp_path, "sdss")
    store.write(7, {})
    assert store.done(7)                       # the query ran, it just found nothing
    assert store.read(7)[EMPTY].shape == (0,)
    assert store.stack() == {}                 # and it contributes no columns


def test_stacking_keeps_only_the_columns_every_block_has(tmp_path):
    store = BlockStore(tmp_path, "twomass")
    store.write(0, {"sid": np.arange(2), "j": np.ones(2)})
    store.write(1, {"sid": np.arange(2, 4)})   # the second block lost the j column
    assert store.stack()["sid"].tolist() == [0, 1, 2, 3]
    assert "j" not in store.stack()


def test_a_missing_block_can_be_dropped_for_a_refetch(tmp_path):
    store = BlockStore(tmp_path, "vvv")
    store.write(0, {"sid": np.arange(2)})
    store.write(1, {"sid": np.arange(2, 4)})
    assert store.drop([1]) == 1
    assert store.indices() == [0]
    assert store.drop([1]) == 0                # dropping twice is harmless


def test_indices_are_sorted_numerically_not_lexically(tmp_path):
    store = BlockStore(tmp_path, "jplus")
    for index in (2, 10, 1):
        store.write(index, {"sid": np.array([index])})
    assert store.indices() == [1, 2, 10]
