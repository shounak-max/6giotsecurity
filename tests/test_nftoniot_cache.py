"""Regression tests for source- and configuration-bound NF-ToN-IoT caches."""

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fl_ids.data import nftoniot


def _write_fixture(path, values):
    pq.write_table(
        pa.table(
            {
                "Attack": ["Benign", "scanning", "ddos"],
                "Label": [0, 1, 1],
                "flow_value": values,
            }
        ),
        path,
    )


def test_source_hash_is_reused_for_unchanged_stat_and_refreshed_after_change(
    tmp_path, monkeypatch
):
    source_path = tmp_path / "source.parquet"
    source_path.write_bytes(b"initial dataset content")
    compute_hash = nftoniot._compute_sha256_file
    hash_calls = []

    def counting_compute_hash(path, chunk_size):
        hash_calls.append(path)
        return compute_hash(path, chunk_size)

    monkeypatch.setattr(nftoniot, "_compute_sha256_file", counting_compute_hash)

    initial_hash = nftoniot._sha256_file(str(source_path))
    initial_stat = source_path.stat()
    assert nftoniot._sha256_file(str(source_path)) == initial_hash
    assert len(hash_calls) == 1

    source_path.write_bytes(b"replacement content with a different size")
    changed_stat = source_path.stat()
    assert (
        changed_stat.st_size,
        changed_stat.st_mtime_ns,
    ) != (initial_stat.st_size, initial_stat.st_mtime_ns)

    changed_hash = nftoniot._sha256_file(str(source_path))
    assert changed_hash != initial_hash
    assert nftoniot._sha256_file(str(source_path)) == changed_hash
    assert len(hash_calls) == 2


def test_sample_cache_is_invalidated_by_source_content_and_config(tmp_path, monkeypatch):
    source_path = tmp_path / "source.parquet"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(nftoniot, "_get_sample_cache_dir", lambda: str(cache_dir))

    _write_fixture(source_path, [1.0, 2.0, 3.0])
    first_features, first_labels, _ = nftoniot.load_nf_ton_iot_v2(
        parquet_path=str(source_path), n_samples=None, random_state=7
    )

    # Keep the source path and sampling parameters unchanged while changing its bytes.
    source_stat = source_path.stat()
    _write_fixture(source_path, [10.0, 20.0, 30.0])
    os.utime(
        source_path,
        ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1_000_000_000),
    )
    changed_features, changed_labels, _ = nftoniot.load_nf_ton_iot_v2(
        parquet_path=str(source_path), n_samples=None, random_state=7
    )
    assert not np.array_equal(first_features["flow_value"], changed_features["flow_value"])
    assert np.array_equal(first_labels, changed_labels)
    assert len(list(cache_dir.glob("*.parquet"))) == 2

    # Binary mode is part of cache identity even for identical source bytes.
    _, binary_labels, _ = nftoniot.load_nf_ton_iot_v2(
        parquet_path=str(source_path), n_samples=None, random_state=7, binary=True
    )
    assert set(np.unique(binary_labels)) == {0, 1}
    assert len(list(cache_dir.glob("*.parquet"))) == 3
