import pandas as pd
import numpy as np
import pytest
from core.dataset_profiler import profile_dataframe, ingest_dataframe

def test_profile_numeric_column():
    df = pd.DataFrame({"revenue": [100.0, 200.0, np.nan, 400.0]})
    profile = profile_dataframe(df)
    assert "revenue" in profile
    assert profile["revenue"]["null_pct"] == 25.0
    assert profile["revenue"]["mean"] == pytest.approx(233.33, rel=0.01)
    assert profile["revenue"]["dtype"] == "float64"

def test_profile_categorical_column():
    df = pd.DataFrame({"region": ["North", "South", "North", None]})
    profile = profile_dataframe(df)
    assert profile["region"]["unique_count"] == 2
    assert profile["region"]["null_pct"] == 25.0

def test_profile_date_column():
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5)})
    profile = profile_dataframe(df)
    assert profile["date"]["is_datetime"] is True

def test_ingest_returns_slug(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    from unittest.mock import patch, MagicMock
    with patch("core.dataset_profiler.register_dataset"), \
         patch("core.dataset_profiler.get_engine") as mock_eng, \
         patch("core.dataset_profiler.index_dataset_in_chroma"):
        mock_engine_instance = MagicMock()
        mock_eng.return_value = mock_engine_instance
        # patch df.to_sql so it doesn't hit real DB
        with patch.object(df.__class__, "to_sql"):
            slug = ingest_dataframe(df, "my_data.csv")
    assert slug.startswith("d_") and len(slug) == 34

def test_profile_empty_dataframe():
    df = pd.DataFrame({"x": pd.Series([], dtype=float)})
    profile = profile_dataframe(df)
    assert profile["x"]["null_pct"] == 0.0
    assert profile["x"]["unique_count"] == 0


def test_legacy_uploads_publish_catalog_and_data_together(postgres_owner, monkeypatch):
    from sqlalchemy import inspect
    from sqlalchemy.exc import IntegrityError
    from core import dataset_profiler
    from db import postgres, vector_store

    with postgres_owner.begin() as connection:
        connection.exec_driver_sql("""
            CREATE TABLE datasets (
                name text CHECK (name <> 'reject.csv'), slug text UNIQUE, row_count integer,
                columns_json jsonb, profile_json jsonb, is_demo boolean,
                owner_only boolean, session_id text
            )
        """)
    monkeypatch.setattr(dataset_profiler, "get_engine", lambda: postgres_owner)
    monkeypatch.setattr(postgres, "get_engine", lambda: postgres_owner)
    monkeypatch.setattr(dataset_profiler, "index_dataset_in_chroma", lambda *_: None)
    monkeypatch.setattr(vector_store, "remove_dataset_from_chroma", lambda *_: None)
    first = ingest_dataframe(pd.DataFrame({"value": [1]}), "datasets.csv", session_id="synthetic-a")
    second = ingest_dataframe(pd.DataFrame({"value": [2]}), "datasets.csv", session_id="synthetic-b")
    with pytest.raises(IntegrityError):
        ingest_dataframe(pd.DataFrame({"value": [3]}), "reject.csv", session_id="synthetic-a")
    with postgres_owner.connect() as connection:
        assert set(inspect(connection).get_table_names()) == {"datasets", first, second}
        rows = connection.exec_driver_sql("SELECT slug, session_id FROM datasets ORDER BY session_id").all()
        assert rows == [(first, "synthetic-a"), (second, "synthetic-b")]
        assert connection.exec_driver_sql(f'SELECT value FROM "{first}"').scalar_one() == 1
        assert connection.exec_driver_sql(f'SELECT value FROM "{second}"').scalar_one() == 2
    with pytest.raises(PermissionError):
        postgres.delete_dataset(second, session_id="synthetic-a")
    postgres.delete_dataset(first, session_id="synthetic-a")
    with postgres_owner.connect() as connection:
        assert set(inspect(connection).get_table_names()) == {"datasets", second}
