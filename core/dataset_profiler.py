from uuid import uuid4
from contextlib import nullcontext

import pandas as pd
import numpy as np
from sqlalchemy.engine import Connection

from db.postgres import get_engine, register_dataset
from db.vector_store import index_dataset_in_chroma


def profile_dataframe(df: pd.DataFrame) -> dict:
    profile = {}
    for col in df.columns:
        series = df[col]
        is_dt = pd.api.types.is_datetime64_any_dtype(series)
        is_num = pd.api.types.is_numeric_dtype(series) and not is_dt
        null_count = int(series.isna().sum())
        entry = {
            "dtype": str(series.dtype),
            "null_count": null_count,
            "null_pct": round(null_count / len(df) * 100, 2) if len(df) else 0.0,
            "unique_count": int(series.nunique()),
            "sample": [str(v) for v in series.dropna().head(3).tolist()],
            "is_datetime": is_dt,
        }
        if is_num:
            clean = series.dropna()
            def _safe(v):
                try:
                    f = float(v)
                    return f if np.isfinite(f) else None
                except (TypeError, ValueError):
                    return None
            if len(clean):
                entry.update({
                    "min": _safe(clean.min()),
                    "max": _safe(clean.max()),
                    "mean": _safe(clean.mean()),
                    "std": _safe(clean.std()) if len(clean) > 1 else None,
                })
        profile[col] = entry
    return profile


def infer_and_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object and ("date" in col.lower() or "time" in col.lower()):
            try:
                df[col] = pd.to_datetime(df[col])
            except Exception:
                pass
    return df


def ingest_dataframe(
    df: pd.DataFrame,
    filename: str,
    is_demo: bool = False,
    owner_only: bool = False,
    session_id: str | None = None,
    *,
    infer_dates: bool = True,
    connection: Connection | None = None,
    index_metadata: bool = True,
) -> str:
    if infer_dates:
        df = infer_and_parse_dates(df)
    slug = f"d_{uuid4().hex}"
    profile = profile_dataframe(df)
    with (nullcontext(connection) if connection is not None else get_engine().begin()) as conn:
        df.to_sql(slug, conn, if_exists="fail", index=False)
        register_dataset(
            filename, slug, df, profile,
            is_demo=is_demo,
            owner_only=owner_only,
            session_id=session_id,
            connection=conn,
        )
    if index_metadata:
        try:
            index_dataset_in_chroma(slug, df.columns.tolist(), profile)
        except Exception:
            # The authorized PostgreSQL catalog remains available if indexing fails.
            pass
    return slug


def read_uploaded_file(uploaded_file, *, nrows: int | None = None) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file, nrows=nrows)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file, nrows=nrows)
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")
