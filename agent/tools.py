import json
import datetime
import os
import re
import threading
from typing import Optional

import pandas as pd
from langchain.tools import tool
from sqlalchemy import Text, cast, func, select

from db.postgres import catalog_relation, get_read_connection, list_datasets_from_db
from core.anomaly import detect_anomalies, detect_trends

# Thread-local session context set by run_agent before each invocation
_ctx = threading.local()


def set_session_context(is_owner: bool = False, session_id: str | None = None) -> None:
    _ctx.is_owner = is_owner
    _ctx.session_id = session_id


def _get_ctx() -> dict:
    return {
        "is_owner": getattr(_ctx, "is_owner", False),
        "session_id": getattr(_ctx, "session_id", None),
    }


_ANALYSIS_ROW_LIMIT = 50_000


def _accessible_datasets() -> list[dict]:
    ctx = _get_ctx()
    return list_datasets_from_db(
        include_owner_only=ctx["is_owner"],
        session_id=ctx["session_id"],
    )


def _authorized_relation(table: str):
    dataset = next((item for item in _accessible_datasets() if item["slug"] == table), None)
    if dataset is None:
        raise PermissionError("Dataset unavailable in this session.")
    return catalog_relation(dataset)


def _read_analysis_columns(table: str, *names: str) -> pd.DataFrame:
    relation = _authorized_relation(table)
    if set(names).difference(relation.c.keys()):
        raise PermissionError("Column unavailable in this dataset.")
    query = select(*(relation.c[name] for name in dict.fromkeys(names))).limit(_ANALYSIS_ROW_LIMIT + 1)
    with get_read_connection() as connection:
        data = pd.read_sql(query, connection)
    if len(data) > _ANALYSIS_ROW_LIMIT:
        raise ValueError(f"Analysis requires a dataset with up to {_ANALYSIS_ROW_LIMIT:,} rows.")
    return data


@tool
def list_datasets(dummy: str = "") -> str:
    """List all datasets available in this session with their schemas. Always call this first."""
    try:
        ctx = _get_ctx()
        datasets = list_datasets_from_db(
            include_owner_only=ctx["is_owner"],
            session_id=ctx["session_id"],
        )
        if not datasets:
            return "No datasets loaded yet. Upload a CSV or Excel file to get started."
        lines = []
        for ds in datasets:
            cols = ds.get("columns_json") or []
            if isinstance(cols, str):
                cols = json.loads(cols)
            col_summary = ", ".join(f"{c['name']} ({c['dtype']})" for c in cols[:10])
            tag = " [demo]" if ds.get("is_demo") else (" [owner]" if ds.get("owner_only") else " [session]")
            lines.append(f"• {ds['slug']}{tag}: {ds['row_count']} rows | columns: {col_summary}")
        return "\n".join(lines)
    except Exception as e:
        return f"Error listing datasets: {e}"


@tool
def search_metadata_tool(query: str) -> str:
    """Find columns by name in this session's authorized dataset catalog."""
    try:
        terms = set(re.findall(r"[^\W_]+", query.casefold()))
        if not terms:
            return "No matching columns found."
        ctx = _get_ctx()
        datasets = list_datasets_from_db(include_owner_only=ctx["is_owner"], session_id=ctx["session_id"])
        matches = []
        for dataset in datasets:
            columns = dataset.get("columns_json") or []
            if isinstance(columns, str):
                columns = json.loads(columns)
            for column in columns:
                name = column["name"]
                words = set(re.findall(r"[^\W_]+", name.casefold()))
                if words & terms:
                    matches.append(f"table: {dataset['slug']}, column: {name}, type: {column['dtype']}")
                    if len(matches) == 8:
                        return "\n".join(matches)
        return "\n".join(matches) or "No matching columns found."
    except Exception:
        return "Dataset metadata is temporarily unavailable."


@tool
def read_dataset(
    table: str,
    columns: Optional[list[str]] = None,
    equals: Optional[dict[str, str]] = None,
    count_only: bool = False,
    limit: int = 100,
) -> str:
    """Read rows or count exact matches in one available dataset. Use catalog column names and text equality filters."""
    try:
        relation = _authorized_relation(table)
        names = relation.c.keys()
        selected = list(dict.fromkeys(columns or names))
        filters = equals or {}
        if set(selected).union(filters).difference(names):
            return "Access denied: column unavailable in this dataset."
        if not 1 <= limit <= 100 or len(filters) > 10 or any(len(value) > 2048 for value in filters.values()):
            return "Choose a preview limit of 1–100 rows and up to 10 short equality filters."
        if not count_only and not selected:
            return "This dataset has no columns to preview."

        conditions = [cast(relation.c[name], Text) == value for name, value in filters.items()]
        with get_read_connection() as connection:
            if count_only:
                count = connection.scalar(select(func.count()).select_from(relation).where(*conditions))
                return json.dumps({"total_rows": count})
            statement = select(*(relation.c[name] for name in selected)).where(*conditions).limit(limit + 1)
            rows = [dict(row) for row in connection.execute(statement).mappings()]
        visible = rows[:limit]
        return json.dumps({
            "preview": visible[:10], "all_rows": visible, "truncated": len(rows) > limit,
        }, default=str)
    except PermissionError as exc:
        return f"Access denied: {exc}"
    except Exception:
        return "Dataset rows are temporarily unavailable."


@tool
def compute_stats(table: str, column: str, metrics: Optional[list[str]] = None) -> str:
    """Compute statistics (sum, avg, median, std, min, max, count) on a numeric column."""
    if metrics is None:
        metrics = ["sum", "avg", "min", "max", "count", "std"]
    try:
        df = _read_analysis_columns(table, column)
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        metric_map = {
            "sum": lambda s: float(s.sum()),
            "avg": lambda s: float(s.mean()),
            "median": lambda s: float(s.median()),
            "std": lambda s: float(s.std()),
            "min": lambda s: float(s.min()),
            "max": lambda s: float(s.max()),
            "count": lambda s: int(s.count()),
        }
        result = {m: metric_map[m](series) for m in metrics if m in metric_map}
        return json.dumps({"column": column, "table": table, "stats": result}, default=str)
    except PermissionError as e:
        return f"Access denied: {e}"
    except Exception as e:
        return f"Stats error: {e}"


@tool
def detect_anomalies_tool(table: str, column: str, method: str = "both") -> str:
    """Detect anomalies/outliers in a numeric column using z-score and IQR methods."""
    try:
        df = _read_analysis_columns(table, column)
        result = detect_anomalies(df, column, method=method)
        anomalies = result[result["is_anomaly"]].head(50)
        anomaly_count = int(result["is_anomaly"].sum())
        return json.dumps({
            "total_rows": len(result),
            "anomaly_count": anomaly_count,
            "normal_count": len(result) - anomaly_count,
            "anomaly_pct": round(anomaly_count / len(result) * 100, 2),
            "anomalies": anomalies.to_dict(orient="records"),
            "full_data_for_chart": result[["is_anomaly", column, "severity"]].head(500).to_dict(orient="records"),
        }, default=str)
    except PermissionError as e:
        return f"Access denied: {e}"
    except Exception as e:
        return f"Anomaly detection error: {e}"


@tool
def detect_trends_tool(table: str, date_col: str, value_col: str, window: int = 7) -> str:
    """Detect trends in time-series data. Returns rolling average and growth rates."""
    try:
        df = _read_analysis_columns(table, date_col, value_col)
        result = detect_trends(df, date_col, value_col, window=window)
        return json.dumps({
            "total_periods": len(result),
            "avg_growth_rate": float(result["growth_rate"].mean()),
            "max_growth_rate": float(result["growth_rate"].max()),
            "min_growth_rate": float(result["growth_rate"].min()),
            "data": result[[date_col, value_col, "rolling_avg", "growth_rate"]].head(200).to_dict(orient="records"),
        }, default=str)
    except PermissionError as e:
        return f"Access denied: {e}"
    except Exception as e:
        return f"Trend detection error: {e}"


@tool
def create_visualization(
    chart_type: str,
    data: list,
    title: str = "",
    x: Optional[str] = None,
    y: Optional[str] = None,
    color: Optional[str] = None,
    anomaly_col: Optional[str] = None,
) -> str:
    """
    Create a Plotly chart specification.
    chart_type: line | bar | stacked_bar | scatter | histogram | heatmap | pie | anomaly | box
    x: column for x-axis (or pie names column). Optional for histogram/heatmap.
    y: column for y-axis (or pie values column). Optional for histogram/heatmap.
    color: grouping column for bar/stacked_bar/line (creates grouped or stacked series).
    stacked_bar: use when showing how parts compose a whole across categories or time (requires color=).
    bar with color=: use for side-by-side grouped comparison across two dimensions.
    IMPORTANT: The returned JSON string must be included as chart_config in your final output.
    Only call this when a chart genuinely helps — NOT for single-number answers or simple text lookups.
    """
    config = {
        "chart_type": chart_type,
        "data": data[:500],
        "x": x,
        "y": y,
        "title": title,
        "color": color,
        "anomaly_col": anomaly_col,
    }
    return json.dumps(config, default=str)


ALL_TOOLS = [
    list_datasets,
    search_metadata_tool,
    read_dataset,
    compute_stats,
    detect_anomalies_tool,
    detect_trends_tool,
    create_visualization,
]
