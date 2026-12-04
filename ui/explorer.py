from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st
from sqlalchemy import Text, cast, func, select

from core.exporter import export_to_excel
from db.postgres import catalog_relation, get_read_connection, list_datasets_from_db
from ui.auth import get_session_id, is_owner
from ui.service_status import render_service_unavailable


_EXPORT_ROW_LIMIT = 5_000


def render_explorer_tab() -> None:
    st.header("🔍 Data Explorer")
    try:
        datasets = {item["slug"]: item for item in list_datasets_from_db(
            include_owner_only=is_owner(), session_id=get_session_id(),
        )}
    except Exception as exc:
        render_service_unavailable("Dataset", "explorer", exc)
        return
    if not datasets:
        st.info("No datasets loaded yet. Upload a CSV or Excel file from the **Data** tab.")
        return

    selected = st.selectbox("Select dataset", list(datasets), key="explorer_table_select")
    dataset = datasets.get(selected)
    if dataset is None:
        return
    relation = catalog_relation(dataset)
    names = list(relation.c.keys())
    if not names:
        st.info("This dataset has no columns to preview.")
        return

    st.caption(f"**{dataset.get('name', selected)}** — {dataset.get('row_count') or 0:,} rows")
    page_size = st.selectbox("Rows/page", [25, 50, 100], index=1, key="explorer_page_size")
    column = st.selectbox("Filter column", [None, *names], key=f"explorer_filter_{selected}")
    rows = select(relation)
    count = select(func.count()).select_from(relation)
    if column is not None and column in relation.c:
        value = st.text_input("Equals (text)", max_chars=2048, key=f"explorer_value_{selected}_{column}")
        if value:
            predicate = cast(relation.c[column], Text) == value
            rows = rows.where(predicate)
            count = count.where(predicate)

    try:
        with get_read_connection() as connection:
            total = connection.scalar(count) or 0
            max_page = max(1, (total - 1) // page_size + 1)
            page = st.number_input("Page", min_value=1, max_value=max_page, value=1, key="explorer_page")
            offset = (page - 1) * page_size
            result = connection.execute(rows.limit(page_size).offset(offset))
            page_rows = [dict(row) for row in result.mappings()]
    except Exception as exc:
        render_service_unavailable("Dataset", "explorer_rows", exc)
        return

    st.dataframe(pd.DataFrame(page_rows, columns=names), use_container_width=True, hide_index=True)
    start = offset + 1 if total else 0
    st.caption(f"Rows {start}–{min(offset + page_size, total):,} of {total:,}")

    if st.button("📥 Export filtered to Excel", key="explorer_export_btn"):
        try:
            with get_read_connection() as connection:
                full = pd.read_sql(rows.limit(_EXPORT_ROW_LIMIT + 1), connection)
            if len(full) > _EXPORT_ROW_LIMIT:
                st.warning(f"Filter to {_EXPORT_ROW_LIMIT:,} rows or fewer to export.")
                return
            with TemporaryDirectory(prefix="explorer-export-") as directory:
                path = Path(directory) / "result.xlsx"
                export_to_excel(full, path=str(path), title=f"{selected} Export")
                payload = path.read_bytes()
            st.download_button(
                "Download Excel",
                data=payload,
                file_name=f"{selected}_export.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="explorer_dl_btn",
            )
        except Exception as exc:
            render_service_unavailable("Export", "explorer_export", exc)
