import os
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

from core.csv_export import spreadsheet_safe_cell

EXPORTS_DIR = "exports"
_HEADER_FILL = "1E3A5F"
_REPORT_FILL = "E8F0F7"


def _ensure_exports_dir():
    os.makedirs(EXPORTS_DIR, exist_ok=True)


def export_to_excel(df: pd.DataFrame, path: str | None = None, title: str = "Data Export") -> str:
    _ensure_exports_dir()
    if path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(EXPORTS_DIR, f"export_{ts}.xlsx")

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
        ws = writer.sheets["Data"]
        _style_data_sheet(ws, df)
        _keep_excel_text_literal(ws)
    return path


def _style_data_sheet(ws, df: pd.DataFrame) -> None:
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    border = Border(
        bottom=Side(style="thin", color="CCCCCC"),
        right=Side(style="thin", color="EEEEEE"),
    )

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = border
            cell.alignment = Alignment(vertical="center")

    for col_idx, col in enumerate(df.columns, 1):
        max_len = max(
            len(str(col)),
            df[col].astype(str).str.len().max() if len(df) > 0 else 0,
        )
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 40)

    ws.freeze_panes = "A2"


def export_to_csv(df: pd.DataFrame, path: str | None = None) -> str:
    _ensure_exports_dir()
    if path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(EXPORTS_DIR, f"export_{ts}.csv")
    _spreadsheet_safe_frame(df).to_csv(path, index=False, lineterminator="\r\n")
    return path


def _spreadsheet_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.map(spreadsheet_safe_cell, na_action="ignore").rename(columns=spreadsheet_safe_cell)


def cleaned_csv_bytes(df: pd.DataFrame) -> bytes:
    """Return a cleaned dataframe as an Excel-friendly UTF-8 CSV download."""
    return _spreadsheet_safe_frame(df).to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")


def _keep_excel_text_literal(ws) -> None:
    for row in ws.iter_rows():
        for cell in row:
            if cell.data_type in {"f", "e"}:
                cell.data_type = "s"


def _excel_value(value: Any) -> Any:
    """Convert pandas/numpy values to safe scalar values for openpyxl."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _plan_rows(plan: dict) -> list[list[str]]:
    rows: list[list[str]] = []
    if "duplicates" in plan:
        rows.append(["Duplicates", "All columns", str(plan["duplicates"]), ""])

    for column, config in plan.get("nulls", {}).items():
        rows.append([
            "Missing values",
            str(column),
            str(config.get("action", "leave")),
            str(config.get("const", "")) if config.get("action") == "fill_const" else "",
        ])

    for column, target in plan.get("types", {}).items():
        if target != "keep":
            rows.append(["Data type", str(column), str(target), ""])

    outliers = plan.get("outliers", {})
    method = outliers.get("method", "iqr")
    threshold = outliers.get("z_thresh")
    for column, config in outliers.get("cols", {}).items():
        if config.get("action", "leave") != "leave":
            details = f"method={method}"
            if method == "zscore" and threshold is not None:
                details += f", threshold={threshold}"
            rows.append(["Outliers", str(column), str(config.get("action")), details])

    return rows or [["No changes", "", "leave", "The cleaning plan made no data changes."]]


def _style_header(ws, row: int = 1) -> None:
    for cell in ws[row]:
        cell.fill = PatternFill(start_color=_HEADER_FILL, end_color=_HEADER_FILL, fill_type="solid")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")


def cleaned_excel_bytes(
    df: pd.DataFrame,
    original_df: pd.DataFrame,
    plan: dict,
    source_filename: str,
) -> bytes:
    """Build a cleaned workbook with the data and an auditable cleaning report."""
    if len(df) + 1 > 1_048_576:
        raise ValueError("The cleaned dataset is too large for one Excel worksheet. Download CSV instead.")

    wb = openpyxl.Workbook()
    data_ws = wb.active
    data_ws.title = "Cleaned Data"

    headers = [str(column) for column in df.columns]
    data_ws.append(headers)
    widths = [len(header) for header in headers]
    for row in df.itertuples(index=False, name=None):
        values = [_excel_value(value) for value in row]
        data_ws.append(values)
        for idx, value in enumerate(values):
            if value is not None:
                widths[idx] = min(max(widths[idx], len(str(value))), 40)

    if headers:
        _style_header(data_ws)
        data_ws.freeze_panes = "A2"
        data_ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(len(df) + 1, 1)}"
        for idx, width in enumerate(widths, 1):
            data_ws.column_dimensions[get_column_letter(idx)].width = min(width + 3, 43)
        if len(df):
            table = Table(
                displayName="CleanedDataTable",
                ref=f"A1:{get_column_letter(len(headers))}{len(df) + 1}",
            )
            table.tableStyleInfo = TableStyleInfo(
                name="TableStyleMedium2",
                showFirstColumn=False,
                showLastColumn=False,
                showRowStripes=True,
                showColumnStripes=False,
            )
            data_ws.add_table(table)

    report_ws = wb.create_sheet("Cleaning Report")
    report_ws.append(["Cleaning Report", ""])
    report_ws.merge_cells("A1:B1")
    report_ws["A1"].fill = PatternFill(start_color=_HEADER_FILL, end_color=_HEADER_FILL, fill_type="solid")
    report_ws["A1"].font = Font(color="FFFFFF", bold=True, size=14)
    report_ws["A1"].alignment = Alignment(horizontal="left")

    summary_rows = [
        ["Source file", Path(source_filename).name],
        ["Generated (UTC)", datetime.utcnow().replace(microsecond=0).isoformat() + "Z"],
        ["Original rows", len(original_df)],
        ["Cleaned rows", len(df)],
        ["Original columns", len(original_df.columns)],
        ["Cleaned columns", len(df.columns)],
        ["Original missing cells", int(original_df.isna().sum().sum())],
        ["Cleaned missing cells", int(df.isna().sum().sum())],
        ["Original duplicate rows", int(original_df.duplicated().sum())],
        ["Cleaned duplicate rows", int(df.duplicated().sum())],
    ]
    for row in summary_rows:
        report_ws.append(row)
    for cell in report_ws[2:len(summary_rows) + 2]:
        cell[0].font = Font(bold=True)
        cell[0].fill = PatternFill(start_color=_REPORT_FILL, end_color=_REPORT_FILL, fill_type="solid")

    changes_header_row = len(summary_rows) + 3
    report_ws.cell(changes_header_row, 1, "Operation")
    report_ws.cell(changes_header_row, 2, "Column / scope")
    report_ws.cell(changes_header_row, 3, "Action")
    report_ws.cell(changes_header_row, 4, "Details")
    _style_header(report_ws, changes_header_row)
    for row in _plan_rows(plan):
        report_ws.append(row)

    report_ws.freeze_panes = f"A{changes_header_row + 1}"
    for idx, width in enumerate([22, 28, 20, 44], 1):
        report_ws.column_dimensions[get_column_letter(idx)].width = width
    report_ws.sheet_view.showGridLines = False

    # Keep the exact plan available for machine-readable auditing without cluttering the report.
    plan_ws = wb.create_sheet("Cleaning Plan")
    plan_ws.sheet_state = "hidden"
    plan_ws["A1"] = json.dumps(plan, default=str, sort_keys=True)

    _keep_excel_text_literal(data_ws)
    _keep_excel_text_literal(report_ws)
    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()
