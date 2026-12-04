"""Validate and parse one untrusted file in a resource-bounded child process."""

import csv
import io
import json
import math
import re
import shutil
import stat
import struct
import sys
from datetime import date, time
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

MAX_ROWS = 50_000
MAX_COLUMNS = 64
MAX_CELLS = 1_000_000
MAX_WORKBOOK_BYTES = 32 * 1024 * 1024
MAX_PREPARED_BYTES = 40 * 1024 * 1024
MAX_SOURCE_BYTES = 10 * 1024 * 1024
UPLOAD_ARTIFACTS = (("review.json", 256 * 1024), ("schema.json", 512 * 1024), ("rows.json", MAX_PREPARED_BYTES))
_ACTIVE = ("vbaproject", "macrosheet", "externallink", "activex", "embedding", "oleobject", "customui")
_CELL = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")


class InvalidUpload(ValueError):
    pass


def _budget() -> None:
    if sys.platform == "win32":
        return
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_PREPARED_BYTES, MAX_PREPARED_BYTES))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))


def _csv_text(raw: bytes) -> str:
    content = raw.decode("utf-8-sig")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", content):
        raise InvalidUpload("CSV must contain UTF-8 text with no binary control characters.")
    if content.lstrip().lower().startswith(("<!doctype", "<html", "<?xml")):
        raise InvalidUpload("This file contains a document rather than CSV rows.")
    csv.field_size_limit(32_768)
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    header = next((row for row in reader if row), [])
    if not 1 <= len(header) <= MAX_COLUMNS:
        raise InvalidUpload(f"CSV needs a header with 1 to {MAX_COLUMNS} columns.")
    for index, row in enumerate(reader, 1):
        if index > MAX_ROWS:
            raise InvalidUpload(f"CSV supports up to {MAX_ROWS:,} rows.")
        if row and len(row) != len(header):
            raise InvalidUpload("Each CSV record must have the same number of fields as the header.")
    return content


def _inspect_xml(name: str, data: bytes) -> None:
    xml = data.decode("utf-8-sig")
    if "\x00" in xml or re.search(r"<!\s*(?:DOCTYPE|ENTITY)", xml, re.IGNORECASE):
        raise InvalidUpload("Workbooks with XML declarations for external content are blocked.")
    if name == "[content_types].xml" and any(term in xml.lower() for term in (*_ACTIVE, "macroenabled")):
        raise InvalidUpload("Macros and embedded or linked objects are blocked.")
    if name.endswith(".rels"):
        for item in ElementTree.fromstring(xml):
            if item.attrib.get("TargetMode", "").lower() == "external":
                raise InvalidUpload("Workbooks with external links are blocked.")
    if not (name.startswith("xl/worksheets/") and name.endswith(".xml")):
        return
    for _, item in ElementTree.iterparse(io.StringIO(xml), events=("end",)):
        tag = item.tag.rsplit("}", 1)[-1]
        if tag == "f":
            raise InvalidUpload("Save a values-only workbook before uploading. Formula cells are blocked.")
        if tag == "c":
            match = _CELL.fullmatch(item.attrib.get("r", ""))
            if match:
                column = 0
                for letter in match[1]:
                    column = column * 26 + ord(letter) - ord("A") + 1
                if column > MAX_COLUMNS or int(match[2]) > MAX_ROWS + 1:
                    raise InvalidUpload("A worksheet exceeds the supported row or column limits.")
        if tag == "row" and item.attrib.get("r", "").isdigit() and int(item.attrib["r"]) > MAX_ROWS + 1:
            raise InvalidUpload("A worksheet exceeds the supported row limit.")
        item.clear()


def _inspect_workbook(raw: bytes) -> None:
    if not raw.startswith(b"PK\x03\x04"):
        raise InvalidUpload("Choose a valid XLSX workbook.")
    total = 0
    seen = set()
    with ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members) > 256:
            raise InvalidUpload("The workbook has too many internal files.")
        for item in members:
            name = item.filename.lower()
            path = PurePosixPath(name)
            if (name in seen or path.is_absolute() or ".." in path.parts or "\\" in name
                    or stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1):
                raise InvalidUpload("Encrypted or unsafe workbook archive entries are blocked.")
            seen.add(name)
            if any(term in name for term in _ACTIVE):
                raise InvalidUpload("Macros and embedded or linked objects are blocked.")
            if item.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
                raise InvalidUpload("Unsupported workbook compression.")
            total += item.file_size
            if total > MAX_WORKBOOK_BYTES:
                raise InvalidUpload("The workbook expands beyond the allowed size.")
            with archive.open(item) as member:
                data = member.read(item.file_size + 1)
            if len(data) != item.file_size:
                raise InvalidUpload("The workbook archive is malformed.")
            if name.endswith((".xml", ".rels")):
                _inspect_xml(name, data)
        if not {"[content_types].xml", "xl/workbook.xml"}.issubset(seen):
            raise InvalidUpload("The archive is not an XLSX workbook.")


def prepare(path: Path, suffix: str, directory: Path) -> dict:
    import pandas as pd

    raw = path.read_bytes()
    if suffix == ".csv":
        frame = pd.read_csv(io.StringIO(_csv_text(raw)), nrows=MAX_ROWS + 1, float_precision="round_trip",
                            keep_default_na=False, na_values=[""])
    else:
        _inspect_workbook(raw)
        frame = pd.read_excel(io.BytesIO(raw), engine="openpyxl", nrows=MAX_ROWS + 1,
                              keep_default_na=False, na_values=[""])
    if not 1 <= len(frame) <= MAX_ROWS or not 1 <= len(frame.columns) <= MAX_COLUMNS:
        raise InvalidUpload(f"Use a file with 1 to {MAX_ROWS:,} rows and up to {MAX_COLUMNS} columns.")
    if frame.size > MAX_CELLS:
        raise InvalidUpload(f"Use a dataset with up to {MAX_CELLS:,} cells.")
    columns = [str(column) for column in frame.columns]
    if any(not column.strip() or len(column.encode()) > 63 or "\0" in column for column in columns):
        raise InvalidUpload("Use nonblank column names of up to 63 UTF-8 bytes.")
    frame.columns = columns
    # Preserve the existing typed-date behavior before either publish choice.
    for column in columns:
        if frame[column].dtype == object and ("date" in column.lower() or "time" in column.lower()):
            try:
                frame[column] = pd.to_datetime(frame[column])
            except (TypeError, ValueError):
                pass

    missing = frame.isna()
    blank = missing.all(axis=1)
    duplicate = frame.duplicated() & ~blank
    kept = frame.index[~(blank | duplicate)].tolist()

    def value(cell):
        if pd.isna(cell):
            return None
        if isinstance(cell, float) and not math.isfinite(cell):
            raise InvalidUpload("Replace non-finite numbers before uploading.")
        return cell.isoformat() if isinstance(cell, (date, time)) else cell

    preview = []
    clean_preview = []
    kept_preview = set(kept[:6])
    with (directory / "rows.json").open("w", encoding="utf-8") as output:
        output.write("[")
        for index, row in enumerate(frame.itertuples(index=False, name=None)):
            values = [value(cell) for cell in row]
            if index:
                output.write(",")
            output.write(json.dumps(values, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            if index < 6 or index in kept_preview:
                sample = [cell[:180] if isinstance(cell, str) else cell for cell in values]
                if index < 6:
                    preview.append(sample)
                if index in kept_preview:
                    clean_preview.append(sample)
        output.write("]")
    (directory / "schema.json").write_text(json.dumps({"columns": columns, "dtypes": frame.dtypes.astype(str).tolist(),
                                                      "clean_indices": kept}), encoding="utf-8")
    return {"columns": columns, "original_rows": len(frame), "cleaned_rows": len(kept),
            "blank_rows": int(blank.sum()), "duplicates": int(duplicate.sum()),
            "missing_before": int(missing.to_numpy().sum()),
            "missing_after": int(missing.iloc[kept].to_numpy().sum()),
            "preview": preview, "clean_preview": clean_preview}


def write_review(path: Path, suffix: str) -> None:
    try:
        result = prepare(path, suffix, path.parent)
    except InvalidUpload as error:
        result = {"error": str(error)}
    except Exception:
        result = {"error": "The file is malformed or exceeds parser limits."}
    (path.parent / "review.json").write_text(json.dumps(result), encoding="utf-8")


def main() -> None:
    _budget()
    if sys.argv[1] != "--pipe":
        write_review(Path(sys.argv[1]), sys.argv[2])
        return
    suffix = sys.argv[2]
    if suffix not in {".csv", ".xlsx"}:
        raise SystemExit(1)
    root = Path.cwd()
    source = root / ("upload" + suffix)
    raw = sys.stdin.buffer.read(MAX_SOURCE_BYTES + 1)
    if not raw or len(raw) > MAX_SOURCE_BYTES:
        raise SystemExit(1)
    source.write_bytes(raw)
    del raw
    write_review(source, suffix)
    source.unlink()
    output = sys.stdout.buffer
    for name, limit in UPLOAD_ARTIFACTS:
        path = root / name
        size = path.stat().st_size if path.exists() else 0
        if size > limit:
            raise SystemExit(1)
        output.write(struct.pack("!I", size))
        if size:
            with path.open("rb") as artifact:
                shutil.copyfileobj(artifact, output)


if __name__ == "__main__":
    main()
