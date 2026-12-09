"""Multi-format document parser for the Information Retrieval system.

Supports .txt, .md, .log, .csv, .tsv, .xlsx, .pdf, .docx, .json, .html, .htm, .xml, and .zip archives.
Supports both multi-file document collections (1 file = 1 document) and
single-file tabular/JSON datasets (each row/record = 1 document).
Uses installed libraries (python-docx, openpyxl, pypdf) when available,
with pure-Python standard-library fallbacks for .xlsx and .pdf.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import docx


@dataclass
class DocumentRecord:
    """Represents one ingested document in the IR corpus."""

    doc_id: int
    filename: str
    file_type: str
    title: str
    text: str
    size_bytes: int


SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".log", ".csv", ".tsv", ".xlsx", ".pdf", ".docx", ".json", ".html", ".htm", ".xml"
}
TABULAR_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".json"}


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_txt(raw: bytes) -> str:
    return _decode_bytes(raw).strip()


def extract_html_or_xml(raw: bytes) -> str:
    text = _decode_bytes(raw)
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_csv_rows(raw: bytes, delimiter: str = ",") -> list[list[str]]:
    text = _decode_bytes(raw)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows: list[list[str]] = []
    for row in reader:
        cleaned = [cell.strip() for cell in row]
        if any(cleaned):
            rows.append(cleaned)
    return rows


def extract_csv(raw: bytes, delimiter: str = ",") -> str:
    rows = _parse_csv_rows(raw, delimiter=delimiter)
    return "\n".join(" | ".join(c for c in r if c) for r in rows).strip()


def extract_json(raw: bytes) -> str:
    data = json.loads(_decode_bytes(raw))
    lines: list[str] = []

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, (str, int, float, bool)):
                    lines.append(f"{k}: {v}")
                else:
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif node is not None:
            lines.append(str(node))

    _walk(data)
    return "\n".join(lines).strip()


def extract_docx(raw: bytes) -> str:
    document = docx.Document(io.BytesIO(raw))
    parts: list[str] = []
    for para in document.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


def _parse_xlsx_rows(raw: bytes) -> list[list[str]]:
    """Return all non-empty rows from .xlsx using openpyxl if available, else stdlib zipfile+XML."""
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
        rows: list[list[str]] = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [str(v).strip() if v is not None else "" for v in row]
                if any(cells):
                    rows.append(cells)
        wb.close()
        return rows
    except ImportError:
        pass

    rows: list[list[str]] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    text_parts = [
                        t.text or ""
                        for t in si.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    shared_strings.append("".join(text_parts))

        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        for sheet_name in sheet_names:
            root = ET.fromstring(zf.read(sheet_name))
            for row in root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                row_vals: list[str] = []
                for cell in row:
                    if not (cell.tag.endswith("}c") or cell.tag == "c"):
                        continue
                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    if cell_type == "inlineStr":
                        val_text = "".join(
                            t.text or ""
                            for t in cell.iter()
                            if t.tag.endswith("}t") or t.tag == "t"
                        )
                    else:
                        for child in cell:
                            if child.tag.endswith("}v") or child.tag == "v":
                                raw_val = child.text or ""
                                if cell_type == "s" and raw_val.isdigit():
                                    idx = int(raw_val)
                                    val_text = shared_strings[idx] if idx < len(shared_strings) else raw_val
                                else:
                                    val_text = raw_val
                    row_vals.append(val_text.strip())
                if any(row_vals):
                    rows.append(row_vals)
    return rows


def extract_xlsx(raw: bytes) -> str:
    rows = _parse_xlsx_rows(raw)
    return "\n".join(" | ".join(c for c in r if c) for r in rows).strip()


def _unescape_pdf_literal(s: str) -> str:
    s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    s = s.replace(r"\n", "\n").replace(r"\r", " ").replace(r"\t", " ")
    return s


def _extract_text_from_pdf_stream(stream_text: str) -> list[str]:
    extracted: list[str] = []
    for bt_block in re.findall(r"BT(.*?)ET", stream_text, flags=re.DOTALL):
        line_parts: list[str] = []
        for raw_line in bt_block.splitlines():
            tokens = re.findall(
                r"\[(.*?)\]\s*TJ|\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj",
                raw_line,
                flags=re.DOTALL,
            )
            if not tokens:
                continue
            pieces_out: list[str] = []
            for tj_array, tj_single in tokens:
                if tj_single:
                    pieces_out.append(_unescape_pdf_literal(tj_single))
                elif tj_array:
                    pieces = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", tj_array)
                    pieces_out.append("".join(_unescape_pdf_literal(p) for p in pieces))
            line_str = "".join(pieces_out).strip()
            if line_str:
                line_parts.append(line_str)
        if line_parts:
            extracted.append("\n".join(line_parts))
    return extracted


def extract_pdf(raw: bytes) -> str:
    """Extract text from .pdf using pypdf/PyPDF2 if installed, else pure-Python parser."""
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(raw))
            pages = [page.extract_text() or "" for page in reader.pages]
            joined = "\n".join(p.strip() for p in pages if p.strip())
            if joined:
                return joined
        except Exception:
            pass

    lines: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        chunk = match.group(1)
        decoded_text: str | None = None
        try:
            decompressed = zlib.decompress(chunk)
            decoded_text = _decode_bytes(decompressed)
        except zlib.error:
            decoded_text = _decode_bytes(chunk)

        if decoded_text and "BT" in decoded_text and "ET" in decoded_text:
            lines.extend(_extract_text_from_pdf_stream(decoded_text))

    if not lines:
        raw_str = _decode_bytes(raw)
        lines.extend(_extract_text_from_pdf_stream(raw_str))
    return "\n".join(lines).strip()


def extract_document_text(filename: str, raw: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md", ".log"}:
        return extract_txt(raw)
    if ext == ".csv":
        return extract_csv(raw, delimiter=",")
    if ext == ".tsv":
        return extract_csv(raw, delimiter="\t")
    if ext == ".json":
        return extract_json(raw)
    if ext in {".html", ".htm", ".xml"}:
        return extract_html_or_xml(raw)
    if ext == ".docx":
        return extract_docx(raw)
    if ext == ".xlsx":
        return extract_xlsx(raw)
    if ext == ".pdf":
        return extract_pdf(raw)
    return _decode_bytes(raw).strip()


def _infer_title(filename: str, text: str) -> str:
    for line in text.splitlines():
        clean = line.strip().lstrip("#").strip()
        if clean:
            if clean.lower().startswith("title:"):
                clean = clean.split(":", 1)[1].strip()
            return clean[:120]
    return Path(filename).stem.replace("_", " ").title()


def _expand_tabular_file(
    fname: str,
    raw: bytes,
    min_rows_for_auto: int = 10,
    force_per_row: bool = False,
) -> list[tuple[str, str, str, str, int]] | None:
    """Expand a multi-row CSV/TSV/XLSX/JSON dataset into per-row document tuples:
    (display_filename, file_type, title, text, approx_bytes), or None if single-doc.
    """
    ext = Path(fname).suffix.lower()
    stem = Path(fname).stem

    if ext in {".csv", ".tsv", ".xlsx"}:
        if ext == ".csv":
            rows = _parse_csv_rows(raw, delimiter=",")
        elif ext == ".tsv":
            rows = _parse_csv_rows(raw, delimiter="\t")
        else:
            rows = _parse_xlsx_rows(raw)

        if len(rows) < 2:
            return None
        data_rows = rows[1:]
        if not force_per_row and len(data_rows) < min_rows_for_auto:
            return None

        headers = rows[0]
        expanded: list[tuple[str, str, str, str, int]] = []
        for idx, row in enumerate(data_rows, start=1):
            pairs: list[str] = []
            title_val = ""
            for col_i, val in enumerate(row):
                if not val:
                    continue
                col_name = headers[col_i] if col_i < len(headers) and headers[col_i] else f"col_{col_i + 1}"
                if not title_val and col_name.lower() in {"title", "name", "subject", "headline", "topic", "document"}:
                    title_val = val[:120]
                pairs.append(f"{col_name}: {val}")
            text = "\n".join(pairs).strip()
            if not text:
                continue
            if not title_val:
                title_val = next((v[:120] for v in row if v), f"{stem} row {idx}")
            expanded.append(
                (
                    f"{stem}_row_{idx:03d}{ext}",
                    ext.lstrip(".").upper(),
                    title_val,
                    text,
                    len(text.encode("utf-8")),
                )
            )
        return expanded or None

    if ext == ".json":
        try:
            data = json.loads(_decode_bytes(raw))
        except Exception:
            return None
        if isinstance(data, dict):
            # Support {"documents": [...]} or {"records": [...]} wrappers
            list_candidates = [v for v in data.values() if isinstance(v, list) and len(v) > 0]
            if len(list_candidates) == 1:
                data = list_candidates[0]
        if not isinstance(data, list):
            return None
        if not force_per_row and len(data) < min_rows_for_auto:
            return None

        expanded = []
        for idx, item in enumerate(data, start=1):
            if isinstance(item, dict):
                title_val = str(
                    item.get("title")
                    or item.get("name")
                    or item.get("headline")
                    or item.get("subject")
                    or f"{stem} record {idx}"
                )[:120]
                text = "\n".join(
                    f"{k}: {v}" for k, v in item.items() if v is not None and str(v).strip()
                )
            else:
                text = str(item).strip()
                title_val = text[:120]
            if text:
                expanded.append(
                    (
                        f"{stem}_rec_{idx:03d}.json",
                        "JSON",
                        title_val,
                        text,
                        len(text.encode("utf-8")),
                    )
                )
        return expanded or None

    return None


def parse_uploaded_files(
    files: Iterable[tuple[str, bytes]],
    tabular_mode: str = "auto",
) -> list[DocumentRecord]:
    """Parse uploaded files (including .zip archives) into DocumentRecord objects.

    tabular_mode:
      - 'auto': expands multi-row CSV/TSV/XLSX/JSON files (>=10 rows) when <=5 files are uploaded.
      - 'per_row': always treats each row/record in CSV/TSV/XLSX/JSON as a separate document.
      - 'per_file': always treats each file as exactly 1 document.
    """
    expanded_files: list[tuple[str, bytes]] = []
    for name, raw in files:
        ext = Path(name).suffix.lower()
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith("/") or "__MACOSX" in member:
                        continue
                    if Path(member).suffix.lower() in SUPPORTED_EXTENSIONS:
                        expanded_files.append((Path(member).name, zf.read(member)))
        elif ext in SUPPORTED_EXTENSIONS:
            expanded_files.append((Path(name).name, raw))

    records: list[DocumentRecord] = []
    next_id = 1
    allow_auto_row_split = (tabular_mode == "per_row") or (
        tabular_mode == "auto" and len(expanded_files) <= 5
    )

    for fname, raw in expanded_files:
        ext = Path(fname).suffix.lower()
        if allow_auto_row_split and ext in TABULAR_EXTENSIONS:
            row_docs = _expand_tabular_file(
                fname,
                raw,
                min_rows_for_auto=10,
                force_per_row=(tabular_mode == "per_row"),
            )
            if row_docs:
                for d_name, d_type, d_title, d_text, d_size in row_docs:
                    records.append(
                        DocumentRecord(
                            doc_id=next_id,
                            filename=d_name,
                            file_type=d_type,
                            title=d_title,
                            text=d_text,
                            size_bytes=d_size,
                        )
                    )
                    next_id += 1
                continue

        text = extract_document_text(fname, raw)
        if not text.strip():
            continue
        records.append(
            DocumentRecord(
                doc_id=next_id,
                filename=fname,
                file_type=ext.lstrip(".").upper(),
                title=_infer_title(fname, text),
                text=text,
                size_bytes=len(raw),
            )
        )
        next_id += 1

    return records


def load_directory_dataset(directory: Path) -> list[DocumentRecord]:
    """Load all supported documents from a local directory sorted by filename."""
    files: list[tuple[str, bytes]] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append((path.name, path.read_bytes()))
    return parse_uploaded_files(files, tabular_mode="per_file")


def create_zip_bundle_from_directory(directory: Path) -> bytes:
    """Package all supported files in directory into an in-memory .zip for sample download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                zf.write(path, arcname=path.name)
    return buf.getvalue()
