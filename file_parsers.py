"""Multi-format document parser for the Information Retrieval system.

Supports .txt, .md, .csv, .xlsx, .pdf, .docx, .json, and .zip archives.
Uses installed libraries (python-docx, pandas, openpyxl, pypdf) when available,
with pure-Python standard-library fallbacks for .xlsx and .pdf so the app works
reliably even in minimal offline lab environments.
"""

from __future__ import annotations

import csv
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


SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".xlsx", ".pdf", ".docx", ".json"}


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_txt(raw: bytes) -> str:
    return _decode_bytes(raw).strip()


def extract_csv(raw: bytes) -> str:
    text = _decode_bytes(raw)
    reader = csv.reader(io.StringIO(text))
    lines: list[str] = []
    for row in reader:
        cleaned = [cell.strip() for cell in row if cell and cell.strip()]
        if cleaned:
            lines.append(" | ".join(cleaned))
    return "\n".join(lines).strip()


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


def extract_xlsx(raw: bytes) -> str:
    """Extract text from .xlsx using openpyxl if available, else stdlib zipfile+XML."""
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
        lines: list[str] = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if cells:
                    lines.append(" | ".join(cells))
        wb.close()
        return "\n".join(lines).strip()
    except ImportError:
        pass

    lines: list[str] = []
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
                    if val_text.strip():
                        row_vals.append(val_text.strip())
                if row_vals:
                    lines.append(" | ".join(row_vals))
    return "\n".join(lines).strip()


def _unescape_pdf_literal(s: str) -> str:
    s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    s = s.replace(r"\n", "\n").replace(r"\r", " ").replace(r"\t", " ")
    return s


def _extract_text_from_pdf_stream(stream_text: str) -> list[str]:
    extracted: list[str] = []
    for bt_block in re.findall(r"BT(.*?)ET", stream_text, flags=re.DOTALL):
        # Process line-by-line within BT..ET so T*/Td/TD emit line breaks cleanly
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
    # Scan PDF content streams (both compressed FlateDecode and plain text streams)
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
        # Last-resort fallback for uncompressed literals
        raw_str = _decode_bytes(raw)
        lines.extend(_extract_text_from_pdf_stream(raw_str))
    return "\n".join(lines).strip()


def extract_document_text(filename: str, raw: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return extract_txt(raw)
    if ext == ".csv":
        return extract_csv(raw)
    if ext == ".json":
        return extract_json(raw)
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


def parse_uploaded_files(files: Iterable[tuple[str, bytes]]) -> list[DocumentRecord]:
    """Parse uploaded files (including .zip archives) into DocumentRecord objects."""
    expanded: list[tuple[str, bytes]] = []
    for name, raw in files:
        ext = Path(name).suffix.lower()
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith("/") or "__MACOSX" in member:
                        continue
                    if Path(member).suffix.lower() in SUPPORTED_EXTENSIONS:
                        expanded.append((Path(member).name, zf.read(member)))
        elif ext in SUPPORTED_EXTENSIONS:
            expanded.append((Path(name).name, raw))

    records: list[DocumentRecord] = []
    for idx, (fname, raw) in enumerate(expanded, start=1):
        text = extract_document_text(fname, raw)
        if not text.strip():
            continue
        ext = Path(fname).suffix.lower().lstrip(".").upper()
        records.append(
            DocumentRecord(
                doc_id=idx,
                filename=fname,
                file_type=ext,
                title=_infer_title(fname, text),
                text=text,
                size_bytes=len(raw),
            )
        )
    return records


def load_directory_dataset(directory: Path) -> list[DocumentRecord]:
    """Load all supported documents from a local directory sorted by filename."""
    files: list[tuple[str, bytes]] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append((path.name, path.read_bytes()))
    return parse_uploaded_files(files)
