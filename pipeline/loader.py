import os
import time

import pytesseract
import pandas as pd
from glob import glob
from PIL import Image
from pdf2image import convert_from_path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
    CSVLoader,
)

from config import DATA_DIR, TESSERACT_CMD, SUPPORTED_EXTENSIONS
from setup_logger import setup_logger

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
logger = setup_logger()


def load_documents(files_dir: str = DATA_DIR) -> list[Document]:
    """
    Recursively discover and load all supported files under files_dir.
    Returns a flat list of LangChain Document objects.

    Supported types:
      - PDF  → text extraction with PyMuPDF; OCR fallback for scanned PDFs
      - DOCX → UnstructuredWordDocumentLoader
      - TXT  → TextLoader (utf-8)
      - MD   → UnstructuredMarkdownLoader
      - CSV  → CSVLoader
      - XLSX/XLS → pandas; each row becomes a separate Document
                   with doc_type="excel_row" metadata for the hybrid retriever
      - PNG/JPEG/JPG → Tesseract OCR
    """
    all_paths  = glob(os.path.join(files_dir, "**", "*"), recursive=True)
    file_paths = [p for p in all_paths if os.path.isfile(p)]
    logger.info(f"[LOADER] Found {len(file_paths)} files under '{files_dir}'")

    docs    = []
    skipped = []
    failed  = []
    t_total = time.perf_counter()

    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            skipped.append(path)
            logger.debug(f"[LOADER] Skipped (unsupported ext): {path}")
            continue

        logger.debug(f"[LOADER] Loading {path!r} ({ext})")
        t_file = time.perf_counter()
        before = len(docs)

        try:
            if ext == ".pdf":
                docs.extend(_load_pdf(path))

            elif ext == ".txt":
                docs.extend(TextLoader(path, encoding="utf-8").load())

            elif ext == ".docx":
                docs.extend(UnstructuredWordDocumentLoader(path).load())

            elif ext == ".md":
                docs.extend(UnstructuredMarkdownLoader(path).load())

            elif ext == ".csv":
                docs.extend(CSVLoader(file_path=path, encoding="utf-8").load())

            elif ext in [".png", ".jpg", ".jpeg"]:
                docs.extend(_load_image(path))

            elif ext in [".xlsx", ".xls"]:
                docs.extend(_load_excel(path))

            elapsed = time.perf_counter() - t_file
            added   = len(docs) - before
            logger.log(
                "TIMING",
                f"[TIMER] {'Load: ' + os.path.basename(path):<45} "
                f"{elapsed:.3f}s  (+{added} docs)"
            )

        except Exception as e:
            failed.append(path)
            logger.error(f"[LOADER] Failed {path!r}: {e}")

    total_elapsed = time.perf_counter() - t_total
    logger.log("TIMING", f"[TIMER] {'Total document loading':<45} {total_elapsed:.3f}s")
    logger.success(
        f"[LOADER] {len(docs)} docs loaded | "
        f"{len(skipped)} skipped | {len(failed)} failed"
    )
    if failed:
        for f in failed:
            logger.warning(f"[LOADER] FAILED: {f}")

    return docs


def _load_pdf(path: str) -> list[Document]:
    """Try text extraction first; fall back to Tesseract OCR for scanned PDFs."""
    try:
        pdf_docs = PyMuPDFLoader(path).load()
        if any(len(d.page_content.strip()) > 20 for d in pdf_docs):
            logger.debug(f"[LOADER] PDF text-based: {len(pdf_docs)} pages")
            return pdf_docs
        raise ValueError("No extractable text — likely scanned")
    except Exception as err:
        logger.debug(f"[LOADER] PDF OCR fallback for {path!r} ({err})")
        images   = convert_from_path(path, dpi=300)
        all_text = "\n".join(pytesseract.image_to_string(img) for img in images)
        return [Document(page_content=all_text, metadata={"source": path})]


def _load_image(path: str) -> list[Document]:
    """Extract text from a PNG/JPEG image via Tesseract OCR."""
    text = pytesseract.image_to_string(Image.open(path))
    return [Document(page_content=text, metadata={"source": path})]


def _load_excel(path: str) -> list[Document]:
    """
    Load every row of every sheet as a separate Document.
    Metadata includes sheet name, row_index, and doc_type='excel_row'
    so the hybrid retriever can identify these for keyword-based lookup.
    """
    xls        = pd.ExcelFile(path)
    sheet_docs = []
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name).fillna("")
        for row_idx, row in df.iterrows():
            content = "\n".join(f"{col}: {row[col]}" for col in df.columns)
            sheet_docs.append(Document(
                page_content=content,
                metadata={
                    "source":    path,
                    "sheet":     sheet_name,
                    "row_index": int(row_idx),
                    "doc_type":  "excel_row",
                }
            ))
    logger.debug(
        f"[LOADER] Excel {os.path.basename(path)}: "
        f"{len(xls.sheet_names)} sheets, {len(sheet_docs)} rows"
    )
    return sheet_docs