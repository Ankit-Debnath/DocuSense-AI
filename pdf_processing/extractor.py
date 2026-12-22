"""
PDF Text Extractor Module
Handles extracting text, page numbers, and character metrics from PDF files using pypdf.
Enforces configurable maximum page and character limits to protect against resource exhaustion.
"""

import re
from typing import Any, Dict, List, Optional
import pypdf
from pypdf.errors import PdfReadError

DEFAULT_MAX_PDF_PAGES = 100
DEFAULT_MAX_EXTRACTED_CHARACTERS = 250000


def _clean_layout_text(raw_text: str) -> str:
    """
    Normalizes pypdf layout-mode output by collapsing excessive horizontal padding
    and blank lines while preserving paragraph breaks and numbered/bulleted list indentation.
    """
    if not raw_text:
        return ""
    lines: List[str] = []
    for ln in raw_text.splitlines():
        s = ln.rstrip()
        if not s.strip():
            lines.append("")
            continue
        m = re.match(r'^(\s{0,4})(.*)$', s)
        indent, body = m.group(1), m.group(2)
        body = re.sub(r'[ \t]{2,}', ' ', body).strip()
        is_list_item = bool(re.match(r'^(\d+[.)]|[-*•])\s+', body))
        lines.append((indent if is_list_item else "") + body)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()


def _extract_page_text(page: Any) -> str:
    """
    Extracts clean text from a single pypdf page object.
    Prefers extraction_mode='layout' to prevent PDF kerning splits (e.g. 'PyT orch', 'V AEs')
    and preserve paragraph/list structure, falling back to default extract_text() if unsupported.
    """
    try:
        raw_text = page.extract_text(extraction_mode="layout") or ""
        return _clean_layout_text(raw_text)
    except TypeError:
        return page.extract_text() or ""


def get_max_pdf_pages() -> int:
    """
    Retrieves the maximum allowed page count from application configuration.
    """
    try:
        from flask import current_app
        if current_app:
            val = current_app.config.get("MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES)
            if isinstance(val, int) and val > 0:
                return val
    except (RuntimeError, ImportError):
        pass
    return DEFAULT_MAX_PDF_PAGES


def get_max_extracted_characters() -> int:
    """
    Retrieves the maximum allowed extracted character ceiling from configuration.
    """
    try:
        from flask import current_app
        if current_app:
            val = current_app.config.get("MAX_EXTRACTED_CHARACTERS", DEFAULT_MAX_EXTRACTED_CHARACTERS)
            if isinstance(val, int) and val > 0:
                return val
    except (RuntimeError, ImportError):
        pass
    return DEFAULT_MAX_EXTRACTED_CHARACTERS


def _prepare_pdf_reader(stream: Any, effective_max_pages: int) -> Dict[str, Any]:
    """
    Opens a PDF stream, handles empty-password decryption, and validates total page count.
    Returns a dict with keys: success, reader, total_pages, error.
    """
    reader = pypdf.PdfReader(stream)

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                return {
                    "success": False,
                    "reader": None,
                    "total_pages": 0,
                    "error": "This PDF is password-protected. Please provide an unencrypted PDF.",
                }
        except Exception:
            return {
                "success": False,
                "reader": None,
                "total_pages": 0,
                "error": "This PDF is password-protected and cannot be read.",
            }

    num_pages = len(reader.pages)
    if num_pages > effective_max_pages:
        return {
            "success": False,
            "reader": None,
            "total_pages": num_pages,
            "error": (
                f"Document exceeds the maximum allowed limit of {effective_max_pages} pages "
                f"(found {num_pages} pages). Please upload a smaller document."
            ),
        }

    return {
        "success": True,
        "reader": reader,
        "total_pages": num_pages,
        "error": None,
    }


def extract_single_page_from_pdf(
    file_path: str,
    page_number: int,
    max_pages: Optional[int] = None,
    max_characters: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Extracts text from a single 1-indexed PDF page without parsing every other page.

    Returns:
        dict: {
            "success": bool,
            "page_number": int,
            "text": str,
            "char_count": int,
            "total_pages": int,
            "page_not_found": bool,
            "error": Optional[str],
        }
    """
    effective_max_pages = max_pages if (isinstance(max_pages, int) and max_pages > 0) else get_max_pdf_pages()
    effective_max_chars = max_characters if (isinstance(max_characters, int) and max_characters > 0) else get_max_extracted_characters()

    result: Dict[str, Any] = {
        "success": False,
        "page_number": page_number,
        "text": "",
        "char_count": 0,
        "total_pages": 0,
        "page_not_found": False,
        "error": None,
    }

    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
        result["page_not_found"] = True
        result["error"] = f"Page {page_number} not found in document."
        return result

    try:
        with open(file_path, "rb") as stream:
            prep = _prepare_pdf_reader(stream, effective_max_pages)
            result["total_pages"] = prep["total_pages"]
            if not prep["success"]:
                result["error"] = prep["error"]
                return result

            reader = prep["reader"]
            num_pages = prep["total_pages"]
            if num_pages == 0 or page_number > num_pages:
                result["page_not_found"] = True
                result["error"] = f"Page {page_number} not found in document."
                return result

            try:
                page_text = _extract_page_text(reader.pages[page_number - 1])
            except Exception:
                result["error"] = f"Unable to extract text from page {page_number}."
                return result

            page_char_count = len(page_text.strip())
            if page_char_count > effective_max_chars:
                result["error"] = (
                    f"Page exceeds the maximum allowed extractable text limit "
                    f"({effective_max_chars:,} characters). Processing aborted."
                )
                return result

            result["success"] = True
            result["text"] = page_text
            result["char_count"] = page_char_count
            return result

    except PdfReadError as pe:
        result["error"] = f"Unable to read the PDF file. It may be corrupted or damaged. ({str(pe)})"
        return result
    except Exception as e:
        result["error"] = f"An unexpected error occurred while processing the PDF: {str(e)}"
        return result


def extract_text_from_pdf(
    file_path: str,
    max_pages: Optional[int] = None,
    max_characters: Optional[int] = None
) -> Dict[str, Any]:
    """
    Extracts text page-by-page from a PDF file with bounded page count and text limits.

    Parameters:
        file_path (str): The local filesystem path to the PDF document.
        max_pages (int, optional): Maximum permitted page count override.
        max_characters (int, optional): Maximum permitted character count override.

    Returns:
        dict: A dictionary containing:
            - success (bool): Whether extraction succeeded.
            - total_pages (int): Total number of pages in the document.
            - total_characters (int): Sum of characters across all pages.
            - has_extractable_text (bool): True if at least 1 non-whitespace character exists.
            - pages (list): List of dicts per page: [{'page_number': int, 'text': str, 'char_count': int}]
            - error (str | None): User-friendly error message if an issue occurred.
    """
    effective_max_pages = max_pages if (isinstance(max_pages, int) and max_pages > 0) else get_max_pdf_pages()
    effective_max_chars = max_characters if (isinstance(max_characters, int) and max_characters > 0) else get_max_extracted_characters()

    result: Dict[str, Any] = {
        "success": False,
        "total_pages": 0,
        "total_characters": 0,
        "has_extractable_text": False,
        "pages": [],
        "error": None,
    }

    try:
        with open(file_path, "rb") as stream:
            prep = _prepare_pdf_reader(stream, effective_max_pages)
            result["total_pages"] = prep["total_pages"]
            if not prep["success"]:
                result["error"] = prep["error"]
                return result

            reader = prep["reader"]
            num_pages = prep["total_pages"]

            if num_pages == 0:
                result["success"] = True
                result["error"] = "This PDF document contains no pages."
                return result

            total_chars = 0
            extracted_pages: List[Dict[str, Any]] = []

            for index, page in enumerate(reader.pages, start=1):
                try:
                    page_text = _extract_page_text(page)
                except Exception:
                    page_text = ""

                page_char_count = len(page_text.strip())
                total_chars += page_char_count

                # Resource guard: reject decompression bombs / excessive raw text
                if total_chars > effective_max_chars:
                    result["success"] = False
                    result["pages"] = []
                    result["total_characters"] = 0
                    result["has_extractable_text"] = False
                    result["error"] = (
                        f"Document exceeds the maximum allowed extractable text limit "
                        f"({effective_max_chars:,} characters). Processing aborted."
                    )
                    return result

                extracted_pages.append({
                    "page_number": index,
                    "text": page_text,
                    "char_count": page_char_count,
                })

            result["success"] = True
            result["pages"] = extracted_pages
            result["total_characters"] = total_chars
            result["has_extractable_text"] = total_chars > 0

        return result

    except PdfReadError as pe:
        result["error"] = f"Unable to read the PDF file. It may be corrupted or damaged. ({str(pe)})"
        return result
    except Exception as e:
        result["error"] = f"An unexpected error occurred while processing the PDF: {str(e)}"
        return result
