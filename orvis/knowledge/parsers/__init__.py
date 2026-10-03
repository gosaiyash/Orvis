from pathlib import Path
import csv
from orvis.core.types import DocumentParser
from typing import Any

# PDF
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# DOCX
try:
    import docx
except ImportError:
    docx = None

# PPTX
try:
    from pptx import Presentation
except ImportError:
    Presentation = None

# XLSX
try:
    from openpyxl import load_workbook
except ImportError:
    load_workbook = None

# Charset
try:
    import charset_normalizer
except ImportError:
    charset_normalizer = None


class TextParser(DocumentParser):
    extensions = (".txt", ".md", ".json", ".yaml", ".yml", ".ini", ".log", ".py", ".js", ".html")
    
    def parse(self, path: Path, limits: Any) -> str:
        raw_bytes = path.read_bytes()
        if charset_normalizer:
            result = charset_normalizer.from_bytes(raw_bytes).best()
            if result:
                return str(result)
        # Fallback
        return raw_bytes.decode("utf-8", errors="replace")


class CSVParser(DocumentParser):
    extensions = (".csv",)
    
    def parse(self, path: Path, limits: Any) -> str:
        text = TextParser().parse(path, limits)
        lines = []
        for row in csv.reader(text.splitlines()):
            lines.append(" | ".join(row))
        return "\n".join(lines)


class PDFParser(DocumentParser):
    extensions = (".pdf",)
    
    def parse(self, path: Path, limits: Any) -> str:
        if not PdfReader:
            return ""
        try:
            reader = PdfReader(str(path))
            # Just extract text from all pages
            text = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
            return "\n\n".join(text)
        except Exception:
            return ""


class DOCXParser(DocumentParser):
    extensions = (".docx",)
    
    def parse(self, path: Path, limits: Any) -> str:
        if not docx:
            return ""
        try:
            doc = docx.Document(str(path))
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception:
            return ""


class PPTXParser(DocumentParser):
    extensions = (".pptx",)
    
    def parse(self, path: Path, limits: Any) -> str:
        if not Presentation:
            return ""
        try:
            prs = Presentation(str(path))
            text = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text.append(shape.text)
            return "\n".join(text)
        except Exception:
            return ""


class XLSXParser(DocumentParser):
    extensions = (".xlsx",)
    
    def parse(self, path: Path, limits: Any) -> str:
        if not load_workbook:
            return ""
        try:
            wb = load_workbook(str(path), read_only=True, data_only=True)
            text = []
            for sheet in wb.worksheets:
                text.append(f"--- Sheet: {sheet.title} ---")
                for row in sheet.iter_rows(values_only=True):
                    row_str = " | ".join([str(cell) for cell in row if cell is not None])
                    if row_str.strip():
                        text.append(row_str)
            return "\n".join(text)
        except Exception:
            return ""


class ParserRegistry:
    def __init__(self):
        self._parsers = {}
        self._register_all()
        
    def _register_all(self):
        parsers = [TextParser(), CSVParser(), PDFParser(), DOCXParser(), PPTXParser(), XLSXParser()]
        for p in parsers:
            for ext in p.extensions:
                self._parsers[ext.lower()] = p
                
    def get_parser(self, extension: str) -> DocumentParser | None:
        return self._parsers.get(extension.lower())
    
    @property
    def supported_extensions(self) -> set[str]:
        return set(self._parsers.keys())
