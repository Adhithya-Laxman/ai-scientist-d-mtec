"""Role-scoped unattended documents; automatic checks never claim human approval."""

from dataclasses import dataclass
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import version
import io
from pathlib import Path
import shutil
import tempfile
import unicodedata

from . import PipelineError
from .documents import PreparedPaper, _docx_markdown, _docx_pdf, _render_pages
from .storage import file_hash, fingerprint, read_json, require_private, write_json


ROLES = {"questions", "solutions", "rubrics"}


@dataclass(frozen=True)
class PreparedDocument:
    source: Path
    directory: Path
    metadata: dict

    @property
    def document_id(self):
        return self.metadata["document_id"]

    @property
    def markdown(self):
        return (self.directory / "input.md").read_text(encoding="utf-8")

    @property
    def images(self):
        return tuple(self.directory / page["image"] for page in self.metadata["pages"] if page["image"])

    def as_paper(self, *, markdown=None):
        images = self.images
        return PreparedPaper(self.document_id, "dual" if images else "markdown",
                             self.markdown if markdown is None else markdown, images,
                             self.metadata["fingerprint"], tuple(path.read_bytes() for path in images))


def document_source(path, repo, role):
    if role not in ROLES:
        raise PipelineError("Unknown document role.")
    path, repo = Path(path).absolute(), Path(repo).resolve()
    roots = [repo / "data" / "organized" / role]
    if role == "rubrics":
        roots.append(repo / "data/organized/solutions")
    if not any(path.resolve().is_relative_to(root) for root in roots) or path.suffix.lower() not in {".pdf", ".docx"} or not path.is_file():
        raise PipelineError(f"Select a PDF/DOCX inside data/organized/{role}.")
    require_private(repo, [path])
    if path.stat().st_size > 100 * 1024 * 1024:
        raise PipelineError("Document exceeds the local preparation size limit.")
    return path


def _pdf_pages(source):
    import pdfplumber
    pages = []
    with pdfplumber.open(source) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            tables = page.extract_tables()
            for index, table in enumerate(tables, 1):
                rows = [" | ".join((cell or "").replace("\n", " ") for cell in row) for row in table]
                text += f"\n\nTable {index}\n" + "\n".join(rows)
            uncertain = (not text.strip() or "\ufffd" in text or "(cid:" in text
                         or any(unicodedata.category(char) in {"Sm", "Co"} for char in text if char not in "+=<>|")
                         or any(not char.get("upright", True) or any(marker in char.get("fontname", "").lower()
                                for marker in ("symbol", "math", "cmmi", "cmsy", "cmex")) for char in page.chars))
            pages.append({"number": number, "text": text, "needs_ocr": uncertain,
                          "has_visuals": bool(page.images or page.curves or page.lines or page.rects),
                          "image": f"page_{number:04d}.png"})
    if not pages:
        raise PipelineError("Document has no pages.")
    return pages


def prepare_document(path, repo, *, role):
    """Prepare an explicitly selected role; retain literal text and all visual pages."""
    repo = Path(repo).resolve()
    source = document_source(path, repo, role)
    document_id = file_hash(source)
    target = repo / "data/pipeline/prepared" / fingerprint({"source": document_id, "role": role, "version": 1})
    require_private(repo, [target / "metadata.json", target / "input.md"])
    if target.exists():
        metadata = read_json(target / "metadata.json")
        recorded = metadata.pop("fingerprint")
        if (fingerprint(metadata) != recorded or metadata.get("document_id") != document_id
                or metadata.get("role") != role):
            raise PipelineError("Prepared document metadata changed.")
        for name, digest in metadata["artifacts"].items():
            if Path(name).name != name:
                raise PipelineError("Invalid prepared document artifact.")
            require_private(repo, [target / name])
            if file_hash(target / name) != digest:
                raise PipelineError("Prepared document artifact changed.")
        metadata["fingerprint"] = recorded
        return PreparedDocument(source, target, metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=target.parent) as temporary:
        work = Path(temporary)
        artifacts, versions = [], {}
        visual = source
        if source.suffix.lower() == ".docx":
            markdown, reasons = _docx_markdown(source)
            if shutil.which("soffice") or shutil.which("libreoffice") or reasons:
                visual, versions["libreoffice"] = _docx_pdf(source, work)
                artifacts.append("rendered.pdf")
            else:
                visual = None
                pages = [{"number": 1, "text": markdown, "needs_ocr": False, "has_visuals": False, "image": None}]
        if visual is not None:
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                pages = _pdf_pages(visual)
                images = _render_pages(visual, work)
            if len(images) != len(pages):
                raise PipelineError("Rendered page sequence is incomplete.")
            artifacts.extend(images)
        markdown = "\n\n---\n\n".join(f"## Page {page['number']}\n\n{page['text']}" for page in pages) + "\n"
        (work / "input.md").write_text(markdown, encoding="utf-8")
        artifacts.append("input.md")
        require_private(repo, [target / name for name in artifacts])
        metadata = {"schema_version": 1, "document_id": document_id, "role": role,
                    "validation_source": "automatic", "pages": pages,
                    "artifacts": {name: file_hash(work / name) for name in artifacts},
                    "converter": {name: version(name) for name in ("pdfplumber", "pypdfium2", "python-docx")},
                    "tools": versions}
        metadata["fingerprint"] = fingerprint(metadata)
        write_json(work / "metadata.json", metadata)
        if file_hash(source) != document_id:
            raise PipelineError("Source changed during preparation.")
        work.rename(target)
    return PreparedDocument(source, target, metadata)
