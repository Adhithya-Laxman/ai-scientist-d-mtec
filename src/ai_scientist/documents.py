"""Local, human-approved paper preparation. Never prints document contents."""

from ai_scientist import PipelineError
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unicodedata
import zipfile

from .storage import file_hash, fingerprint, read_json, require_private, write_json


@dataclass(frozen=True)
class PreparedPaper:
    document_id: str
    mode: str
    markdown: str = ""
    images: tuple[Path, ...] = ()
    fingerprint: str = ""
    image_data: tuple[bytes, ...] = ()


def _pdf_markdown(source):
    import pdfplumber
    pages, reasons = [], set()
    with pdfplumber.open(source) as pdf:
        if "AcroForm" in pdf.doc.catalog:
            reasons.add("form_fields")
        for number, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            if page.images or page.curves or page.lines or page.rects or page.annots:
                reasons.add("graphics_or_annotations")
            if page.annots:
                reasons.add("annotations_require_review")
            if not text.strip():
                reasons.add("no_extractable_text")
            if "\ufffd" in text or "(cid:" in text or any(unicodedata.category(char) in {"Sm", "Co"} for char in text if char not in "+=<>|"):
                reasons.add("math_or_unmapped_glyphs")
            if any(not char.get("upright", True) or any(marker in char.get("fontname", "").lower() for marker in ("symbol", "math", "cmmi", "cmsy", "cmex")) for char in page.chars):
                reasons.add("complex_text_layout")
            if len({round(char["size"], 1) for char in page.chars if char["text"].strip()}) > 1:
                reasons.add("mixed_text_sizes_require_review")
            pages.append(f"## Page {number}\n\n{text}")
    if not pages:
        raise PipelineError("The document has no pages.")
    return "\n\n---\n\n".join(pages) + "\n", len(pages), sorted(reasons)


def _render_pages(source, work):
    import pypdfium2 as pdfium
    images = []
    with pdfium.PdfDocument(source) as pdf:
        pdf.init_forms()
        for index in range(len(pdf)):
            page = pdf[index]
            bitmap = None
            try:
                width, height = page.get_size()
                if width * height * (200 / 72) ** 2 > 25_000_000:
                    raise PipelineError("A page exceeds the rendering size limit; no downsampling was performed.")
                bitmap = page.render(scale=200 / 72, draw_annots=True)
                image = bitmap.to_pil()
                name = f"page_{index + 1:04d}.png"
                try:
                    image.save(work / name)
                finally:
                    image.close()
                images.append(name)
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
    if not images:
        raise PipelineError("The document has no renderable pages.")
    return images


def _docx_markdown(source):
    from docx import Document
    with zipfile.ZipFile(source) as archive:
        if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
            raise PipelineError("Expanded DOCX exceeds the preparation size limit.")
        extra_parts = any(name.startswith(("word/footnotes", "word/endnotes", "word/comments")) for name in archive.namelist())
    document = Document(source)
    unsupported = {"drawing", "pict", "object", "txbxContent", "oMath", "oMathPara", "tbl", "fldChar", "fldSimple", "instrText", "ins", "del", "moveFrom", "moveTo", "altChunk", "sdt", "numPr", "vertAlign", "tabs"}
    reasons = set()
    if extra_parts or any(element.tag.rsplit("}", 1)[-1] in unsupported for element in document.element.iter()):
        reasons.add("docx_unsupported_structure")
    for section in document.sections:
        for story in (section.header, section.first_page_header, section.even_page_header, section.footer, section.first_page_footer, section.even_page_footer):
            if any(paragraph.text.strip() for paragraph in story.paragraphs) or any(element.tag.rsplit("}", 1)[-1] in unsupported for element in story._element.iter()):
                reasons.add("docx_header_or_footer")
    paragraphs = []
    for paragraph in document.paragraphs:
        style = paragraph.style.name if paragraph.style else ""
        if style.startswith("List"):
            reasons.add("docx_list_numbering")
        text = paragraph.text
        if style.startswith("Heading ") and style[-1:] in "123456":
            text = "#" * int(style[-1]) + " " + text
        if text.strip():
            paragraphs.append(text)
    if not paragraphs:
        reasons.add("no_extractable_text")
    return "\n\n".join(paragraphs) + "\n", sorted(reasons)


def _docx_pdf(source, work):
    executable = shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        raise PipelineError("LibreOffice is required for this DOCX; provide a locally reviewed PDF instead.")
    with tempfile.TemporaryDirectory(dir=work, prefix=".libreoffice-") as profile:
        result = subprocess.run(
            [executable, f"-env:UserInstallation={Path(profile).as_uri()}",
             "--headless", "--convert-to", "pdf:writer_pdf_Export", "--outdir", str(work), str(source)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
        )
    converted = work / (source.stem + ".pdf")
    if result.returncode != 0 or not converted.is_file():
        raise PipelineError("DOCX conversion failed; provide a locally reviewed PDF instead.")
    pdf = work / "rendered.pdf"
    converted.rename(pdf)
    tool_version = subprocess.run([executable, "--version"], capture_output=True, timeout=10)
    return pdf, tool_version.stdout.decode("utf-8", errors="replace").strip()


def _source(path: Path, repo: Path) -> Path:
    path = path.absolute()
    root = (repo / "data" / "organized" / "questions").absolute()
    if not path.resolve().is_relative_to(root) or path.suffix.lower() not in {".pdf", ".docx"} or not path.is_file():
        raise PipelineError("Select an explicit PDF/DOCX file inside data/organized/questions.")
    require_private(repo, [path])
    if path.stat().st_size > 100 * 1024 * 1024:
        raise PipelineError("Source exceeds the preparation size limit.")
    return path


def _prepared(source: Path, repo: Path):
    directory = repo / "data" / "prepared" / file_hash(source)
    require_private(repo, [directory / "metadata.json", directory / "approval.json"])
    if not (directory / "metadata.json").is_file():
        raise PipelineError("Prepare this paper before approval or execution.")
    metadata = read_json(directory / "metadata.json")
    recorded = metadata.pop("fingerprint")
    if metadata["document_id"] != file_hash(source) or fingerprint(metadata) != recorded:
        raise PipelineError("Preparation changed; prepare and approve the paper again.")
    for name, expected in metadata["artifacts"].items():
        if Path(name).name != name or name in {".", ".."}:
            raise PipelineError("Invalid prepared artifact path.")
        artifact = directory / name
        require_private(repo, [artifact])
        if not artifact.is_file() or file_hash(artifact) != expected:
            raise PipelineError("Prepared artifacts changed; prepare and approve again.")
    metadata["fingerprint"] = recorded
    return directory, metadata


def prepare(path: Path, repo: Path) -> Path:
    source = _source(Path(path), Path(repo))
    document_id = file_hash(source)
    target = repo / "data" / "prepared" / document_id
    require_private(repo, [target / "metadata.json", target / "input.md"])
    if target.exists():
        return _prepared(source, repo)[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".prepare-") as temporary:
        work = Path(temporary)
        extra_artifacts, tool_versions = [], {}
        if source.suffix.lower() == ".docx":
            markdown, reasons = _docx_markdown(source)
            page_count = None
            if reasons:
                visual_source, tool_versions["libreoffice"] = _docx_pdf(source, work)
                extra_artifacts = ["rendered.pdf"]
        else:
            visual_source = source
            markdown, page_count, reasons = _pdf_markdown(source)
        if reasons:
            artifact_names = _render_pages(visual_source, work)
            if page_count is not None and len(artifact_names) != page_count:
                raise PipelineError("Rendered page count differs from the source; no preparation was published.")
            page_count = len(artifact_names)
            artifact_names += extra_artifacts
            mode = "images"
        else:
            (work / "input.md").write_text(markdown, encoding="utf-8")
            artifact_names, mode = ["input.md"], "markdown"
        require_private(repo, [target / name for name in artifact_names])
        metadata = {
            "document_id": document_id, "mode": mode, "page_count": page_count,
            "artifacts": {name: file_hash(work / name) for name in artifact_names},
            "reasons": reasons,
            "conversion": {"ready": not (source.suffix.lower() == ".docx" and reasons)
                           and not any(reason in reasons for reason in ("form_fields", "annotations_require_review")),
                           "checks": ["complete_page_sequence" if mode == "images" else "simple_structure_text_extraction",
                                      "artifact_hashes", "unchanged_source"],
                           "issues": reasons if source.suffix.lower() == ".docx" else
                                     [reason for reason in reasons if reason in {"form_fields", "annotations_require_review"}]},
            "converter": {"pipeline": "2", "pdfplumber": version("pdfplumber"), "python-docx": version("python-docx"), "pypdfium2": version("pypdfium2"), "dpi": 200, **tool_versions},
        }
        metadata["fingerprint"] = fingerprint(metadata)
        write_json(work / "metadata.json", metadata)
        if file_hash(source) != document_id:
            raise PipelineError("Source changed during preparation.")
        work.rename(target)
    return target


def approve(path: Path, repo: Path, *, reviewed_conversion=False) -> Path:
    """Human question-only approval; flagged conversions require an explicit review."""
    source = _source(Path(path), Path(repo))
    directory, metadata = _prepared(source, repo)
    automatic = metadata.get("conversion", {}).get("ready") is True
    if not automatic and not reviewed_conversion:
        raise PipelineError("Flagged or older conversion requires local review and --reviewed-conversion.")
    write_json(directory / "approval.json", {
        "fingerprint": metadata["fingerprint"], "question_only": True, "faithful": True,
        "conversion_check": "automatic" if automatic else "human_review",
        "approved_at": datetime.now(timezone.utc).isoformat(),
    })
    return directory


def load_approved(path: Path, repo: Path) -> PreparedPaper:
    source = _source(Path(path), Path(repo))
    directory, metadata = _prepared(source, repo)
    approval_path = directory / "approval.json"
    if not approval_path.is_file():
        raise PipelineError("Human approval is required before execution.")
    approval = read_json(approval_path)
    if approval.get("fingerprint") != metadata["fingerprint"] or approval.get("question_only") is not True or approval.get("faithful") is not True:
        raise PipelineError("Approval is no longer valid.")
    if metadata["mode"] == "markdown" and set(metadata["artifacts"]) == {"input.md"}:
        data = (directory / "input.md").read_bytes()
        if hashlib.sha256(data).hexdigest() != metadata["artifacts"]["input.md"]:
            raise PipelineError("Prepared text changed during loading.")
        return PreparedPaper(metadata["document_id"], "markdown", markdown=data.decode("utf-8"), fingerprint=metadata["fingerprint"])
    if metadata["mode"] == "images":
        names = [f"page_{index + 1:04d}.png" for index in range(metadata["page_count"])]
        if not names or not set(names).issubset(metadata["artifacts"]):
            raise PipelineError("Prepared page sequence is incomplete.")
        images = tuple(directory / name for name in names)
        data = tuple(path.read_bytes() for path in images)
        if any(hashlib.sha256(content).hexdigest() != metadata["artifacts"][name] for name, content in zip(names, data)):
            raise PipelineError("Prepared images changed during loading.")
        return PreparedPaper(metadata["document_id"], "images", images=images, fingerprint=metadata["fingerprint"], image_data=data)
    raise PipelineError("Invalid prepared input mode.")
