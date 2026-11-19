"""Local, resource-free Markdown/MathML PDFs with explicit conversion flags."""

from html import escape
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from . import PipelineError


def render_submission(markdown: str, destination: Path, submission_id: str) -> dict:
    from latex2mathml.converter import convert
    from markdown_it import MarkdownIt
    from mdit_py_plugins.dollarmath import dollarmath_plugin
    from mdit_py_plugins.texmath import texmath_plugin
    import pypdfium2 as pdfium

    executable = shutil.which("google-chrome") or shutil.which("chromium")
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not executable and mac_chrome.is_file():  # macOS installs Chrome as an app bundle, not on PATH
        executable = str(mac_chrome)
    if not executable:
        raise PipelineError("Local Chrome/Chromium is required to render submission PDFs.")
    issues, math_count = set(), [0]

    def math(source, options):
        math_count[0] += 1
        try:
            result = convert(source, display="block" if options["display_mode"] else "inline")
            tree = ET.fromstring(result)
            if "\\" in "".join(tree.itertext()) or any(
                element.tag.rsplit("}", 1)[-1] in {"merror", "annotation-xml"}
                or any(key.lower().endswith(("href", "src")) for key in element.attrib)
                for element in tree.iter()
            ):
                raise ValueError("Unsupported math")
            return result
        except Exception:
            issues.add("unsupported_math")
            return '<code class="flagged">' + escape(source) + "</code>"

    def image(renderer, tokens, index, options, env):
        issues.add("image_requires_review")
        return '<span class="flagged">[Image not fetched: ' + escape(tokens[index].content) + "]</span>"

    def link_open(renderer, tokens, index, options, env):
        return "<span>"

    def link_close(renderer, tokens, index, options, env):
        # Preserve the target as text; it is never a clickable/fetched resource.
        level = 1
        for previous in reversed(tokens[:index]):
            if previous.type == "link_close":
                level += 1
            if previous.type == "link_open":
                level -= 1
                if level == 0:
                    return " (" + escape(previous.attrGet("href") or "") + ")</span>"
        return "</span>"

    parser = MarkdownIt("js-default").enable("table").use(dollarmath_plugin, renderer=math, double_inline=True)
    parser.use(texmath_plugin, delimiters="brackets")
    def math_token(renderer, tokens, index, options, env):
        token = tokens[index]
        return math(token.content, {"display_mode": token.type != "math_inline"})
    for token_type in ("math_inline", "math_block", "math_block_eqno"):
        parser.add_render_rule(token_type, math_token)
    parser.add_render_rule("image", image)
    parser.add_render_rule("link_open", link_open)
    parser.add_render_rule("link_close", link_close)
    if re.search(r"<\s*(?:script|iframe|img|style|object)\b", markdown, re.I):
        issues.add("raw_html_requires_review")
    body = parser.render(markdown)
    html = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; font-src 'none'; script-src 'none'; img-src 'none'">
<title>Anonymous answer</title><style>
@page { size: A4; margin: 18mm; }
body { font: 11pt 'DejaVu Sans', sans-serif; line-height: 1.5; overflow-wrap: anywhere; }
h1,h2,h3 { break-after: avoid; } h1 {font-size:18pt} h2 {font-size:15pt}
pre { white-space: pre-wrap; font-size:9pt; } code {font-family:monospace}
table { border-collapse:collapse; width:100%; } td,th {border:1px solid #aaa;padding:5px}
math {font-size:1.1em} .flagged {background:#fff1d6}
</style></head><body>""" + "<h1>Submission " + escape(submission_id) + "</h1>" + body + "</body></html>"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pdf-", dir=destination.parent) as temp:
        work = Path(temp)
        source, pdf = work / "answer.html", work / "answer.pdf"
        source.write_text(html, encoding="utf-8")
        result = subprocess.run([
            executable, "--headless", "--disable-gpu", "--disable-background-networking",
            "--disable-extensions", "--disable-component-update", "--disable-sync", "--no-first-run",
            "--host-resolver-rules=MAP * ~NOTFOUND", "--no-pdf-header-footer",
            "--user-data-dir=" + str(work / "profile"), "--print-to-pdf=" + str(pdf), source.as_uri(),
        ], capture_output=True, timeout=90)
        if result.returncode or not pdf.is_file():
            raise PipelineError("Local PDF rendering failed; no submission was published.")
        with pdfium.PdfDocument(pdf) as document:
            page_count = len(document)
            extracted = []
            for page in document:
                textpage = page.get_textpage()
                try:
                    extracted.append(textpage.get_text_range())
                    width, height = page.get_size()
                    for index in range(textpage.count_chars()):
                        left, bottom, right, top = textpage.get_charbox(index)
                        if min(left, bottom) < -1 or right > width + 1 or top > height + 1:
                            issues.add("page_overflow")
                finally:
                    textpage.close()
                    page.close()
        text = "\n".join(extracted)
        if not page_count or "\ufffd" in text or not text.strip():
            issues.add("missing_text_or_glyphs")
        # Compare non-math/code prose tokens; equations need separate render checks.
        tokens = parser.parse(markdown)
        expected = [child.content for token in tokens for child in (token.children or [])
                    if child.type in {"text", "code_inline"}]
        actual_words = set(re.findall(r"\w+", text))
        if any(word not in actual_words for value in expected for word in re.findall(r"\w+", value)):
            issues.add("text_coverage_requires_review")
        shutil.copyfile(pdf, destination)
    return {"renderer": "chrome-mathml-v2", "page_count": page_count,
            "math_count": math_count[0], "issues": sorted(issues), "ready": not issues}
