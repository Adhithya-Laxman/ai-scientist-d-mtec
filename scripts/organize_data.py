#!/usr/bin/env python3
"""Sort local documents by filename only; preview unless --apply is supplied.

Run from the repository: python3 scripts/organize_data.py [--apply]
Raw files are copied unchanged. No extraction, model calls, or network access.
Every classification is provisional and requires local human review.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata


CATEGORIES = ("context", "questions", "solutions", "needs_review")
DOCUMENTS = {".pdf", ".doc", ".docx", ".odt", ".ppt", ".pptx", ".odp", ".rtf"}
COLLECTION = "MTEC Magic Drive 2022-25"
NEGATIVE = r"\b(?:no|without)\s*(?:solutions?|answers?)\b"
SOLUTION = r"\b(?:solutions?|sols?|solved|answers?|rubrics?|losung(?:en)?|loesung(?:en)?|musterlosung|marking scheme|answer key)\b"
REVIEW = r"\b(?:annotated|attempt review|notes?|feedback|comments?|group|team|report|draft|deliverables?|abgabe|submission|skrip|skript|entwurf|berechnung|survey|umfrage)\b"
QUESTION = r"\b(?:questions?|fragen|aufgaben|exams?|mockexam|exercises?|excercises?|problems?|problem sets?|ps\s*\d+)\b"
ASSESSMENT = r"\b(?:assignments?|assignements?|challenges?|tasks?|projects?|exercises?|excercises?|recitation|tutorial|problem sets?|cpa|business plan|pitch deck)\b"
CONTEXT = r"\b(?:slides?|lectures?|readings?|textbooks?|summar(?:y|ies)|kurzzusammenfassung|zusammenfassung|cheat\s*sheets?|formulas?|formeln|formelsammlung|syllabus|manual|printout|handouts?|screencast|essentials)\b"


def normalize(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def classify(relative):
    """Return a candidate category and reason, never a content-safety verdict."""
    name = normalize(relative.stem)
    parents = normalize("/".join(relative.parts[:-1]))
    without_answers = bool(re.search(NEGATIVE, name))
    searchable = re.sub(NEGATIVE, " ", f"{parents} {name}")
    if re.search(SOLUTION, searchable):
        return "solutions", "solution, answer, or rubric label; may contain questions too"
    if re.search(REVIEW, f"{parents} {name}"):
        return "needs_review", "annotated material, notes, or possible student work"
    if relative.suffix.lower() not in DOCUMENTS:
        return "needs_review", "supporting data, code, archive, media, or unknown format"
    if without_answers or re.search(QUESTION, name):
        return "questions", "question, exam, exercise, or without-solutions filename"
    if re.fullmatch(r"assign(?:ment|ement)\s*\d+", name) or "assignment sheet" in name:
        return "questions", "assignment sheet filename"
    if re.search(ASSESSMENT, f"{parents} {name}"):
        return "needs_review", "assessment-related material without a clear question/answer label"
    if re.search(CONTEXT, f"{parents} {name}") or re.search(r"\b(?:week|part)\s*\d+\b", parents):
        return "context", "lecture, reading, summary, or reference-material label"
    if re.match(r"^\d{1,2}\s+[a-z]", name):
        return "context", "numbered lecture-material candidate"
    return "needs_review", "filename does not establish its role"


def make_plan(source, output):
    """Inspect paths only, completing validation before anything is copied."""
    if not source.is_dir():
        raise ValueError("Source must be an existing directory.")
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists. Choose a new output; nothing will be overwritten.")
    if source == output or output in source.parents:
        raise ValueError("Output must not contain the source directory.")
    plan, destinations = [], set()

    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(source, followlinks=False, onerror=walk_error):
        dirs.sort()
        for name in dirs + files:
            if (Path(directory) / name).is_symlink():
                raise ValueError("Source contains a symlink. Resolve it locally before organizing.")
        for name in sorted(files):
            path = Path(directory) / name
            if not path.is_file():
                raise ValueError("Source contains a non-regular file.")
            relative = path.relative_to(source)
            category, reason = classify(relative)
            # Remove the known download wrappers while retaining course/subfolder names.
            parts = relative.parts
            if COLLECTION in parts[:-1]:
                parts = parts[parts.index(COLLECTION) + 1:]
            destination = Path(category, *parts).as_posix()
            if destination in destinations:
                raise ValueError("Destination collision. Choose a more specific source directory.")
            destinations.add(destination)
            plan.append({
                "source": relative.as_posix(),
                "destination": destination,
                "category": category,
                "reason": reason,
                "review_status": "required",
            })
    if not plan:
        raise ValueError("Source contains no files.")
    return plan


def require_ignored(output, repo, plan):
    """Keep manifests and every category within the gitignored data directory."""
    if not output.is_relative_to((repo / "data").resolve()):
        raise ValueError("Output must be inside this repository's data directory.")
    probes = [output / "manifest.json", output / "COPY_COMPLETE"]
    probes += [output / category / "probe.pdf" for category in CATEGORIES]
    probes += [output / entry["destination"] for entry in plan]
    paths = {os.fsencode(probe) for probe in probes}
    result = subprocess.run(
        ["git", "check-ignore", "--stdin", "-z"],
        input=b"\0".join(sorted(paths)) + b"\0", cwd=repo,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0 or set(result.stdout.split(b"\0")) - {b""} != paths:
        raise ValueError("Output is not fully gitignored. Ignore it before proceeding.")


def copy_plan(source, output, plan):
    output.mkdir(parents=True, exist_ok=False)
    for category in CATEGORIES:
        (output / category).mkdir()
    # Write provenance first, so interrupted copies can be traced. Originals stay intact.
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({"source_root": str(source), "classification": "filename_only", "files": plan}, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    for entry in plan:
        original = source / entry["source"]
        if original.is_symlink() or not original.is_file():
            raise ValueError("A source changed since planning; output may be incomplete.")
        destination = output / entry["destination"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with original.open("rb") as incoming, destination.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    # Only a finished copy gets this marker; the manifest alone does not mean success.
    (output / "COPY_COMPLETE").touch(exist_ok=False)


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=repo / "data")
    parser.add_argument("--output", type=Path, default=repo / "data" / "organized")
    parser.add_argument("--apply", action="store_true", help="copy documents locally; default is a read-free preview")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    try:
        if not source.is_relative_to((repo / "data").resolve()):
            raise ValueError("Source must be inside this repository's data directory.")
        plan = make_plan(source, output)
        require_ignored(output, repo, plan)
        counts = Counter(entry["category"] for entry in plan)
        print("Filename-based candidates (all require human review):")
        for category in CATEGORIES:
            print(f"  {category}: {counts[category]}")
        if args.apply:
            copy_plan(source, output, plan)
            print("Copy complete. Originals preserved; provenance is in the local manifest.json.")
        else:
            print("Preview only: no document contents read and no files written. Add --apply to copy.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Organization stopped: {error}\nOriginals are unchanged. An interrupted output must be reviewed locally.\n")


if __name__ == "__main__":
    main()
