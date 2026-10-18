"""Local prompts behind scripts/run_paper.sh; no independent inference pipeline."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import getpass
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from . import PipelineError
from .cli import main as cli
from .models.registry import MODELS
from .scoring import MARK_FIELDS, load_marking_specification
from .storage import file_hash, fingerprint, read_json, require_private, write_json
from .strategies.question_types import TYPES


class Stopped(Exception):
    pass


def ask(prompt, default=None, valid=lambda value: bool(value)):
    while True:
        try:
            value = input(prompt + (f" [{default}]" if default is not None else "") + ": ").strip()
        except EOFError:
            raise Stopped from None
        value = value or default
        if value is not None and valid(value):
            return value
        print("Invalid entry; please try again.")


def yes(prompt):
    return ask(prompt + " [y/n]", "n", lambda value: value.lower() in {"y", "yes", "n", "no"}).lower() in {"y", "yes"}


def gate(prompt):
    if not yes(prompt):
        raise Stopped


def number(prompt, valid=lambda value: value >= 0):
    def accepted(value):
        try:
            decimal = Decimal(value)
            # Keep the written JSON numeric value exactly equal to the human entry.
            return decimal.is_finite() and valid(decimal) and Decimal(str(float(decimal))) == decimal
        except (InvalidOperation, ValueError, OverflowError):
            return False
    value = Decimal(ask(prompt, valid=accepted))
    return int(value) if value == value.to_integral_value() else float(value)


def identifier(prompt):
    return ask(prompt, valid=lambda value: re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()-]*", value) is not None)


def local_path(repo, value):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    path = Path(value).expanduser()
    return path.absolute() if path.is_absolute() else (repo / path).absolute()


def model_selection(value):
    tokens = value.replace(",", " ").split()
    if tokens == ["all"]:
        return tokens
    numbers = {str(index): key for index, key in enumerate(MODELS, 1)}
    keys = [numbers.get(token, token) for token in tokens]
    return list(dict.fromkeys(keys)) if keys and all(key in MODELS for key in keys) else None


def setup(repo, session):
    paper = local_path(repo, ask("Question-only PDF/DOCX path"))
    require_private(repo, [paper])
    if (not paper.resolve().is_relative_to(repo / "data/organized/questions")
            or not paper.is_file() or paper.suffix.lower() not in {".pdf", ".docx"}):
        raise PipelineError("Select a PDF/DOCX inside data/organized/questions.")
    for index, (key, module) in enumerate(MODELS.items(), 1):
        vision = {True: "vision", False: "text only", None: "vision unverified"}[module.MODEL.vision]
        print(f"{index:2}. {key} ({vision})")
    selection = model_selection(ask("Model numbers/keys separated by spaces or commas, or all",
                                    valid=lambda value: model_selection(value) is not None))
    limits = local_path(repo, ask("Verified limits JSON path", "data/deployment_limits.json"))
    require_private(repo, [limits])
    if not limits.is_file():
        print("No limits file exists. Public setup checks selected profiles and downloads reviewed tokenizer/processor files (no weights or keys). Unverified profiles remain blocked.")
        gate("Create the missing limits file and tokenizer assets for the selected model now?")
        command(repo, "setup", "--models", *selection, "--output", limits)
    toolkit = local_path(repo, ask("Toolkit checkout path", "../command_line_scoring"))
    if not all((toolkit / name).is_file() for name in ("exam_common.py", "compile_ai_grades.py")):
        raise PipelineError("Select the command_line_scoring source checkout.")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,73}", session.stem) is None:
        raise PipelineError("Session filename must use up to 74 letters, digits, hyphens or underscores.")
    return {"schema_version": 1, "run_id": session.stem, "paper": str(paper),
            "models": selection, "limits": str(limits), "toolkit": str(toolkit), "completed": ["setup"]}


def scoring_policy(maximum):
    print("Scoring: 1 = all-or-nothing; 2 = fixed increments; 3 = explicit allowed scores; 4 = continuous partial credit.")
    choice = ask("Scoring policy number", valid=lambda value: value in {"1", "2", "3", "4"})
    if choice == "1":
        return {"score_mode": "allowed", "allowed_points": [0, maximum]}
    if choice == "2":
        step = number("Point increment", lambda value: value > 0 and Decimal(str(maximum)) % value == 0)
        return {"score_mode": "step", "score_step": step}
    if choice == "3":
        count = int(number("Number of allowed scores (including zero and maximum)", lambda value: value >= 2 and value == int(value)))
        allowed = []
        for _ in range(count):
            allowed.append(number("Next allowed score, ascending", lambda value:
                           (not allowed and value == 0) or (bool(allowed) and Decimal(str(allowed[-1])) < value <= Decimal(str(maximum)))))
        if allowed[-1] != maximum:
            raise PipelineError("Allowed scores must end at the maximum; start this rubric stage again.")
        return {"score_mode": "allowed", "allowed_points": allowed}
    return {"score_mode": "continuous"}


def approved_map(repo, state):
    if "classify" not in state["completed"]:
        raise PipelineError("Classify and approve the question-type inventory first.")
    path = Path(state["classification_file"])
    require_private(repo, [path])
    if file_hash(path) != state["classification_hash"]:
        raise PipelineError("The approved question map changed; start a fresh session.")
    return read_json(path)["questions"]


def rubric(repo, state):
    questions = approved_map(repo, state)
    directory = repo / "data/marking" / state["run_id"]
    config, manifest = directory / "exam_config.json", directory / "rubric_manifest.json"
    policies_file = directory / "type_policies.json"
    require_private(repo, [config, manifest, policies_file])
    if directory.exists():
        raise PipelineError("A marking specification already exists; preserve it and use a fresh session.")
    title = ask("Your exam/marking title")
    print("Enter one HUMAN policy per detected type. The approved map selects the policy; no rubric goes to a model.")
    print("These are score constraints for HUMAN marking, not automatic answer matching.")
    print("Scores must be between zero and each maximum; this toolkit does not support negative marking.")
    policies = {}
    for kind, name in TYPES.items():
        count = sum(unit["type"] == kind for unit in questions)
        if not count:
            continue
        print(f"\n{name}: {count} approved unit(s). Grouped subitems/matching pairs are marked independently.")
        maximum = number("Maximum points per criterion", lambda value: value > 0)
        policy = scoring_policy(maximum)
        notes = ask("Your grading rule, key or tolerance (stored locally only)")
        gate("Accept this policy for the detected type?")
        policies[kind] = {"max_points": maximum, **policy, "notes": notes}
    defaults = yes("Use these per-type maxima for every mapped unit? (n = enter per-unit maxima)")
    items = []
    for unit in questions:
        policy = policies[unit["type"]]
        maximum = policy["max_points"]
        grid = {key: policy[key] for key in ("score_mode", "score_step", "allowed_points") if key in policy}
        if not defaults:
            maximum = number(f"Maximum points for {unit['id']} ({TYPES[unit['type']]})", lambda value: value > 0)
            if maximum != policy["max_points"]:
                if grid.get("allowed_points") == [0, policy["max_points"]]:
                    grid["allowed_points"] = [0, maximum]
                else:
                    print("Confirm the scoring policy for this different maximum.")
                    grid = scoring_policy(maximum)
        items.append({"rubric_item": unit["id"], "rubric_name": f"{unit['id']} - {TYPES[unit['type']]}",
                      "max_points": maximum, "part_id": unit["part_id"], "problem_id": unit["problem_id"],
                      **grid, "notes": policy["notes"], "dependencies": []})
    total = sum(Decimal(str(item["max_points"])) for item in items)
    print(f"Rubric: {len(items)} criteria; maximum total {total} points.")
    gate("Freeze your rubric before viewing any model answers?")
    write_json(config, {"schema_version": 1, "exam_id": state["run_id"], "exam_title": title,
               "approved_for_scoring": False, "paths": {"manifest": manifest.name, "rubric": "Rubrics/rubric.pdf",
               "prompt_template": "Prompts/template.txt", "prompt": "Prompts/prompt.txt", "exams": "RawExams", "evals": "evals"},
               "filename_pattern": r"Exam(?P<id>[0-9]+)", "identity_mode": "numeric", "max_combined_pdf_bytes": 50000000,
               "rubric_validation": {"mode": "headings", "approved_sha256": ""}, "notes": "Human marking only."})
    write_json(manifest, {"exam_id": state["run_id"], "expected_total_max_points": float(total), "items": items})
    write_json(policies_file, {"schema_version": 1, "types": policies})
    load_marking_specification(repo, state["toolkit"], config)
    state.update(marking_config=str(config), marking_hash=fingerprint([file_hash(path) for path in (config, manifest, policies_file)]))
    print("Human rubric saved locally; it is not included in solver requests.")


def command(repo, *args, partial=False):
    code = cli(["--repo", str(repo), *map(str, args)])
    if code and not (partial and code == 2):
        raise PipelineError("The pipeline stopped; inspect its operational message above. Completed files were preserved.")
    return code


def prepare_paper(repo, state):
    command(repo, "prepare", "--input", state["paper"])
    directory = repo / "data/prepared" / file_hash(Path(state["paper"]))
    metadata = read_json(directory / "metadata.json")
    print(f"Review the original and prepared {metadata['mode']} artifacts locally: {directory}")
    gate("Have you checked that the original contains questions only, with no solutions, rubrics or answer-bearing annotations?")
    flags = []
    if metadata.get("conversion", {}).get("ready") is not True:
        gate("Have you reviewed the flagged conversion and confirmed that it preserves all question content?")
        flags = ["--reviewed-conversion"]
    command(repo, "approve", "--input", state["paper"], *flags)
    state["document_id"] = metadata["document_id"]


def frozen_rubric(repo, state):
    approved_map(repo, state)
    if "rubric" not in state["completed"]:
        raise PipelineError("Define and freeze your human rubric first.")
    config = Path(state["marking_config"])
    manifest = config.parent / "rubric_manifest.json"
    paths = (config, manifest, config.parent / "type_policies.json")
    require_private(repo, paths)
    if fingerprint([file_hash(path) for path in paths]) != state["marking_hash"]:
        raise PipelineError("Your frozen rubric changed; preserve this experiment and start a new session.")


def run_paper(repo, state):
    if "prepare" not in state["completed"]:
        raise PipelineError("Prepare and approve the question-only paper first.")
    frozen_rubric(repo, state)
    print("Selected models: " + ", ".join(state["models"]))
    print("Only the approved question paper is sent; your rubric and marking files stay local.")
    gate("Send this approved paper to the selected Swiss AI models now?")
    resume = []
    if (repo / "results" / state["run_id"] / "config.json").exists():
        gate("Resume this existing run using its frozen settings and remaining attempt budget?")
        resume = ["--resume"]
    inference(repo, "run", "--input", state["paper"], "--models", *state["models"],
              "--run-id", state["run_id"], "--limits-file", state["limits"], *resume, partial=True)
    with (repo / "results" / state["run_id"] / "responses.csv").open(newline="", encoding="utf-8") as stream:
        answered = sum(row["status"] in {"success", "incomplete"} and bool(row["answer_markdown"].strip())
                       for row in csv.DictReader(stream))
    if not answered:
        raise PipelineError("No nonempty answers are available. Review the blocked/error statuses locally; changed settings require a fresh session.")
    print(f"{answered} nonempty answer(s) available. Truncated answers retain their incomplete status.")


def inference(repo, *args, partial=False):
    previous_key = os.environ.get("SWISSAI_RESEARCH_API_KEY")
    try:
        if not previous_key:
            if not sys.stdin.isatty():
                raise PipelineError("Hidden key entry requires an interactive terminal; otherwise set SWISSAI_RESEARCH_API_KEY in the environment.")
            key = getpass.getpass("Swiss AI API key (hidden; kept in this process only): ")
            if not key.strip():
                raise Stopped
            os.environ["SWISSAI_RESEARCH_API_KEY"] = key
        command(repo, *args, partial=partial)
    finally:
        if previous_key is None:
            os.environ.pop("SWISSAI_RESEARCH_API_KEY", None)
        else:
            os.environ["SWISSAI_RESEARCH_API_KEY"] = previous_key


def type_choice():
    print("\n".join(f"{index}. {name}" for index, name in enumerate(TYPES.values(), 1)))
    return list(TYPES)[int(ask("Correct question type number", valid=lambda value: value in set("12345678"))) - 1]


def classify_paper(repo, state):
    if "prepare" not in state["completed"]:
        raise PipelineError("Prepare and approve the question-only paper first.")
    classifier = state["models"][0] if state["models"] != ["all"] else "gemma4-31b"
    classifier = model_selection(ask("Classifier model number/key", classifier,
                lambda value: model_selection(value) is not None
                and model_selection(value) != ["all"] and len(model_selection(value)) == 1))[0]
    print("The classifier receives the approved paper and type names only; it receives no human rubric.")
    gate("Send the approved paper for question-type classification?")
    run_id = state["run_id"] + "-types"
    resume = ["--resume"] if (repo / "results" / run_id / "config.json").exists() else []
    inference(repo, "run", "--input", state["paper"], "--models", classifier, "--strategy", "question-types",
              "--run-id", run_id, "--limits-file", state["limits"], *resume)
    with (repo / "results" / run_id / "responses.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0]["status"] != "success":
        raise PipelineError("Classification requires one complete successful response; no partial map was approved.")
    answer = rows[0]["answer_markdown"].strip()
    if answer.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", answer, re.S)
        answer = match.group(1) if match else answer
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError
            result[key] = value
        return result
    try:
        mapping = json.loads(answer, object_pairs_hook=unique)
        if (not isinstance(mapping, dict) or set(mapping) != {"questions"}
                or not isinstance(mapping["questions"], list) or not mapping["questions"]):
            raise ValueError
        seen = set()
        for unit in mapping["questions"]:
            if (not isinstance(unit, dict) or set(unit) != {"id", "problem_id", "part_id", "type", "needs_review"}
                    or unit["type"] not in TYPES or type(unit["needs_review"]) is not bool):
                raise ValueError
            for name in ("id", "problem_id", "part_id"):
                if not isinstance(unit[name], str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()-]*", unit[name]) is None:
                    raise ValueError
            if unit["id"].casefold() in seen:
                raise ValueError
            seen.add(unit["id"].casefold())
    except (ValueError, TypeError):
        raise PipelineError("Classifier returned an invalid inventory. No question map was approved; inspect the response locally.") from None
    for unit in mapping["questions"]:
        print(f"{unit['id']}: {TYPES[unit['type']]}")
        if unit["needs_review"]:
            print("Classifier flagged this unit for your decision.")
            unit["type"] = type_choice()
            unit["needs_review"] = False
    while yes("Correct a type or add/remove a question unit?"):
        action = ask("1 = correct type; 2 = add missing unit; 3 = remove unit", valid=lambda value: value in {"1", "2", "3"})
        label = identifier("Unit ID")
        matches = [unit for unit in mapping["questions"] if unit["id"] == label]
        if action == "2" and not matches:
            mapping["questions"].append({"id": label, "problem_id": identifier("Parent problem ID"),
                "part_id": identifier("Part ID"), "type": type_choice(), "needs_review": False})
        elif action in {"1", "3"} and matches:
            if action == "1":
                matches[0]["type"] = type_choice()
            else:
                mapping["questions"].remove(matches[0])
        else:
            print("That ID does not match the selected action; no change made.")
    if not mapping["questions"]:
        raise PipelineError("At least one question unit is required.")
    identifiers = [unit["id"].casefold() for unit in mapping["questions"]]
    if len(set(identifiers)) != len(identifiers):
        raise PipelineError("Unit IDs must be unique ignoring case; no map was approved.")
    parents = {}
    for unit in mapping["questions"]:
        part = unit["part_id"].casefold()
        owner = (unit["part_id"], unit["problem_id"])
        if part in parents and parents[part] != owner:
            raise PipelineError("A part must have one consistent label and parent problem; no map was approved.")
        parents[part] = owner
        print(f"Approved inventory candidate: {unit['id']} / {TYPES[unit['type']]}")
    gate("Have you checked every question/subitem against the paper and approved this complete type map?")
    destination = repo / "data/classifications" / (state["run_id"] + ".json")
    require_private(repo, [destination])
    if destination.exists():
        raise PipelineError("A classification file already exists; preserve it and start a fresh session.")
    write_json(destination, mapping)
    state.update(classifier_model=classifier, classification_file=str(destination), classification_hash=file_hash(destination))


def export_answers(repo, state):
    if "run" not in state["completed"]:
        raise PipelineError("Finish a solver run with nonempty answers first.")
    frozen_rubric(repo, state)
    command(repo, "scoring", "export", "--run-id", state["run_id"], "--batch-id", state["run_id"])
    state["workspace"] = str(repo / "results/scoring" / state["run_id"] / state["document_id"])
    print("Anonymous answer PDFs: " + str(Path(state["workspace"]) / "RawExams"))


def save_marks(path, rows):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=MARK_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
                                 for key, value in row.items()})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def mark_answers(repo, state):
    if "export" not in state["completed"]:
        raise PipelineError("Export anonymous submissions first.")
    frozen_rubric(repo, state)
    marks = repo / "results" / (state["run_id"] + "-human-marks.csv")
    require_private(repo, [marks, marks.with_suffix(".csv.metadata.json")])
    args = ["--workspace", state["workspace"], "--config", state["marking_config"], "--toolkit", state["toolkit"]]
    if not marks.exists():
        command(repo, "scoring", "template", *args, "--output", marks)
    _, specification = load_marking_specification(repo, state["toolkit"], state["marking_config"])
    items = {item["rubric_item"]: item for item in specification["items"]}
    with marks.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(MARK_FIELDS):
            raise PipelineError("Marking CSV columns changed; preserve the generated template.")
        rows = list(reader)
    workspace = Path(state["workspace"])
    mapping = read_json(workspace / "submission_map.json")
    for submission in mapping["submissions"]:
        stem = submission["submission_id"]
        selected = [row for row in rows if row["submission_id"] == stem]
        if len(selected) != len(items) or {row["rubric_item"] for row in selected} != set(items):
            raise PipelineError("Marking CSV must retain one row per criterion per submission.")
        print(f"\nOpen locally: {workspace / 'RawExams' / (stem + '.pdf')}")
        print(f"Exact Markdown: {workspace / 'Answers' / (stem + '.md')}")
        if not submission["conversion"]["ready"]:
            print("Conversion is flagged. Inspect its local conversion issues before continuing.")
        gate("Have you reviewed this anonymous answer and confirmed its PDF faithfully represents the Markdown?")
        if all(row["awarded_points"].strip() and row["explanation"].strip() for row in selected):
            print(f"{stem}: saved marks preserved; final compilation revalidates them.")
            continue
        for row in selected:
            item = items[row["rubric_item"]]
            print(f"{stem} / {item['rubric_item']}: maximum {item['max_points']}; policy {item['score_mode']}.")
            def valid(value):
                if not 0 <= value <= Decimal(str(item["max_points"])):
                    return False
                if item["score_mode"] == "allowed":
                    return value in [Decimal(str(score)) for score in item["allowed_points"]]
                return item["score_mode"] != "step" or value % Decimal(str(item["score_step"])) == 0
            row["awarded_points"] = str(number("Your awarded points", valid))
            row["explanation"] = ask("Your explanation/evidence")
        review = yes("Does this submission need further human review?")
        reason = ask("Human review reason") if review else ""
        for row in selected:
            row.update(human_review_recommended=str(review).lower(), human_review_reason=reason)
        gate("Save these numeric marks for this submission?")
        save_marks(marks, rows)
    state["marks"] = str(marks)
    state["reviewed_conversions"] = True
    print("All human marks saved locally: " + str(marks))


def compile_scores(repo, state):
    if "mark" not in state["completed"]:
        raise PipelineError("Complete and save the human marks first.")
    frozen_rubric(repo, state)
    output = repo / "results" / (state["run_id"] + "-scores")
    command(repo, "scoring", "compile", "--workspace", state["workspace"], "--config", state["marking_config"],
            "--toolkit", state["toolkit"], "--marks", state["marks"], "--output-dir", output,
            "--require-complete", *(["--reviewed-conversions"] if state.get("reviewed_conversions") else []))
    print("Score CSV/XLSX and provenance: " + str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("stage", choices=("setup", "prepare", "classify", "rubric", "run", "export", "mark", "compile"))
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        session = local_path(repo, str(args.session))
        require_private(repo, [session])
        if session.exists():
            state = read_json(session)
            if state.get("schema_version") != 1 or not isinstance(state.get("completed"), list):
                raise PipelineError("Unsupported wizard session.")
            if args.stage in state["completed"]:
                print("Stage already completed; preserving its files.")
                return 0
        elif args.stage == "setup":
            state = setup(repo, session)
            write_json(session, state)
            return 0
        else:
            raise PipelineError("Start with the setup stage.")
        if args.stage != "prepare" and "document_id" in state:
            paper = Path(state["paper"])
            require_private(repo, [paper])
            if file_hash(paper) != state["document_id"]:
                raise PipelineError("The original paper changed; start a fresh session.")
        if args.stage == "prepare":
            prepare_paper(repo, state)
        elif args.stage == "classify":
            classify_paper(repo, state)
        elif args.stage == "rubric":
            rubric(repo, state)
        elif args.stage == "run":
            run_paper(repo, state)
        elif args.stage == "export":
            export_answers(repo, state)
        elif args.stage == "mark":
            mark_answers(repo, state)
        elif args.stage == "compile":
            compile_scores(repo, state)
        else:
            raise PipelineError("This workflow stage is unavailable.")
        state["completed"].append(args.stage)
        write_json(session, state)
        return 0
    except Stopped:
        print("Stopped. Completed files are preserved.")
        return 3
    except PipelineError as error:
        print(f"Operation blocked: {error}")
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Resume with the same --session path.")
        return 130
    except Exception as error:
        print(f"Operation failed ({type(error).__name__}); private contents were not logged.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
