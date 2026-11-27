"""Bounded policy search over synthetic feedback, with durable callback identities."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import re
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json

ROLES = ("solve", "direct", "check", "format")
WORKFLOWS = ("harness-v1", "harness-v1-nocheck")


def _validate_spec(spec):
    fields = {"seed_policy", "allowed_workflows", "c3", "rounds", "beam_width", "samples", "identities"}
    if (not isinstance(spec, dict) or set(spec) != fields or type(spec["c3"]) is not bool
            or type(spec["rounds"]) is not int or not 0 <= spec["rounds"] <= 3
            or type(spec["beam_width"]) is not int or not 1 <= spec["beam_width"] <= 3
            or not isinstance(spec["allowed_workflows"], list) or not spec["allowed_workflows"]
            or any(workflow not in WORKFLOWS for workflow in spec["allowed_workflows"])
            or len(set(spec["allowed_workflows"])) != len(spec["allowed_workflows"])
            or not isinstance(spec["samples"], dict) or set(spec["samples"]) != {"train", "dev", "test"}
            or not isinstance(spec["identities"], dict) or set(spec["identities"]) != {"model", "scorer", "prompts", "inputs"}
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in spec["identities"].values())):
        raise PipelineError("Invalid frozen optimizer specification.")
    ids, families, hashes = set(), set(), set()
    for roster in spec["samples"].values():
        if not isinstance(roster, list) or not roster:
            raise PipelineError("Synthetic splits need a nonempty ordered sample roster.")
        for item in roster:
            if (not isinstance(item, dict) or set(item) != {"id", "family", "sha256"}
                    or any(not isinstance(item[key], str) or not item[key] for key in item)
                    or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
                raise PipelineError("Invalid synthetic sample identity.")
        split_ids, split_families = {item["id"] for item in roster}, {item["family"] for item in roster}
        split_hashes = {item["sha256"] for item in roster}
        if len(split_ids) != len(roster) or ids & split_ids or families & split_families or hashes & split_hashes:
            raise PipelineError("Synthetic sample identity or family overlaps splits.")
        ids.update(split_ids)
        families.update(split_families)
        hashes.update(split_hashes)
    result = deepcopy(spec)
    result["seed_policy"] = validate_policy(spec["seed_policy"], spec["allowed_workflows"])
    return result


def validate_policy(value, allowed_workflows=WORKFLOWS):
    if (not isinstance(value, dict) or set(value) != {"schema_version", "workflow", "prompt_edits"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["workflow"] not in WORKFLOWS or value["workflow"] not in allowed_workflows
            or not isinstance(value["prompt_edits"], dict) or set(value["prompt_edits"]) - set(ROLES)
            or any(not isinstance(edit, str) or len(edit) > 2000 for edit in value["prompt_edits"].values())):
        raise PipelineError("Invalid bounded harness policy.")
    return {"schema_version": 1, "workflow": value["workflow"],
            "prompt_edits": {role: value["prompt_edits"].get(role, "") for role in ROLES}}


def _write(repo, path, value):
    require_private(repo, [path])
    write_json(path, {**value, "sha256": fingerprint(value)})


def _read(repo, path):
    require_private(repo, [path])
    value = read_json(path)
    expected = value.pop("sha256", None)
    if fingerprint(value) != expected:
        raise PipelineError("Optimizer archive integrity check failed.")
    return value


@contextmanager
def _locked(repo, run_id):
    _identifier(run_id)
    directory = Path(repo).resolve() / "results/optimizers" / run_id
    require_private(Path(repo).resolve(), [directory])
    directory.mkdir(parents=True, exist_ok=True)
    require_private(Path(repo).resolve(), [directory / ".lock"])
    with (directory / ".lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("This optimizer is already running.") from None
        yield directory


async def _evaluate(repo, directory, spec_hash, policy, roster, split, evaluate):
    identity = fingerprint([spec_hash, policy, split, roster])
    path = directory / "evaluations" / (identity + ".json")
    if path.exists():
        saved = _read(repo, path)
        if saved["identity"] != identity:
            raise PipelineError("Evaluation cache identity changed.")
        if saved["status"] == "complete":
            _validate_result(saved["result"], roster)
            return saved
        if saved["status"] == "failed":
            token = getattr(getattr(evaluate, '__self__', None), 'recovery_token', None)
            if token is None:
                return saved
            from .optimizer_course_recovery import reenter_failed_evaluation
            if not reenter_failed_evaluation(repo,path,identity,saved,token):
                return saved
            _write(repo, path, {"identity": identity, "status": "started"})
    else:
        _write(repo, path, {"identity": identity, "status": "started"})
    try:
        value = await evaluate(deepcopy(policy), deepcopy(roster), split, identity)
        _validate_result(value, roster)
        saved = {"identity": identity, "status": "complete", "result": value,
                 "score": sum(row["score"] / row["maximum"] for row in value["samples"]) / len(roster),
                 "coverage": sum(row["status"] == "success" for row in value["samples"])}
    except Exception as error:
        saved = {"identity": identity, "status": "failed", "error_category": type(error).__name__}
    _write(repo, path, saved)
    return saved


def _finite(value):
    return type(value) in {int, float} and math.isfinite(value)


def _validate_result(value, roster):
    json.dumps(value, allow_nan=False)
    if (not isinstance(value, dict) or set(value) != {"samples"} or not isinstance(value["samples"], list)
            or len(value["samples"]) != len(roster)):
        raise PipelineError("Evaluation must retain the complete ordered synthetic roster.")
    fields = {"id", "status", "score", "maximum", "trace", "usage", "elapsed_seconds"}
    for expected, row in zip(roster, value["samples"]):
        if (not isinstance(row, dict) or set(row) != fields or row["id"] != expected["id"]
                or row["status"] not in {"success", "failed"}
                or not _finite(row["score"]) or not _finite(row["maximum"])
                or not 0 <= row["score"] <= row["maximum"] or row["maximum"] <= 0
                or row["status"] == "failed" and row["score"] != 0
                or not _finite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0
                or not isinstance(row["trace"], (dict, list)) or not isinstance(row["usage"], dict)
                or any(not isinstance(key, str) or (count is not None and (not _finite(count) or count < 0))
                       for key, count in row["usage"].items())):
            raise PipelineError("Invalid synthetic evaluation outcome.")


async def _propose(repo, directory, spec_hash, round_number, parent, stage, history, propose):
    identity = fingerprint([spec_hash, round_number, parent, stage, history])
    path = directory / "proposals" / (identity + ".json")
    if path.exists():
        saved = _read(repo, path)
        if saved["identity"] != identity:
            raise PipelineError("Proposal cache identity changed.")
        if saved["status"] == "complete":
            return saved["result"]
        if saved["status"] == "failed":
            raise PipelineError("The reserved proposal failed; its attempt allowance is preserved.")
    else:
        _write(repo, path, {"identity": identity, "status": "started"})
    try:
        result = await propose(stage, deepcopy(parent), deepcopy(history), identity)
        json.dumps(result, allow_nan=False)
    except Exception as error:
        _write(repo, path, {"identity": identity, "status": "failed", "error_category": type(error).__name__})
        raise PipelineError("Proposal callback failed.") from None
    _write(repo, path, {"identity": identity, "status": "complete", "result": result})
    return result


async def _complete_candidate(repo, directory, archive, spec, candidate, evaluate):
    for split in ("train", "dev"):
        candidate["evaluations"][split] = await _evaluate(repo, directory, archive["spec_sha256"], candidate["policy"],
            spec["samples"][split], split, evaluate)
        _write(repo, directory / "archive.json", archive)
        if candidate["evaluations"][split]["status"] == "failed":
            candidate["status"] = "failed"
            _write(repo, directory / "archive.json", archive)
            return
    candidate["status"] = "complete"
    _write(repo, directory / "archive.json", archive)


def _reserve_candidate(archive, policy, **lineage):
    archive["candidates"].append({"policy": policy, "policy_sha256": fingerprint(policy),
                                  "status": "started", "evaluations": {}, **lineage})
    return len(archive["candidates"]) - 1


def _history(archive):
    rows = []
    for candidate in archive["candidates"]:
        row = {"status": candidate["status"]}
        if "policy" in candidate:
            row["policy"] = candidate["policy"]
        training = candidate.get("evaluations", {}).get("train")
        if training:
            row["train"] = training.get("result", {"status": training["status"], "error_category": training.get("error_category", "")})
        if candidate["status"] == "complete":
            row["dev_score"] = candidate["evaluations"]["dev"]["score"]
        else:
            row["error_category"] = candidate.get("error_category", "evaluation_failed")
        rows.append(row)
    return {"candidates": rows}


def _rank(candidate, index):
    development = candidate["evaluations"]["dev"]
    usage = [row["usage"] for split in candidate["evaluations"].values() for row in split["result"]["samples"]]
    attempts = [row.get("attempts", row.get("requests")) for row in usage]
    tokens = [row.get(key) for row in usage for key in ("prompt_tokens", "completion_tokens")]
    return (-development["score"], -development["coverage"],
            sum(attempts) if all(value is not None for value in attempts) else math.inf,
            sum(tokens) if all(value is not None for value in tokens) else math.inf, index)


def _check_archive(repo, directory, config, archive):
    if archive["spec_sha256"] != fingerprint(config) or config["code_sha256"] != file_hash(Path(__file__)):
        raise PipelineError("Optimizer archive specification changed.")
    for candidate in archive["candidates"]:
        if candidate["status"] == "invalid":
            continue
        policy = validate_policy(candidate["policy"], config["spec"]["allowed_workflows"])
        if fingerprint(policy) != candidate["policy_sha256"]:
            raise PipelineError("Archived policy identity changed.")
        for split, saved in candidate["evaluations"].items():
            if split not in {"train", "dev"}:
                raise PipelineError("Held-out results cannot enter the search archive.")
            roster = config["spec"]["samples"][split]
            identity = fingerprint([archive["spec_sha256"], policy, split, roster])
            if saved["identity"] != identity or _read(repo, directory / "evaluations" / (identity + ".json")) != saved:
                raise PipelineError("Archived evaluation identity changed.")
            if saved["status"] == "complete":
                _validate_result(saved["result"], roster)
                score = sum(row["score"] / row["maximum"] for row in saved["result"]["samples"]) / len(roster)
                coverage = sum(row["status"] == "success" for row in saved["result"]["samples"])
                if saved["score"] != score or saved["coverage"] != coverage:
                    raise PipelineError("Archived evaluation totals changed.")


async def search(repo, run_id, spec, propose, evaluate, *, resume=False):
    """Search synthetic train/dev only; callbacks must resume their reserved identity."""
    spec = _validate_spec(spec)
    repo = Path(repo).resolve()
    with _locked(repo, run_id) as directory:
        config = {"spec": spec, "code_sha256": file_hash(Path(__file__))}
        config_path = directory / "config.json"
        if config_path.exists():
            if not resume or _read(repo, config_path) != config:
                raise PipelineError("Resume requires the identical optimizer specification and code.")
        elif resume:
            raise PipelineError("There is no optimizer to resume.")
        else:
            _write(repo, config_path, config)
        if (directory / "winner.json").exists():
            raise PipelineError("The optimizer winner is frozen; further search is forbidden.")
        policy = validate_policy(spec["seed_policy"], spec["allowed_workflows"])
        spec_hash = fingerprint(config)
        archive_path = directory / "archive.json"
        archive = (_read(repo, archive_path) if archive_path.exists() else
                   {"spec_sha256": spec_hash, "candidates": [], "rounds": [], "status": "started", "beam": [0]})
        _check_archive(repo, directory, config, archive)
        if not archive["candidates"]:
            _reserve_candidate(archive, policy)
            _write(repo, archive_path, archive)
        for candidate in archive["candidates"]:
            if candidate["status"] == "started":
                await _complete_candidate(repo, directory, archive, spec, candidate, evaluate)
        if archive["candidates"][0]["status"] != "complete":
            archive["status"] = "failed"
            _write(repo, archive_path, archive)
            raise PipelineError("The seed has no valid complete evaluation; no winner can be frozen.")
        for number in range(spec["rounds"]):
            if len(archive["rounds"]) <= number:
                archive["rounds"].append({"number": number, "children": {}, "status": "started",
                                          "history": _history(archive), "parents": list(archive["beam"])})
                _write(repo, archive_path, archive)
            round_state = archive["rounds"][number]
            if round_state["status"] == "complete":
                continue
            history = round_state["history"]
            for operator in ("workflow", "prompt"):
                if operator in round_state["children"]:
                    continue
                parent_index = round_state["parents"][0 if operator == "workflow" else -1]
                parent = archive["candidates"][parent_index]["policy"]
                stages = ("workflow",) if operator == "workflow" else ("gradient", "edit", "paraphrase")
                feedback = deepcopy(history)
                try:
                    for stage in stages:
                        proposed = await _propose(repo, directory, spec_hash, number, parent, stage, feedback, propose)
                        expected = {"feedback"} if stage == "gradient" else {"policy", "feedback"}
                        if (not isinstance(proposed, dict) or set(proposed) != expected
                                or not isinstance(proposed["feedback"], str) or len(proposed["feedback"]) > 12000):
                            raise PipelineError("Invalid bounded proposal response.")
                        if stage != "gradient":
                            edited = validate_policy(proposed["policy"], spec["allowed_workflows"])
                            if ((stage == "workflow" and edited["prompt_edits"] != parent["prompt_edits"])
                                    or (stage != "workflow" and edited["workflow"] != parent["workflow"])):
                                raise PipelineError("Proposal changed fields outside its allowed operator.")
                            parent = edited
                        feedback["feedback"] = proposed["feedback"]
                except PipelineError as error:
                    index = len(archive["candidates"])
                    archive["candidates"].append({"status": "invalid", "round": number, "operator": operator,
                                                  "parent": parent_index, "error_category": type(error).__name__})
                    round_state["children"][operator] = index
                    _write(repo, archive_path, archive)
                    continue
                index = _reserve_candidate(archive, parent, round=number, operator=operator, parent=parent_index)
                round_state["children"][operator] = index
                _write(repo, archive_path, archive)
                await _complete_candidate(repo, directory, archive, spec, archive["candidates"][index], evaluate)
            ranked = sorted((index for index, candidate in enumerate(archive["candidates"]) if candidate["status"] == "complete"),
                            key=lambda index: _rank(archive["candidates"][index], index))
            archive["beam"] = ranked[:spec["beam_width"]]
            round_state.update(status="complete", beam=list(archive["beam"]))
            _write(repo, archive_path, archive)
        archive.update(status="complete", winner=archive["beam"][0])
        _write(repo, directory / "archive.json", archive)
        return directory


def export_winner(repo, run_id):
    """Freeze the selected policy before held-out evaluation; export is idempotent."""
    repo = Path(repo).resolve()
    with _locked(repo, run_id) as directory:
        path = directory / "winner.json"
        archive = _read(repo, directory / "archive.json")
        config = _read(repo, directory / "config.json")
        _check_archive(repo, directory, config, archive)
        if archive["status"] != "complete":
            raise PipelineError("Finish the search archive before freezing its winner.")
        candidate = archive["candidates"][archive["winner"]]
        if candidate["status"] != "complete" or set(candidate["evaluations"]) != {"train", "dev"}:
            raise PipelineError("No complete candidate is available to freeze.")
        frozen = {"schema_version": 1, "policy": candidate["policy"], "policy_sha256": candidate["policy_sha256"],
                  "c3": config["spec"]["c3"], "identities": config["spec"]["identities"], "optimizer_run_id": run_id,
                  "spec_sha256": archive["spec_sha256"], "archive_sha256": file_hash(directory / "archive.json")}
        if path.exists():
            if _read(repo, path) != frozen:
                raise PipelineError("The frozen optimizer winner or archive changed.")
            return frozen
        _write(repo, path, frozen)
        return frozen


async def finalize(repo, run_id, evaluate, *, resume=False):
    """Access the untouched synthetic test once, resuming only the same reservation."""
    repo = Path(repo).resolve()
    frozen = export_winner(repo, run_id)
    with _locked(repo, run_id) as directory:
        config = _read(repo, directory / "config.json")
        marker = directory / "finalization.json"
        identity = fingerprint([frozen["spec_sha256"], frozen["policy"], "test", config["spec"]["samples"]["test"]])
        if marker.exists():
            previous = _read(repo, marker)
            if not resume or previous["identity"] != identity or previous["winner_sha256"] != fingerprint(frozen):
                raise PipelineError("Test access is already reserved; only the same finalization may resume.")
        elif resume:
            raise PipelineError("There is no finalization to resume.")
        else:
            _write(repo, marker, {"identity": identity, "winner_sha256": fingerprint(frozen), "status": "started"})
        result = await _evaluate(repo, directory, frozen["spec_sha256"], frozen["policy"],
                                 config["spec"]["samples"]["test"], "test", evaluate)
        _write(repo, marker, {"identity": identity, "winner_sha256": fingerprint(frozen), "status": result["status"], "evaluation": result})
        return result
