"""Finite course coaching and held-out workflow selection; callbacks own execution."""
from copy import deepcopy
import json
import re
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, file_hash
from .optimizer import _validate_result, _locked, _read, _write, _evaluate, _propose

WEIGHTS = {"easy": 2, "medium": 2.5, "hard": 3}
CASES_PER_DIFFICULTY = 2
CASES_PER_SPLIT = len(WEIGHTS) * CASES_PER_DIFFICULTY
COURSE_CASES = 2 * CASES_PER_SPLIT
MODEL_COUNT = 6
EVALUATION_SLOTS = MODEL_COUNT * CASES_PER_SPLIT
WEIGHTED_MAXIMUM = CASES_PER_DIFFICULTY * sum(WEIGHTS.values())
ROLES = ("solve", "direct", "check", "format")
CONDITIONS = ("none", "calc", "web", "rag", "calc+web", "calc+rag", "web+rag", "calc+web+rag")


def conditions(has_context, allow_review=True):
    if type(has_context) is not bool or type(allow_review) is not bool:
        raise PipelineError("Context eligibility must be frozen.")
    eligible, skipped = [], []
    for name in CONDITIONS:
        tools = name.split("+")
        condition = {"id": name, "calculator": "calc" in tools,
                     "web": "web" in tools, "rag": "rag" in tools}
        for review in ((False, True) if allow_review else (False,)):
            policy = {"schema_version": 2, "condition": condition.copy(), "review": review,
                      "prompt_edits": dict.fromkeys(ROLES, "")}
            if condition["rag"] and not has_context:
                skipped.append({"policy": policy, "reason": "not_applicable_no_context"})
            else:
                eligible.append(policy)
    return eligible, skipped


def roster(models, samples):
    return [{"id": fingerprint([model, case["id"]])[:24], "model": model,
             "case_id": case["id"], "difficulty": case["difficulty"], "sha256": case["sha256"]}
            for model in models for case in samples]


def summarize(value, slots, models):
    _validate_result(value, slots)
    if (len(models) != MODEL_COUNT or len(set(models)) != MODEL_COUNT or len(slots) != EVALUATION_SLOTS
            or len({slot["id"] for slot in slots}) != EVALUATION_SLOTS
            or len({(slot["model"], slot["case_id"]) for slot in slots}) != EVALUATION_SLOTS
            or any(slot["model"] not in models or slot["id"] != fingerprint([slot["model"], slot["case_id"]])[:24]
                   for slot in slots)):
        raise PipelineError("Course evaluation requires exactly six by six unique outcomes.")
    totals = dict.fromkeys(models, 0.0)
    for model in models:
        group = [slot for slot in slots if slot["model"] == model]
        if (len(group) != CASES_PER_SPLIT or any(sum(slot["difficulty"] == level for slot in group) != CASES_PER_DIFFICULTY
                                   for level in WEIGHTS)):
            raise PipelineError("Each model requires the same balanced six-case roster.")
        if {slot["case_id"] for slot in group} != {slot["case_id"] for slot in slots[:CASES_PER_SPLIT]}:
            raise PipelineError("All models require the identical case roster.")
    costs = []
    violations = set()
    for slot, row in zip(slots, value["samples"]):
        totals[slot["model"]] += WEIGHTS[slot["difficulty"]] * row["score"] / row["maximum"]
        count = row["usage"].get("requests")
        if count is not None and type(count) is not int:
            raise PipelineError("Model request counts must be integers or unknown.")
        costs.append(count)
        markers = row["trace"].get("violations", []) if isinstance(row["trace"], dict) else []
        if not isinstance(markers, list) or any(code not in {"resource_limit", "answer_leakage"} for code in markers):
            raise PipelineError("Invalid candidate disqualification markers.")
        violations.update(markers)
    return {"score": sum(totals.values()) / (MODEL_COUNT * WEIGHTED_MAXIMUM) * 100,
            "model_scores": {model: points / WEIGHTED_MAXIMUM * 100 for model, points in totals.items()},
            "weighted_maximum_per_model": WEIGHTED_MAXIMUM,
            "failures": sum(row["status"] == "failed" for row in value["samples"]),
            "disqualified": bool(violations), "violations": sorted(violations),
            "requests": sum(costs) if all(cost is not None for cost in costs) else None}


def validate_policy(value):
    if (not isinstance(value, dict) or set(value) != {"schema_version", "condition", "review", "prompt_edits"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 2
            or type(value["review"]) is not bool or not isinstance(value["prompt_edits"], dict)
            or set(value["prompt_edits"]) - set(ROLES)
            or any(not isinstance(text, str) or len(text) > 2000 for text in value["prompt_edits"].values())
            or value["condition"] not in [item["condition"] for item in conditions(True)[0]]
            or any(type(value["condition"][key]) is not bool for key in ("calculator", "web", "rag"))):
        raise PipelineError("Invalid course policy.")
    return {**deepcopy(value), "prompt_edits": {role: value["prompt_edits"].get(role, "") for role in ROLES}}


def validate_spec(value):
    fields = {"schema_version", "course_id", "models", "samples", "has_context", "c3", "resources", "identities", "initial_prompt_edits"}
    if (not isinstance(value, dict) or set(value) - {"allow_review"} != fields
            or type(value.get("allow_review", True)) is not bool or type(value["schema_version"]) is not int
            or value["schema_version"] != 2 or not isinstance(value["course_id"], str) or not value["course_id"]
            or not isinstance(value["models"], list) or len(value["models"]) != MODEL_COUNT
            or any(not isinstance(model, str) or not model for model in value["models"])
            or len(set(value["models"])) != MODEL_COUNT or type(value["c3"]) is not bool
            or not isinstance(value["resources"], dict) or not isinstance(value["identities"], dict)
            or not value["identities"] or any(not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{64}", pin)
                                             for pin in value["identities"].values())
            or not isinstance(value["samples"], dict) or set(value["samples"]) != {"coaching", "selection"}):
        raise PipelineError("Invalid frozen course specification.")
    policies, _ = conditions(value["has_context"])
    validate_policy({**policies[0], "prompt_edits": value["initial_prompt_edits"]})
    result = deepcopy(value)
    result["initial_prompt_edits"] = {role: value["initial_prompt_edits"].get(role, "") for role in ROLES}
    seen = [set(), set(), set()]
    for split, samples in result["samples"].items():
        if not isinstance(samples, list) or len(samples) != CASES_PER_SPLIT:
            raise PipelineError("Course splits require six balanced cases.")
        for case in samples:
            if (not isinstance(case, dict) or set(case) - {"id", "family", "sha256", "difficulty", "context"}
                    or not {"id", "family", "sha256", "difficulty"} <= set(case)
                    or any(not isinstance(case[key], str) or not case[key] for key in ("id", "family", "sha256"))
                    or not re.fullmatch(r"[a-f0-9]{64}", case["sha256"]) or case["difficulty"] not in WEIGHTS):
                raise PipelineError("Invalid frozen course case.")
            case.setdefault("context", {})
        for index, key in enumerate(("id", "family", "sha256")):
            current = {case[key] for case in samples}
            if seen[index] & current or key != "family" and len(current) != CASES_PER_SPLIT:
                raise PipelineError("Course sample identities or families overlap.")
            seen[index].update(current)
        if any(sum(case["difficulty"] == level for case in samples) != CASES_PER_DIFFICULTY for level in WEIGHTS):
            raise PipelineError("Each course split requires two cases per difficulty.")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError):
        raise PipelineError("Course specification must be finite JSON.") from None
    return result


def _history(archive, spec, current):
    candidates = []
    for row in archive["candidates"][:current["index"] + 1]:
        if "initial_evaluation" not in row:
            continue
        before_proposal = row["index"] == current["index"]
        coaching = deepcopy(row["initial_evaluation"]["result"])
        edited_evaluation = None if before_proposal else deepcopy(row.get("edited_evaluation"))
        for evaluation in [coaching, edited_evaluation["result"] if edited_evaluation else None]:
            if evaluation:
                for outcome in evaluation["samples"]:
                    if isinstance(outcome["trace"], dict) and outcome["trace"].get("violations"):
                        outcome["trace"] = {"violations": outcome["trace"]["violations"]}
        candidates.append({"index": row["index"], "parent": row["parent"], "operator": row["operator"],
            "initial_policy": deepcopy(row["initial_policy"]),
            "policy": deepcopy(row["initial_policy"] if before_proposal else row["policy"]),
            "coaching": coaching,
            "summary": deepcopy(row["initial_evaluation"]["summary"] if before_proposal else row["summary"]),
            "accepted": False if before_proposal else row["accepted"],
            "regressions": [] if before_proposal else deepcopy(row["regressions"]),
            "edited_evaluation": edited_evaluation})
    return {"initial_policy": deepcopy(current["initial_policy"]), "current_policy": deepcopy(current["initial_policy"]),
            "coaching_cases": deepcopy(spec["samples"]["coaching"]),
            "coaching_roster": roster(spec["models"], spec["samples"]["coaching"]),
            "candidates": candidates,
            "proposal_steps": [deepcopy(step) for step in archive["proposal_steps"]
                               if step["candidate_index"] < current["index"]]}


async def _pass(repo, directory, spec, spec_hash, policy, split, evaluate):
    slots = roster(spec["models"], spec["samples"][split])
    saved = await _evaluate(repo, directory, spec_hash, policy, slots, split, evaluate)
    if saved["status"] != "complete":
        raise PipelineError("Course evaluation failed; its reserved attempt identity is retained.")
    return {"identity": saved["identity"], "result": saved["result"],
            "summary": summarize(saved["result"], slots, spec["models"])}


def _edited(proposed, parent):
    if (not isinstance(proposed, dict) or set(proposed) != {"policy", "feedback"}
            or not isinstance(proposed["feedback"], str)):
        raise PipelineError("Invalid consolidated proposal.")
    edited = validate_policy(proposed["policy"])
    if edited["condition"] != parent["condition"] or edited["review"] != parent["review"]:
        raise PipelineError("Consolidation may edit instructions only.")
    return edited


def _step(saved, index, parent):
    proposed = saved.get("result")
    edited, status = None, "rejected"
    if saved["status"] == "complete":
        try:
            edited, status = _edited(proposed, parent), "proposed"
        except PipelineError:
            pass
    raw_policy = proposed.get("policy") if isinstance(proposed, dict) else None
    return {"candidate_index": index, "stage": "consolidate", "status": status,
            "feedback": proposed.get("feedback") if isinstance(proposed, dict) else None,
            "input_policy_sha256": fingerprint(parent),
            "output_policy_sha256": fingerprint(edited if edited is not None else raw_policy),
            "proposal_identity": saved["identity"], "error_category": saved.get("error_category")}


def _check(repo, directory, config, archive):
    if (config.get("code_sha256") != file_hash(Path(__file__))
            or archive.get("spec_sha256") != fingerprint(config["spec"])):
        raise PipelineError("Frozen course source/specification changed.")
    spec = config["spec"]
    policies, skipped = conditions(spec["has_context"], spec.get("allow_review", True))
    if len(archive["candidates"]) != len(policies) or archive["skipped"] != skipped:
        raise PipelineError("Frozen workflow roster changed.")
    steps = []
    for index, row in enumerate(archive["candidates"]):
        expected_initial = {**policies[index], "prompt_edits": spec["initial_prompt_edits"]}
        if (row["index"] != index or row["initial_policy"] != expected_initial or row["parent"] is not None
                or row["operator"] != "consolidate"
                or row["policy_sha256"] != fingerprint(validate_policy(row["policy"]))):
            raise PipelineError("Course candidate lineage changed.")
        for field, split in (("initial_evaluation", "coaching"), ("edited_evaluation", "coaching"), ("selection", "selection")):
            if field not in row:
                continue
            recorded = row[field]
            policy = row["initial_policy"] if field == "initial_evaluation" else row["edited_policy"] if field == "edited_evaluation" else row["policy"]
            slots = roster(spec["models"], spec["samples"][split])
            expected = fingerprint([archive["spec_sha256"], policy, split, slots])
            saved = _read(repo, directory / "evaluations" / (expected + ".json"))
            if (recorded["identity"] != expected or saved.get("identity") != expected or saved.get("status") != "complete"
                    or recorded["result"] != saved["result"]
                    or recorded["summary"] != summarize(saved["result"], slots, spec["models"])):
                raise PipelineError("Course evaluation archive changed.")
        if "history" in row and row["history"] != _history(archive, spec, row):
            raise PipelineError("Frozen proposal context changed.")
        if "proposal" in row:
            identity = fingerprint([archive["spec_sha256"], index, row["initial_policy"], "consolidate", row["history"]])
            saved = _read(repo, directory / "proposals" / (identity + ".json"))
            if saved.get("identity") != identity or saved.get("status") not in {"complete", "failed"}:
                raise PipelineError("Proposal cache identity changed.")
            step = _step(saved, index, expected_initial)
            if row["proposal"] != saved.get("result", {"error_category": saved.get("error_category")}):
                raise PipelineError("Proposal output lineage changed.")
            if (step["status"] == "proposed") != ("edited_policy" in row):
                raise PipelineError("Proposal acceptance lineage changed.")
            if "edited_policy" in row and _edited(saved["result"], expected_initial) != row["edited_policy"]:
                raise PipelineError("Proposal output policy changed.")
            steps.append(step)
        if "initial_evaluation" in row:
            if row["coaching"] != row["initial_evaluation"]["result"]:
                raise PipelineError("Coaching scorecard changed.")
            revised = row.get("edited_evaluation")
            accepted = (revised is not None and not revised["summary"]["disqualified"]
                        and revised["summary"]["score"] > row["initial_evaluation"]["summary"]["score"])
            if row["status"] in {"complete", "disqualified"} and (row["accepted"] != accepted
                    or row["policy"] != (row["edited_policy"] if accepted else expected_initial)
                    or row["summary"] != (revised if accepted else row["initial_evaluation"])["summary"]):
                raise PipelineError("Coaching acceptance changed.")
            regressions = [] if revised is None else [old["id"] for old, new in zip(row["coaching"]["samples"], revised["result"]["samples"])
                if new["score"] / new["maximum"] < old["score"] / old["maximum"]]
            if row["status"] in {"complete", "disqualified"} and row["regressions"] != regressions:
                raise PipelineError("Recorded coaching regressions changed.")
            if row["status"] == "disqualified" and not (row["initial_evaluation"]["summary"]["disqualified"]
                    or row.get("selection", {}).get("summary", {}).get("disqualified", False)):
                raise PipelineError("Candidate disqualification changed.")
    if steps != archive["proposal_steps"]:
        raise PipelineError("Consolidated feedback lineage changed.")
    if "selection_policies" in archive:
        if archive["selection_policies"] != [row["policy_sha256"] for row in archive["candidates"]]:
            raise PipelineError("Frozen selection policies changed.")
        if any(row["status"] not in {"complete", "disqualified"} for row in archive["candidates"]):
            raise PipelineError("Selection started before coaching completed.")
    if archive["status"] == "complete" and ("selection_policies" not in archive
            or any("selection" not in row and not row["initial_evaluation"]["summary"]["disqualified"] for row in archive["candidates"])):
        raise PipelineError("Course completion is missing selection outcomes.")


async def search_course(repo, run_id, spec, propose, evaluate, *, resume=False):
    spec = validate_spec(spec)
    config = {"spec": spec, "code_sha256": file_hash(Path(__file__))}
    with _locked(repo, run_id) as directory:
        path = directory / "config.json"
        if path.exists():
            if not resume or _read(repo, path) != config:
                raise PipelineError("Course resume requires the unchanged configuration.")
            archive = _read(repo, directory / "archive.json")
            _check(repo, directory, config, archive)
        else:
            if resume:
                raise PipelineError("Course resume requires an existing run.")
            _write(repo, path, config)
            policies, skipped = conditions(spec["has_context"], spec.get("allow_review", True))
            archive = {"schema_version": 2, "status": "coaching", "spec_sha256": fingerprint(spec),
                       "candidates": [], "proposal_steps": [], "skipped": skipped}
            for index, policy in enumerate(policies):
                policy["prompt_edits"] = deepcopy(spec["initial_prompt_edits"])
                archive["candidates"].append({"index": index, "parent": None, "operator": "consolidate",
                    "initial_policy": deepcopy(policy), "policy": policy, "policy_sha256": fingerprint(policy),
                    "status": "pending", "accepted": False, "regressions": []})
            _write(repo, directory / "archive.json", archive)
        if archive["status"] == "complete":
            return directory
        for row in archive["candidates"]:
            if row["status"] in {"complete", "disqualified"}:
                continue
            if "initial_evaluation" not in row:
                row["initial_evaluation"] = await _pass(repo, directory, spec, archive["spec_sha256"], row["policy"], "coaching", evaluate)
                row["coaching"] = deepcopy(row["initial_evaluation"]["result"])
                row["summary"] = row["initial_evaluation"]["summary"]
                _write(repo, directory / "archive.json", archive)
            if row["initial_evaluation"]["summary"]["disqualified"]:
                row["status"] = "disqualified"
                _write(repo, directory / "archive.json", archive)
                continue
            if "history" not in row:
                row["history"] = _history(archive, spec, row)
                _write(repo, directory / "archive.json", archive)
            if "proposal" not in row:
                try:
                    proposed = await _propose(repo, directory, archive["spec_sha256"], row["index"], row["initial_policy"], "consolidate", row["history"], propose)
                    row["edited_policy"] = _edited(proposed, row["initial_policy"])
                except PipelineError:
                    pass
                identity = fingerprint([archive["spec_sha256"], row["index"], row["initial_policy"], "consolidate", row["history"]])
                saved = _read(repo, directory / "proposals" / (identity + ".json"))
                row["proposal"] = saved.get("result", {"error_category": saved.get("error_category")})
                archive["proposal_steps"].append(_step(saved, row["index"], row["initial_policy"]))
                _write(repo, directory / "archive.json", archive)
            if "edited_policy" in row:
                if "edited_evaluation" not in row:
                    row["edited_evaluation"] = await _pass(repo, directory, spec, archive["spec_sha256"], row["edited_policy"], "coaching", evaluate)
                    _write(repo, directory / "archive.json", archive)
                revised = row["edited_evaluation"]
                row["regressions"] = [old["id"] for old, new in zip(row["coaching"]["samples"], revised["result"]["samples"])
                                      if new["score"] / new["maximum"] < old["score"] / old["maximum"]]
                if not revised["summary"]["disqualified"] and revised["summary"]["score"] > row["summary"]["score"]:
                    row.update(policy=deepcopy(row["edited_policy"]), accepted=True, summary=revised["summary"])
                    row["policy_sha256"] = fingerprint(row["policy"])
            row["status"] = "complete"
            _write(repo, directory / "archive.json", archive)
        if "selection_policies" not in archive:
            archive["selection_policies"] = [row["policy_sha256"] for row in archive["candidates"]]
            archive["status"] = "selection"
            _write(repo, directory / "archive.json", archive)
        for row in archive["candidates"]:
            if row["status"] == "disqualified":
                continue
            if "selection" not in row:
                row["selection"] = await _pass(repo, directory, spec, archive["spec_sha256"], row["policy"], "selection", evaluate)
                if row["selection"]["summary"]["disqualified"]:
                    row["status"] = "disqualified"
                _write(repo, directory / "archive.json", archive)
        archive["status"] = "complete"
        _write(repo, directory / "archive.json", archive)
        return directory


def _rank(row):
    score = row["selection"]
    policy = row["policy"]
    return (-score["score"], score["failures"], score["requests"] if score["requests"] is not None else float("inf"),
            -sum([policy["review"], *[policy["condition"][key] for key in ("calculator", "web", "rag")]]),
            policy["condition"]["id"], row["index"])


def export_shortlist(repo, run_id, *, has_context=None):
    with _locked(repo, run_id) as directory:
        config = _read(repo, directory / "config.json")
        archive = _read(repo, directory / "archive.json")
        _check(repo, directory, config, archive)
        if archive["status"] != "complete":
            raise PipelineError("Course selection is incomplete.")
        rows = [{"index": row["index"], "policy": row["policy"], "policy_sha256": row["policy_sha256"],
                 "selection": row["selection"]["summary"], "accepted_edit": row["accepted"]}
                for row in archive["candidates"] if row["status"] != "disqualified"]
        ranking = []
        for row in sorted(rows, key=_rank):
            if row["policy"]["condition"]["id"] not in {item["policy"]["condition"]["id"] for item in ranking}:
                ranking.append(row)
        frozen = {"schema_version": 2, "optimizer_run_id": run_id, "course_id": config["spec"]["course_id"],
                  "spec_sha256": archive["spec_sha256"], "archive_sha256": file_hash(directory / "archive.json"),
                  "c3": config["spec"]["c3"], "ranking": ranking}
        frozen["selection_sha256"] = fingerprint(frozen)
        path = directory / "shortlist.json"
        if path.exists() and _read(repo, path) != frozen:
            raise PipelineError("Frozen shortlist changed.")
        if not path.exists():
            _write(repo, path, frozen)
        eligibility = config["spec"]["has_context"] if has_context is None else has_context
        if type(eligibility) is not bool or eligibility and not config["spec"]["has_context"]:
            raise PipelineError("Shortlist cannot expand frozen context eligibility.")
        shortlist = [row for row in ranking if eligibility or not row["policy"]["condition"]["rag"]][:3]
        if len(shortlist) < 3:
            raise PipelineError("Fewer than three eligible distinct tool subsets remain.")
        return {**deepcopy(frozen), "has_context": eligibility, "shortlist": shortlist}
