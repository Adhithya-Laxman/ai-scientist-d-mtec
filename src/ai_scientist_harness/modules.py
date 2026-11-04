"""Explicit module registry. Plans contain IDs/configuration, never import paths."""

import re
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json

from .course_rag import CourseRAG, _private_path
from .hybrid_rag import HybridCourseRAG

REGISTRY = {module.id: module for module in (CourseRAG, HybridCourseRAG)}


def register(module_id, factory):
    """Register a teammate's module factory(repo, config) before loading a plan."""
    if (not isinstance(module_id, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,79}", module_id)
            or module_id in REGISTRY or not callable(factory)):
        raise PipelineError("Module IDs must be unique lowercase identifiers with callable factories.")
    REGISTRY[module_id] = factory


def load_modules(repo, path):
    if path is None:
        return []
    try:
        value = read_json(_private_path(Path(repo).resolve(), path, "data/rag"))
    except PipelineError:
        raise
    except (OSError, ValueError):
        raise PipelineError("The private module plan is invalid or unreadable.") from None
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("modules"), list):
        raise PipelineError("A module plan requires schema_version=1 and a modules list.")
    modules, seen = [], set()
    for item in value["modules"]:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or item["id"] not in REGISTRY or item["id"] in seen
                or set(item) != {"id", "config"} or not isinstance(item["config"], dict)):
            raise PipelineError("Module plans require distinct registered IDs and configuration objects.")
        seen.add(item["id"])
        try:
            module = REGISTRY[item["id"]](repo, item["config"])
            if module.id != item["id"] or module.descriptor.get("id") != module.id or not callable(module.apply):
                raise PipelineError("A registered module does not implement the context-module interface.")
            fingerprint(module.descriptor)
            modules.append(module)
        except PipelineError:
            raise
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            raise PipelineError("A registered module could not load its configuration or index.") from None
    return modules
