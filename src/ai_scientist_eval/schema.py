"""Shared record formats for the hybrid harness (track 3 draft, 23 Nov 2026).

Policy  = one harness version.
Attempt = one question x model x policy x seed.
Attempts are stored as JSON Lines, one attempt per line. Answer text is never
stored here, only a path to the private answer file (answer_ref).
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path

SPLITS = ("search", "validation", "test")
STATUSES = ("answered", "failed", "skipped")
FAILURE_REASONS = ("unreachable", "server_error", "timeout", "rejected_format", "incomplete", "budget_exceeded", "unknown")
STAGES = ("prep", "draft", "check", "review", "retry")


class FormatError(ValueError):
    """A record does not follow the shared format."""


@dataclass(frozen=True)
class Policy:
    code_version: str
    context: str
    prompt_ids: tuple = ()
    tools: tuple = ()
    review_passes: int = 0
    budget: dict = field(default_factory=dict)
    name: str = ""

    @property
    def policy_id(self):
        """Hash of everything that defines the policy (the name is only a label)."""
        body = {k: v for k, v in asdict(self).items() if k != "name"}
        body["prompt_ids"], body["tools"] = list(self.prompt_ids), sorted(self.tools)
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self):
        return {"policy_id": self.policy_id, **asdict(self), "prompt_ids": list(self.prompt_ids), "tools": list(self.tools)}


USAGE_FIELDS = ("requests", "input_tokens", "output_tokens", "seconds")


@dataclass
class StageUsage:
    """Usage of one stage. None means the run did not record that number (unknown), not 0."""
    stage: str
    requests: int = None
    input_tokens: int = None
    output_tokens: int = None
    seconds: float = None


@dataclass
class Check:
    name: str
    passed: bool
    finding: str = ""


@dataclass
class Review:
    ran: bool = False
    changed_answer: bool = False
    score_before_review: float = None


@dataclass
class Attempt:
    case_id: str
    task_family: str
    split: str
    model: str
    policy_id: str
    seed: int = 0
    status: str = "answered"
    failure_reason: str = None
    answer_ref: str = None
    graded: bool = False
    score: float = None
    max_score: float = None
    checks: list = field(default_factory=list)
    review: Review = field(default_factory=Review)
    usage: list = field(default_factory=list)
    started_at: str = None
    finished_at: str = None

    @property
    def normalized(self):
        """Score between 0 and 1, or None when the answer was not graded."""
        if not self.graded:
            return None
        return self.score / self.max_score

    def validate(self):
        problems = []
        if self.split not in SPLITS:
            problems.append(f"split {self.split!r} not in {SPLITS}")
        if self.status not in STATUSES:
            problems.append(f"status {self.status!r} not in {STATUSES}")
        if self.status == "answered" and self.failure_reason:
            problems.append("an answered attempt has a failure_reason")
        if self.status != "answered" and self.failure_reason not in FAILURE_REASONS:
            problems.append(f"failure_reason {self.failure_reason!r} not in {FAILURE_REASONS}")
        if self.graded:
            if self.status != "answered":
                problems.append("only answered attempts can be graded")
            if self.score is None or not self.max_score or self.max_score <= 0:
                problems.append("a graded attempt needs score and a positive max_score")
            elif not 0 <= self.score <= self.max_score:
                problems.append(f"score {self.score} outside 0..{self.max_score}")
        elif self.score is not None:
            problems.append("an ungraded attempt has a score")
        for u in self.usage:
            if u.stage not in STAGES:
                problems.append(f"usage stage {u.stage!r} not in {STAGES}")
            for name in USAGE_FIELDS:
                value = getattr(u, name)
                if value is not None and value < 0:
                    problems.append(f"usage {u.stage}.{name} is negative")
        if self.review.ran and self.review.changed_answer and self.graded and self.review.score_before_review is None:
            problems.append("a review that changed a graded answer needs score_before_review")
        if problems:
            raise FormatError(f"{self.case_id}/{self.model}/{self.policy_id}: " + "; ".join(problems))
        return self

    def key(self):
        """What two attempts must share to be a matched pair."""
        return (self.model, self.case_id, self.seed)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["checks"] = [Check(**c) for c in d.get("checks", [])]
        d["review"] = Review(**(d.get("review") or {}))
        d["usage"] = [StageUsage(**u) for u in d.get("usage", [])]
        return cls(**d).validate()


def save_attempts(path, attempts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for a in attempts:
            f.write(json.dumps(a.validate().to_dict(), sort_keys=True) + "\n")


def load_attempts(path):
    with Path(path).open() as f:
        return [Attempt.from_dict(json.loads(line)) for line in f if line.strip()]
