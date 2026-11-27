"""Run the bounded synthetic study, freeze it, then execute its harness-only pilot."""
import argparse
import asyncio
from datetime import datetime, timezone
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import json
from pathlib import Path
import shutil
import sys

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import fingerprint, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from .optimizer import export_winner, finalize, search, validate_policy
from .optimizer_runtime import SyntheticStudy


class StudyExecution(Execution):
    def __init__(self, repo, *args, **kwargs):
        self.disk_root = Path(repo).resolve()
        self._accounting_context = ContextVar('study_accounting_episode', default=None)
        self._accounting_counts = {}
        super().__init__(*args, **kwargs)

    @contextmanager
    def accounting_scope(self, episode):
        token = self._accounting_context.set(episode)
        try:
            yield
        finally:
            self._accounting_context.reset(token)

    def statistics(self):
        episode = self._accounting_context.get()
        if episode is None:
            return super().statistics()
        counts = self._accounting_counts.get(episode, {})
        return {'requests_started': sum(counts.values()), 'by_endpoint': dict(counts),
                'independent_users': self.credential_count}

    async def post(self, payload, started, endpoint="chat/completions"):
        while shutil.disk_usage(self.disk_root).free < 5 * 1024 ** 3:
            await self.sleep(30)
        episode = self._accounting_context.get()
        def admitted():
            started()
            if episode is not None:
                counts = self._accounting_counts.setdefault(episode, {})
                counts[endpoint] = counts.get(endpoint, 0) + 1
        return await super().post(payload, admitted, endpoint)


async def run_study(repo, run_id, execution, *, resume=False, limits=None):
    """Use the same execution for synthetic search, held-out testing and the pilot."""
    from .optimizer_pilot import run_pilot
    repo = Path(repo).resolve()
    pilot_id = run_id + "-paper1"
    _identifier(run_id)
    _identifier(pilot_id)
    directory = repo / "results/optimizers" / run_id
    config_path, status_path, lock_path = [directory / name for name in
        ("command-config.json", "command-status.json", ".command.lock")]
    require_private(repo, [config_path, status_path, lock_path])
    directory.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("This study command is already running.") from None
        if limits is None:
            manifest = repo / "results/diagnostics/scientific-calculator-20261118-001/manifest.json"
            require_private(repo, [manifest])
            limits = read_json(manifest)["limits"]
        study = SyntheticStudy(repo, directory / "adapter", execution, model="qwen3.8-27b", limits=limits)
        spec = study.make_spec()
        spec["seed_policy"] = validate_policy(spec["seed_policy"], spec["allowed_workflows"])
        configuration = {"study": study.configuration(), "spec": spec}
        if config_path.exists():
            if not resume or fingerprint(read_json(config_path)) != fingerprint(configuration):
                raise PipelineError("Resume requires the identical study configuration and run ID.")
        elif resume:
            raise PipelineError("There is no study command to resume.")
        else:
            write_json(config_path, configuration)

        stage = "search"
        def status(state="running", **details):
            require_private(repo, [status_path])
            write_json(status_path, {"run_id": run_id, "stage": stage, "status": state,
                "updated_at": datetime.now(timezone.utc).isoformat(), **details})

        try:
            status()
            winner_path = directory / "winner.json"
            require_private(repo, [winner_path])
            search_config = directory / "config.json"
            require_private(repo, [search_config])
            if search_config.exists() and read_json(search_config)["spec"] != spec:
                raise PipelineError("The frozen search differs from the current study specification.")
            if not winner_path.exists():
                await search(repo, run_id, spec, study.propose, study.evaluate,
                             resume=search_config.exists())
            stage = "freeze"
            status()
            frozen = export_winner(repo, run_id)
            stage = "test"
            status()
            marker = directory / "finalization.json"
            require_private(repo, [marker])
            tested = await finalize(repo, run_id, study.evaluate, resume=marker.exists())
            if tested["status"] != "complete":
                raise PipelineError("Synthetic held-out evaluation failed; the pilot was not started.")
            stage = "pilot"
            status()
            pilot_config = repo / "results/optimizer-pilots" / pilot_id / "config.json"
            require_private(repo, [pilot_config])
            _, pilot_summary = await run_pilot(repo, pilot_id, frozen, execution, resume=pilot_config.exists())
            summary = {"optimizer_run_id": run_id, "pilot_run_id": pilot_id,
                       "test_score": tested["score"], "test_coverage": tested["coverage"], "pilot": pilot_summary}
            stage = "complete"
            status("complete", summary=summary)
            return directory, summary
        except BaseException as error:
            status("failed", error_category=type(error).__name__)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        _identifier(args.run_id)
        keys = _api_keys(repo, 3)
        quota = repo / "data/rag/rate_limits"
        require_private(repo, [quota])
        options = RunOptions(concurrency=29, requests_per_minute=15, max_attempts=3, request_timeout=600,
                             remote_tokenizer=True, provider_budget_fallback=True)
        async def run():
            async with StudyExecution(repo, keys[0], api_keys=keys[1:], options=options, credential_rates=[15, 15, 15],
                                 rate_limit_dir=quota, transport=SSEChatTransport()) as execution:
                return await run_study(repo, args.run_id, execution, resume=args.resume)
        _, summary = asyncio.run(run())
        print(json.dumps(summary))
        return 0
    except KeyboardInterrupt:
        print("Interrupted; resume the same run ID to retain its consumed attempts.", file=sys.stderr)
        return 130
    except Exception as error:
        print("Study failed: " + type(error).__name__ + ". Inspect its local command-status.json.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
