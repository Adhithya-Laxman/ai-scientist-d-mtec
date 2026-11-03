# Windows setup with Docker

Use Docker Desktop's **Linux containers** with its **WSL 2 engine**. Python,
Chromium, LibreOffice, Git and the locked Python dependencies run inside the image;
you do not need to install them separately on Windows. The toolkit uses Linux
`fcntl` file locks, so running it directly in Windows Python is unsupported.

Docker instructions: [WSL 2 backend](https://docs.docker.com/desktop/features/wsl/).
The dependency installation follows [uv's Docker guide](https://docs.astral.sh/uv/guides/integration/docker/).

## 1. Install the prerequisites

Install Git for Windows and Docker Desktop for Windows. Enable the WSL 2 engine
and switch to Linux containers if needed. Restart Windows if the installer asks.
Open PowerShell and check:

```powershell
docker version
docker compose version
```

Both the Docker client and server must be available. If company/device policy
prevents enabling virtualization or WSL 2, Docker Desktop setup needs the device
administrator; changing project Python code will not fix that prerequisite.

## 2. Clone the two repositories side by side

Get access to the private project repository first. In PowerShell, from a normal
local development folder outside OneDrive:

```powershell
git clone -c core.autocrlf=false https://github.com/Adhithya-Laxman/ai-scientist-d-mtec.git ai-scientist-d-mtec
git clone -c core.autocrlf=false --branch openai-compatible-endpoints https://gitlab.ethz.ch/adevos/command_line_scoring.git command_line_scoring
cd ai-scientist-d-mtec
```

Expected layout:

```text
your-development-folder/
  ai-scientist-d-mtec/
  command_line_scoring/
```

These are separate source checkouts, used by one container. No extra server or
database is needed. The toolkit checkout is mounted read-only. The tested toolkit
revision is `be82e05` on `openai-compatible-endpoints`; later revisions require
retesting. If you already cloned it, switch that checkout to the named branch
after preserving any local work.

Keep `-c core.autocrlf=false` in these clone commands. Windows Git can otherwise
convert the supplied prompt and the toolkit's ASCII-compatible PDF fixtures to
CRLF. The demo compares prompt bytes and embeds the rubric PDF's hash, so those
changes can produce both PDF cross-reference warnings and `Prompt exists; use
--overwrite or a fresh project`, even with a new output directory. Running inside
Linux containers does not reverse changes already made by Windows Git.

Sign in with your own GitHub account if Git asks. A repository-not-found error for
the private project usually means repository access or Git authentication is
missing. The project owner must push these commits before a teammate can clone
this setup; no repository permissions are changed by the Docker files.

For better performance, you can instead clone both repositories into your WSL
Linux home and run the same Docker commands from the WSL terminal. Avoid cloud
synced folders and network drives for datasets and resumable run locks.

## 3. Build and check the application, without credentials

```powershell
docker compose build
docker compose run --rm ai-scientist python -m ai_scientist models
```

The first build installs Linux applications and can take several minutes. The
second command lists the reviewed model adapters offline; it does not contact
Swiss AI or load a paper. No local `.venv` is used or modified.

## 4. Run the toolkit's offline example

```powershell
docker compose run --rm ai-scientist python /workspace/command_line_scoring/run_demo.py --output-dir results/toolkit-demo-001
```

This uses the toolkit's invented example, without API calls. Open
`results/toolkit-demo-001/ai_grades.xlsx` or `ai_grades.csv` on the host afterward.
The demo refuses to overwrite an existing output directory; use a new suffix for
another run. It demonstrates validation and compilation, not model inference.

If you already cloned the toolkit with line-ending conversion enabled and see
that combination of errors, preserve the old checkout and clone it again. From
the parent development folder, in PowerShell:

```powershell
Rename-Item command_line_scoring command_line_scoring-backup
git clone -c core.autocrlf=false --branch openai-compatible-endpoints https://gitlab.ethz.ch/adevos/command_line_scoring.git command_line_scoring
cd ai-scientist-d-mtec
docker compose run --rm ai-scientist python /workspace/command_line_scoring/run_demo.py --output-dir results/toolkit-demo-004
```

Choose unused backup and output names. This preserves any local toolkit changes
in the backup and leaves earlier demo outputs intact. Changing Git configuration
alone does not repair files already converted on checkout. No image rebuild is
needed because Compose mounts the toolkit at runtime.

## 5. Run the synthetic test suite

```powershell
docker compose run --rm ai-scientist python -m unittest discover -s tests -v
```

Tests create temporary invented documents and mock model transport. They do not
read the dataset or require API keys. This includes preparation, image/text
routing, retries, interruption/resume, scoring and toolkit CSV/XLSX export.

## 6. Run an authorized experiment later

Create `.env` locally with a text editor, using your own credentials:

```dotenv
SWISSAI_RESEARCH_API_KEY=your-own-key
ARTIFICIAL_ANALYSYS_KEY=your-own-optional-artificial-analysis-key
```

Do not copy someone else's key, commit `.env`, or paste it into a terminal log.
The application reads this file at runtime from the mounted checkout; Docker
does not bake it into the image. Artificial Analysis is optional.

Keep approved local question and solution documents under their corresponding
`data/organized/` directories. Existing dataset whitelists are private and are
not present in a fresh clone. An explicit pair avoids depending on one:

```powershell
docker compose run --rm ai-scientist python scripts/run_papers.py --run-id windows-pilot-001 --question "data/organized/questions/Example Course/paper.pdf" --solution "data/organized/solutions/Example Course/solutions.pdf" --models qwen3.8-27b --run
```

Replace the invented paths with authorized local files. This command makes real
model calls for preprocessing, solving and grading. Add `--rubric` with its local
path if a rubric is provided. Use `--models all` only when ready for the full
reviewed available model cohort.

To stop, press Ctrl+C and wait for the command to exit. Repeat the exact command
with `--resume`; completed matching work is reused. Keep the same source files,
model choices, execution settings, code and container image. Do not rebuild or
upgrade dependencies during a run. Resuming a historical host run inside the
container is not guaranteed; use the same environment that started it.

Results and logs persist on the host under `results/pipelines/<run-id>/`, including
`report.html`, `scores.csv` and `progress.log`. Removing the container with `--rm`
does not remove those host files. No port needs to be opened: open the HTML report
in your browser directly.

## Dependencies and implementation notes

`uv.lock` freezes Python dependencies. The Docker build uses
`uv sync --locked --extra test --extra toolkit`, so it fails if the manifest and
lockfile disagree. The `toolkit` extra includes the toolkit's OpenAI SDK and
dotenv dependencies; its PDF and spreadsheet dependencies are already shared.
Optional local Torch/vision processor assets are not installed: the unattended
workflow uses the existing remote tokenizer and provider budget fallbacks.
Images can still be sent to vision-capable models; no local model weights or GPU
are required. Update the lock deliberately and rebuild to change dependencies.

The image installs the project, but Compose loads the mounted checkout's `src/`
so code edits take effect in new invocations. Rebuild after dependency changes.
The build context is an allowlist: source, the Dockerfile, manifest and lockfile
only. Git history, tests, datasets, results, inventories and credentials are
excluded. Never push dataset-bearing Docker images.

The image runs as an unprivileged user. Its Chromium wrapper disables Chromium's
nested sandbox because ordinary containers cannot create the required namespaces;
the container remains the isolation boundary. The renderer keeps its existing
network/resource restrictions. No privileged container or Docker socket is used.

On Linux, if your checkout is owned by a UID/GID other than 1000, set `LOCAL_UID`
and `LOCAL_GID` to your numeric IDs before running Compose. Windows users normally
leave these unset. Do not use `docker compose config` in shared logs: Compose may
interpolate values from a local `.env` even though credentials are not explicitly
forwarded into the container environment.

## Verification

Validated on 2026-11-01 using Docker Desktop on a Linux x86-64 host: the locked
image build, offline model listing, the toolkit demo with persistent CSV/XLSX,
and all 115 existing synthetic tests. Three additional opt-in Docker checks pass;
they are skipped inside the nested suite to avoid recursive container execution
(118 discovered, 115 passed, three skipped). The build-context check uses invented
credential/document canaries, including files accidentally placed beneath `src/`.
All inference transport is mocked and test containers have networking disabled.
No real dataset or credential file is mounted for these checks.

An actual Windows host has not been tested. Docker Desktop/WSL 2 installation and
the teammate's repository access still need to be verified on that machine.
