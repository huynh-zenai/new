# Repository Guidelines

## Project Structure & Module Organization
Primary application code lives in `pipeline_service/`. `serve.py` starts the FastAPI batch API, `config/settings.py` loads `configuration.yaml`, and `modules/` contains the generation pipeline, validators, GPU benchmark logic, and the embedded render service. Request and response models live in `pipeline_service/schemas/`. Top-level `test.py` and `test_batch.py` are integration scripts, while `docker/` contains the container build assets and Python dependency lock list.

## Build, Test, and Development Commands
Build the container with `docker build -f docker/Dockerfile -t threejs-gen:latest .`. Run the full stack with `docker run --rm --gpus all --network host -v $(pwd)/pipeline_service:/workspace -v $(pwd)/configuration.yaml:/workspace/configuration.yaml threejs-gen:latest`. For local service startup inside the app directory, use `bash run.sh`, which launches SGLang first and then `serve.py`. Smoke-test a single request with `python test.py --host http://localhost:10006 --image chair.jpg`. Exercise batch flow and idempotency with `python test_batch.py --batch-size 32`.

## Coding Style & Naming Conventions
Follow existing Python style: 4-space indentation, type hints where practical, `snake_case` for functions and modules, `PascalCase` for classes, and concise docstrings only where behavior is not obvious. Keep config keys aligned with `configuration.yaml` and `SettingsConf`. Preserve the current package layout under `pipeline_service/modules/<feature>/`. Avoid editing vendored files under `pipeline_service/modules/render_service/node_modules/`.

## Testing Guidelines
Current coverage is integration-focused rather than unit-test heavy. Use `test.py` for single-request validation and `test_batch.py` for orchestrator-style batch runs, conflict handling, and `/results` idempotency. Name any new test scripts `test_<behavior>.py` and keep them executable from the repository root. When changing API contracts, validate `/health`, `/status`, `/generate`, and `/results`.

## Commit & Pull Request Guidelines
Recent history mixes plain imperative commits (`init`, `add gpu degrade detect...`) with Conventional Commit style (`feat: implement batch api service`). Prefer short imperative subjects and use prefixes like `feat:`, `fix:`, or `chore:` for new work. Pull requests should describe the pipeline or API behavior changed, note config updates in `configuration.yaml`, link the relevant issue, and include logs or sample responses for endpoint changes.

## Configuration & Operations
Runtime defaults come from `configuration.yaml`; keep ports, model path, and timeout changes explicit in reviews. `pipeline.agents_md_path` must point to a valid `AGENTS.md`, because the generation pipeline loads it at startup.
