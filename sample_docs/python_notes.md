# Python Virtual Environments and Packaging

Virtual environments isolate project dependencies so different projects can rely on different package versions without conflicts.
You can create a virtual environment with `python -m venv .venv` and activate it before running `pip install`.

For structured projects, keeping a `requirements.txt` or `pyproject.toml` makes builds reproducible across machines and CI pipelines.
Use `pathlib.Path` instead of raw string concatenation for cross-platform file paths.
