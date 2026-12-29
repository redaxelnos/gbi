# AGENTS.md

## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is an exact-pinned (`==`) lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Do not hand-edit `requirements.txt`.

### Regenerating `requirements.txt`

After adding, removing, or modifying a direct dependency in `pyproject.toml`, regenerate `requirements.txt` with:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

To intentionally upgrade pinned package versions:

```bash
uv pip compile pyproject.toml --upgrade --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

### Verifying the Lockfile Locally

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```

## Local Code Quality Checks
## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ruff==0.17.6
```

### 2. Lint and Format Check (Ruff)

```bash
ruff check .
ruff format --check .
```

### 3. Syntax Compilation Check

```bash
python -m py_compile app.py
```

### 4. Dependency and Application Module Import Smoke Check

`app.py` guards server startup behind `if __name__ == '__main__':`, so it is verified via direct module import alongside all declared runtime dependencies:

```bash
python -c "
import dash
import dash_bootstrap_components
import plotly
import pandas
import numpy
import gunicorn
import app
print('All gbi dependencies and app module imported successfully')
"
```

### 5. Dataset Validation & Unit Test Suite

Install the exact-pinned `pytest` version used in `.github/workflows/validate-data.yml` and run the dataset checks and full test suite:

```bash
python scripts/build_csv.py --check
python scripts/validate_data.py
python scripts/refresh_data.py --check
pip install pytest==9.2.0
pytest -v
```

## Additional Local Code Quality Checks

Run pre-commit hooks or auto-format with Ruff locally:

```bash
pre-commit run --all-files
ruff format .
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
