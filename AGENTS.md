# AGENTS.md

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

## Additional Local Code Quality Checks

Run pre-commit hooks, auto-format with Ruff, or run the test suite locally:

```bash
pre-commit run --all-files
ruff format .
pytest
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
