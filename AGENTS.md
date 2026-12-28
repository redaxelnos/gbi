# AGENTS.md

## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Syntax Compilation Check

```bash
python -m py_compile app.py
```

### 3. Dependency and Application Module Import Smoke Check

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
