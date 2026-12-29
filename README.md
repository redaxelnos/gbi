# GBI: Strategic Partnership & Evaluation Engine

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Dash](https://img.shields.io/badge/Plotly-Dash-3F4F75.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Plotly Dash + Bootstrap** intelligence dashboard tracking Guaranteed Basic Income (GBI) pilots across the United States, evaluating municipal readiness, software vendor market share, funding structures, and longitudinal policy outcomes.

### Key Capabilities
- **Strategic Forecast Matrix:** Interactive U.S. map and scatter matrix plotting **Structural Need Index** against **Launch Viability Score**, weighted into a composite **Opportunity Score** (`0.6 × Viability + 0.4 × Need`), alongside Cohort Size views.
- **Program Intelligence Drawer:** Click any jurisdiction to inspect cohort size, monthly disbursement, funding breakdown, statutory waiver considerations, intake/disbursement vendor rationale, deployment playbook, and academic evaluation links (e.g., UPenn CGIR, Stanford Basic Income Lab, UChicago Inclusive Economy Lab).
- **Vendor Market Share & Funding Analytics:** Visualizes intake and disbursement platform adoption (AidKit, GiveDirectly, Usio, UpTogether, FORWARD, MoCaFi) and funding source composition (ARPA, municipal, philanthropic, public/private mix).
- **Filterable Master Directory:** Multi-criteria filtering by project status, target demographic, funding category, and evaluation metric.

## Live Demo

> **Status:** `pending_deployment` (see [`portfolio-metadata.json`](portfolio-metadata.json)). A verified public deployment URL has not yet been linked. Deploy to any WSGI-compatible Python host (such as Render, Railway, or Heroku) using `gunicorn app:server`. Once a public deployment URL is confirmed live, update `homepage_url` and `live_demo_status` in `portfolio-metadata.json`, link it here, and run `python scripts/sync_github_metadata.py`.

## Repository Contents

| Path | Description |
| --- | --- |
| `app.py` | Main Plotly Dash application (`server = app.server`) that loads `gbi_master_database.csv` read-only via `load_dataset()`, computes `Opportunity_Score` in memory, and renders the interactive multi-tab UI. |
| `gbi_master_database.csv` | Curated tabular GBI pilot directory loaded read-only at runtime by `app.py`. |
| `data/gbi_programs.json` | Versioned JSON source of truth for GBI pilot records used to build `gbi_master_database.csv`. |
| `scripts/build_csv.py` | Deterministic build and schema validation script generating `gbi_master_database.csv` from `data/gbi_programs.json`. |
| `scripts/refresh_data.py` | Dataset validation script checking schema, `Opportunity_Score` calculations, and row counts, updating `data_manifest.json`. |
| `data_manifest.json` | Machine-readable freshness and validation manifest for `gbi_master_database.csv`. |
| `portfolio-metadata.json` | Standardized GitHub repository metadata manifest (`description`, `topics`, `homepage_url`, `entrypoint`, `live_demo_status`). |
| `scripts/validate_readme_and_metadata.py` | Zero-dependency CI validator checking README structure and `portfolio-metadata.json`. |
| `scripts/sync_github_metadata.py` | Manual-dispatch script syncing `portfolio-metadata.json` to GitHub repository settings. |
| `tests/` | Automated unit, accessibility, data validation, and security tests for the Dash application. |
| `requirements.txt` | Pinned Python 3.11 dependencies. |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+

### Installation
```bash
git clone https://github.com/redaxelnos/gbi.git
cd gbi
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Locally (Development)
```bash
python app.py
```
Then open `http://127.0.0.1:8050` in your browser.

### Run with Gunicorn (Production)
```bash
gunicorn app:server --bind 0.0.0.0:8050
```

## Configuration & Secrets

No API keys, database credentials, or environment variables are required to run this dashboard.

## Data Sources & Freshness

| Dataset | Type | Description |
| --- | --- | --- |
| `gbi_master_database.csv` | Static CSV | Fact-checked compilation of U.S. Guaranteed Basic Income pilots sourced from municipal ARPA reports, Mayors for a Guaranteed Income, Stanford Basic Income Lab, UPenn Center for Guaranteed Income Research (CGIR), UChicago Inclusive Economy Lab, and local program evaluations. |

### Automated Validation & Refresh
Automated schema, scoring, and row-count validation runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording dataset metadata in [`data_manifest.json`](data_manifest.json).

### Manual Refresh Steps
1. Add or update pilot entries in `data/gbi_programs.json` (including `Need_Index`, `Viability_Score`, `Status`, `Funding_Category`, `Intake_Partner`, `Disbursement_Partner`, and evaluation citations).
2. Run `python scripts/build_csv.py` to validate the JSON schema and deterministically regenerate `gbi_master_database.csv`.
3. Run `python scripts/refresh_data.py` to validate the CSV dataset and update `data_manifest.json`.
4. Verify locally with `python app.py` (which loads `gbi_master_database.csv` read-only and computes `Opportunity_Score` in memory) and `pytest`, then commit `data/gbi_programs.json`, `gbi_master_database.csv`, and `data_manifest.json`.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
