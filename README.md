# Guaranteed Basic Income (GBI) Strategic Evaluation Engine

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Dash](https://img.shields.io/badge/Plotly-Dash-3F4F75.svg)

## Overview

An interactive Plotly Dash and Bootstrap analytics dashboard tracking U.S. municipal and county Guaranteed Basic Income (GBI) pilots, completed evaluations, and target deployment opportunities.

Key capabilities include:
- **National Pilot Map:** Visualizes active pilots, completed evaluations, and target jurisdictions weighted by Structural Need Index, Launch Viability Score, Opportunity Score, or Cohort Size.
- **Funding Distribution & Strategic Risk Matrix:** Breaks down public ARPA, municipal, philanthropic, and hybrid funding sources alongside Need vs. Viability scatter evaluation.
- **Jurisdiction Playbooks & Vendor Stack:** Surfaces intake partners, disbursement platforms, statutory waiver considerations, and academic evaluation summaries in an interactive drill-down drawer.

## Live Demo

Deploy to any WSGI-compatible Python host (such as Render, Railway, or Heroku) using `gunicorn app:server`. Once a production deployment URL is verified, set it as the repository's GitHub `homepageUrl`.

## Local Setup

```bash
git clone https://github.com/redaxelnos/gbi.git
cd gbi
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Or run with Gunicorn:

```bash
gunicorn app:server --bind 0.0.0.0:8050
```

## Environment Variables & Secrets

No API keys or secrets are required to run this dashboard.

## Data Sources & Freshness

| Dataset | Type | Description |
| --- | --- | --- |
| `gbi_master_database.csv` | Static CSV | Curated directory of U.S. Guaranteed Basic Income pilots, funding structures, administration vendors, and academic evaluation links (e.g., UPenn CGIR, Stanford Basic Income Lab, UChicago Inclusive Economy Lab). |

Automated schema, scoring, and row-count validation runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording dataset metadata in [`data_manifest.json`](data_manifest.json).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
