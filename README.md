# GBI: Strategic Partnership & Evaluation Engine

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Plotly Dash + Bootstrap** intelligence dashboard tracking Guaranteed Basic Income (GBI) pilots across the United States, evaluating municipal readiness, software vendor market share, funding structures, and longitudinal policy outcomes.

### Key Capabilities
- **Strategic Forecast Matrix:** Interactive U.S. map and scatter matrix plotting **Structural Need Index** against **Launch Viability Score**, weighted into a composite **Opportunity Score** (`0.6 × Viability + 0.4 × Need`).
- **Program Intelligence Drawer:** Click any jurisdiction to inspect cohort size, monthly disbursement, funding breakdown, intake/disbursement vendor rationale, deployment playbook, and academic evaluation links (e.g., UPenn CGIR, Stanford Basic Income Lab, UChicago Inclusive Economy Lab).
- **Vendor Market Share & Funding Analytics:** Visualizes intake and disbursement platform adoption (AidKit, GiveDirectly, Usio, UpTogether, FORWARD, MoCaFi) and funding source composition (ARPA, municipal, philanthropic, public/private mix).
- **Filterable Master Directory:** Multi-criteria filtering by project status, target demographic, funding category, and evaluation metric.

## Live Demo

> A verified public deployment URL has not yet been linked. Once deployed (e.g., on Render, Railway, or Heroku using `gunicorn app:server`), add the active URL to both this section and the GitHub repository's `Website` (`homepageUrl`) field.

## Repository Contents

| Path | Description |
| --- | --- |
| `app.py` | Main Plotly Dash application (`server = app.server`), curated jurisdiction dataset (`full_data`), scoring engine, and interactive multi-tab UI. |
| `gbi_master_database.csv` | Tabular export of the verified GBI pilot directory generated from `app.py` with computed `Opportunity_Score`. |
| `requirements.txt` | Pinned Python 3.11 dependencies. |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+

### Installation
```bash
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

No API keys, database credentials, or environment variables are required.

## Data Sources & Manual Refresh

- **Curated Pilot Directory (`full_data` in `app.py` / `gbi_master_database.csv`):** Fact-checked compilation of U.S. guaranteed income pilots sourced from municipal ARPA reports, Mayors for a Guaranteed Income, Stanford Basic Income Lab, UPenn Center for Guaranteed Income Research (CGIR), UChicago Inclusive Economy Lab, and local program evaluations.
- **Last-Known Refresh:** **2026-08-20** (initial verified upload of `app.py` and `gbi_master_database.csv`).

### Manual Refresh Steps
1. Add or update pilot entries in the `full_data` list in `app.py` (including `Need_Index`, `Viability_Score`, `Status`, `Funding_Category`, `Intake_Partner`, `Disbursement_Partner`, and evaluation citations).
2. Run `python app.py` once locally — startup automatically recalculates `Opportunity_Score` and rewrites `gbi_master_database.csv`.
3. Verify the updated CSV diff and dashboard rendering, then commit both `app.py` and `gbi_master_database.csv`.
4. Automated dataset-refresh workflows are tracked as a separate follow-up task.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
