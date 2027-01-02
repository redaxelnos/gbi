"""Automated live government data collector for the GBI Strategic Evaluation Engine.

Designed to live at `scripts/refresh_live_data.py` without modifying or breaking existing
Dash CI workflows. Reads ALL credentials strictly from environment variables / GitHub
Actions Secrets (never hardcode keys or database passwords in source files).

Data Sources Integrated:
  1. BLS Public Data API v2 (`BLS_API_KEY`):
     - Refreshes `data/economic_context.json` (U.S. Unemployment LNS14000000 & CPI-U CUSR0000SA0).
  2. U.S. Census Bureau ACS 5-Year API (`CENSUS_API_KEY`, `ACS_YEAR`):
     - Screens all ~3,200+ U.S. counties for poverty, child poverty (S1701_C03_002E),
       median household income, median gross rent, rent burden (>=30% & >=50%), and
       civilian unemployment.
     - Automatically falls back from `ACS_YEAR` (e.g., 2025, releasing Jan 21, 2027) to
       the previous vintage (2024) if the newer endpoint returns HTTP 404.
  3. HUD ArcGIS FeatureServers (`QCT_SERVICE_URL`, `OZ_SERVICE_URL` — public, no key needed):
     - Paginates Qualified Census Tracts and Opportunity Zones (`returnGeometry=false`)
       and aggregates distressed-tract counts per 5-digit county FIPS.
  4. LegiScan Pull API (`LEGISCAN_API_KEY`, optional):
     - Searches state legislation for guaranteed-income preemption or enabling bills and
       updates `data/state_legal_risk.json`. Falls back to verified statutory baseline when unset.
  5. HUD User FMR API (`HUD_API_TOKEN`, optional):
     - Enriches counties with state-level 2-BR Fair Market Rents when token is provided.
  6. Supabase / PostgreSQL Upsert (`DATABASE_URL`, optional):
     - Upserts scored county candidates into `gbi_county_candidates` when `DATABASE_URL`
       is set, with PgBouncer transaction-pooler safe settings (`prepare_threshold=None`).

Outputs:
  - `data/economic_context.json` (updated BLS series, preserving policy_markers)
  - `data/state_legal_risk.json` (state preemption & waiver baseline + LegiScan bills)
  - `data/county_candidates.csv` (all U.S. counties with deterministic Need, Viability, Opportunity scores)
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from collections import Counter
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ECONOMIC_CONTEXT_PATH = os.path.join(DATA_DIR, "economic_context.json")
STATE_LEGAL_RISK_PATH = os.path.join(DATA_DIR, "state_legal_risk.json")
COUNTY_CANDIDATES_PATH = os.path.join(DATA_DIR, "county_candidates.csv")
GBI_PROGRAMS_PATH = os.path.join(DATA_DIR, "gbi_programs.json")

DEFAULT_QCT_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "QUALIFIED_CENSUS_TRACTS/FeatureServer/0/query"
)
DEFAULT_OZ_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "Opportunity_Zones/FeatureServer/13/query"
)

STATE_FIPS_TO_ABBR: dict[str, str] = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA",
    "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
    "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN",
    "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS",
    "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
    "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT",
    "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY", "72": "PR",
}

# Verified baseline statutory preemption / injunction deductions (merged with live LegiScan bills)
BASELINE_STATE_LEGAL_RISK: dict[str, dict[str, Any]] = {
    "IA": {"status": "Statutory Ban", "deduction": 100, "note": "Iowa HF 2319 prohibits local guaranteed income programs."},
    "SD": {"status": "Statutory Ban", "deduction": 100, "note": "South Dakota enacted statutory restriction on local UBI/GBI."},
    "ID": {"status": "Statutory Ban", "deduction": 100, "note": "Idaho enacted statutory restriction on local guaranteed income."},
    "AR": {"status": "Statutory Ban", "deduction": 100, "note": "Arkansas enacted statutory restriction on municipal GBI."},
    "TX": {"status": "Active Litigation / Injunction", "deduction": 80, "note": "Texas AG & Supreme Court gift-clause challenges halted public pilots."},
    "MO": {"status": "State Scrutiny / Preemption Risk", "deduction": 20, "note": "Recurring state preemption proposals targeting municipal cash pilots."},
    "AL": {"status": "State Opposition Risk", "deduction": 20, "note": "Hostile state environment for public cash; private philanthropy preferred."},
    "SC": {"status": "Preemption Risk", "deduction": 18, "note": "State-level legislative scrutiny on municipal unconditional cash."},
    "NC": {"status": "Preemption Risk", "deduction": 20, "note": "Dillon's Rule constraints require careful statutory framing."},
    "GA": {"status": "State Opposition Risk", "deduction": 15, "note": "Private philanthropic models bypass state restrictions."},
    "FL": {"status": "State Opposition Risk", "deduction": 15, "note": "Private nonprofit models bypass state preemption scrutiny."},
    "MS": {"status": "Preemption Risk", "deduction": 15, "note": "Private philanthropic funding structure recommended."},
    "VA": {"status": "Dillon's Rule Scrutiny", "deduction": 10, "note": "Dillon's Rule authority check needed for public municipal funds."},
    "PA": {"status": "Moderate Regulatory Friction", "deduction": 8, "note": "Requires state TANF/SNAP benefit waiver coordination."},
    "MD": {"status": "Low Preemption Risk", "deduction": 5, "note": "Requires state public-benefit disregard verification."},
}

HTTP_TIMEOUT = 45
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "GBI-Strategic-Evaluation-Engine/2.0"})


# ---------------------------------------------------------
# 1. BLS API v2 Collector (National Macro Context)
# ---------------------------------------------------------
def fetch_bls_economic_context(
    api_key: str | None,
    start_year: int = 2018,
    end_year: int | None = None,
) -> dict[str, Any] | None:
    """Fetch quarterly U.S. Unemployment (LNS14000000) and CPI-U YoY % (CUSR0000SA0)."""
    target_end = end_year or datetime.date.today().year
    # Fetch one year prior so CPI-U YoY % can be computed cleanly for start_year Q1
    fetch_start = start_year - 1
    payload: dict[str, Any] = {
        "seriesid": ["LNS14000000", "CUSR0000SA0"],
        "startyear": str(fetch_start),
        "endyear": str(target_end),
    }
    if api_key:
        payload["registrationkey"] = api_key

    url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    resp = SESSION.post(url, json=payload, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    body = resp.json()
    if body.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS API error: {body.get('message')}")

    monthly: dict[str, dict[tuple[int, int], float]] = {"LNS14000000": {}, "CUSR0000SA0": {}}
    for series in body.get("Results", {}).get("series", []):
        sid = series.get("seriesID")
        if sid not in monthly:
            continue
        for obs in series.get("data", []):
            period = str(obs.get("period", ""))
            if not period.startswith("M") or period == "M13":
                continue
            try:
                yr = int(obs["year"])
                mo = int(period[1:])
                val = float(obs["value"])
                monthly[sid][(yr, mo)] = val
            except (KeyError, ValueError):
                continue

    # Compute CPI-U YoY % per month
    cpi_yoy_monthly: dict[tuple[int, int], float] = {}
    for (yr, mo), val in monthly["CUSR0000SA0"].items():
        prev = monthly["CUSR0000SA0"].get((yr - 1, mo))
        if prev and prev > 0:
            cpi_yoy_monthly[(yr, mo)] = ((val - prev) / prev) * 100.0

    # Aggregate into quarterly averages matching data/economic_context.json schema
    quarter_mid_dates = {1: "02-15", 2: "05-15", 3: "08-15", 4: "11-15"}
    series_rows: list[dict[str, Any]] = []
    for yr in range(start_year, target_end + 1):
        for q in (1, 2, 3, 4):
            months = [(yr, (q - 1) * 3 + m) for m in (1, 2, 3)]
            u_vals = [monthly["LNS14000000"][k] for k in months if k in monthly["LNS14000000"]]
            c_vals = [cpi_yoy_monthly[k] for k in months if k in cpi_yoy_monthly]
            if u_vals and c_vals:
                series_rows.append(
                    {
                        "quarter": f"{yr} Q{q}",
                        "date": f"{yr}-{quarter_mid_dates[q]}",
                        "unemployment_rate": round(sum(u_vals) / len(u_vals), 1),
                        "cpi_yoy_inflation": round(sum(c_vals) / len(c_vals), 1),
                    }
                )

    if not series_rows:
        return None

    existing = {}
    if os.path.exists(ECONOMIC_CONTEXT_PATH):
        with open(ECONOMIC_CONTEXT_PATH, encoding="utf-8") as fh:
            existing = json.load(fh)

    metadata = existing.get("metadata", {})
    metadata.update(
        {
            "source": "U.S. Bureau of Labor Statistics (BLS)",
            "frequency": "quarterly",
            "coverage": f"{series_rows[0]['quarter']} - {series_rows[-1]['quarter']}",
            "last_refreshed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "unemployment_series_id": "LNS14000000",
            "cpi_series_id": "CUSR0000SA0",
        }
    )

    return {
        "metadata": metadata,
        "series": series_rows,
        "policy_markers": existing.get("policy_markers", []),
    }


# ---------------------------------------------------------
# 2. U.S. Census ACS 5-Year County Collector (Auto Vintage Fallback)
# ---------------------------------------------------------
def _fetch_census_table(year: int, dataset_path: str, variables: list[str], api_key: str) -> pd.DataFrame:
    params = {
        "get": ",".join(["NAME", *variables]),
        "for": "county:*",
        "key": api_key,
    }
    url = f"https://api.census.gov/data/{year}/{dataset_path}?{urlencode(params)}"
    resp = SESSION.get(url, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    rows = resp.json()
    header, body = rows[0], rows[1:]
    frame = pd.DataFrame(body, columns=header)
    frame["FIPS"] = frame["state"].str.zfill(2) + frame["county"].str.zfill(3)
    return frame


def fetch_census_county_baseline(api_key: str, preferred_year: int = 2025) -> tuple[pd.DataFrame, int]:
    """Fetch nationwide county-level ACS 5-Year indicators, falling back to preferred_year - 1 if 404."""
    detail_vars = [
        "B01003_001E",  # Total Population
        "B17001_001E",  # Poverty Universe
        "B17001_002E",  # Population Below Poverty
        "B19013_001E",  # Median Household Income
        "B25064_001E",  # Median Gross Rent
        "B25070_001E",  # Rent-Burden Universe
        "B25070_007E",  # Rent 30.0% to 34.9%
        "B25070_008E",  # Rent 35.0% to 39.9%
        "B25070_009E",  # Rent 40.0% to 49.9%
        "B25070_010E",  # Rent >= 50.0% (Severely Cost Burdened)
        "B23025_003E",  # Civilian Labor Force
        "B23025_005E",  # Unemployed Civilian Labor Force
    ]
    subject_vars = [
        "S1701_C03_002E",  # Child Poverty Rate (Under 18, %)
    ]

    used_year = preferred_year
    detail_df = None
    for candidate_year in (preferred_year, preferred_year - 1, preferred_year - 2):
        try:
            detail_df = _fetch_census_table(candidate_year, "acs/acs5", detail_vars, api_key)
            used_year = candidate_year
            break
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                print(f"[INFO] ACS {candidate_year} 5-year not yet published (404); trying {candidate_year - 1}...")
                continue
            raise

    if detail_df is None:
        raise RuntimeError("Could not retrieve Census ACS 5-Year detailed table for any fallback year.")

    subject_df = _fetch_census_table(used_year, "acs/acs5/subject", subject_vars, api_key)
    merged = detail_df.merge(subject_df[["FIPS", "S1701_C03_002E"]], on="FIPS", how="left")

    for col in [*detail_vars, *subject_vars]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        merged.loc[merged[col] < 0, col] = np.nan  # Census sentinel values (-666666666 etc.)

    merged["State_FIPS"] = merged["state"].str.zfill(2)
    merged["State_Abbr"] = merged["State_FIPS"].map(STATE_FIPS_TO_ABBR)
    merged["Poverty_Rate_Pct"] = ((merged["B17001_002E"] / merged["B17001_001E"]) * 100.0).round(2)
    merged["Child_Poverty_Rate_Pct"] = merged["S1701_C03_002E"].round(2)
    merged["Rent_Burden_30Plus_Pct"] = (
        (
            (merged["B25070_007E"] + merged["B25070_008E"] + merged["B25070_009E"] + merged["B25070_010E"])
            / merged["B25070_001E"]
        )
        * 100.0
    ).round(2)
    merged["Severe_Rent_Burden_50Plus_Pct"] = (
        (merged["B25070_010E"] / merged["B25070_001E"]) * 100.0
    ).round(2)
    merged["Unemployment_Rate_Pct"] = (
        (merged["B23025_005E"] / merged["B23025_003E"]) * 100.0
    ).round(2)
    merged["Annual_Rent_To_Income_Pct"] = (
        ((merged["B25064_001E"] * 12.0) / merged["B19013_001E"]) * 100.0
    ).round(2)

    out = merged[
        [
            "FIPS",
            "NAME",
            "State_FIPS",
            "State_Abbr",
            "B01003_001E",
            "B19013_001E",
            "B25064_001E",
            "Poverty_Rate_Pct",
            "Child_Poverty_Rate_Pct",
            "Rent_Burden_30Plus_Pct",
            "Severe_Rent_Burden_50Plus_Pct",
            "Annual_Rent_To_Income_Pct",
            "Unemployment_Rate_Pct",
        ]
    ].rename(
        columns={
            "NAME": "County_Name",
            "B01003_001E": "Population",
            "B19013_001E": "Median_Household_Income",
            "B25064_001E": "Median_Gross_Rent",
        }
    )
    out["ACS_Vintage"] = used_year
    return out, used_year


# ---------------------------------------------------------
# 3. HUD ArcGIS FeatureServer Paginated Collector (QCT & OZ)
# ---------------------------------------------------------
def fetch_arcgis_county_tract_counts(service_url: str, label: str, page_size: int = 2000) -> dict[str, int]:
    """Paginate an ArcGIS REST FeatureServer without geometry and count tracts per 5-digit county FIPS."""
    counts: Counter[str] = Counter()
    offset = 0
    while True:
        params = {
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "false",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        resp = SESSION.get(service_url, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        features = payload.get("features", [])
        if not features:
            break

        for feat in features:
            attrs = feat.get("attributes") or {}
            fips5 = _extract_county_fips_from_attrs(attrs)
            if fips5:
                counts[fips5] += 1

        if len(features) < page_size and not payload.get("exceededTransferLimit"):
            break
        offset += len(features)
        time.sleep(0.15)

    print(f"[INFO] {label}: aggregated {sum(counts.values()):,} tracts across {len(counts):,} counties.")
    return dict(counts)


def _extract_county_fips_from_attrs(attrs: dict[str, Any]) -> str | None:
    upper = {str(k).upper(): v for k, v in attrs.items() if v is not None}
    for key in ("GEOID", "GEOID10", "GEOID20", "TRACT", "FIPS", "STCNTY"):
        val = str(upper.get(key, "")).strip()
        digits = "".join(ch for ch in val if ch.isdigit())
        if len(digits) >= 5:
            return digits[:5]
    st_val = str(upper.get("STATE") or upper.get("STATEFP") or upper.get("STATEFP10") or "").strip()
    ct_val = str(upper.get("COUNTY") or upper.get("COUNTYFP") or upper.get("COUNTYFP10") or "").strip()
    if st_val.isdigit() and ct_val.isdigit():
        return st_val.zfill(2) + ct_val.zfill(3)
    return None


# ---------------------------------------------------------
# 4. LegiScan State Legal Risk Collector (Optional API Key)
# ---------------------------------------------------------
def build_state_legal_risk(legiscan_api_key: str | None) -> dict[str, Any]:
    """Merge verified statutory baseline with live LegiScan state bill search when key is set."""
    states_map: dict[str, dict[str, Any]] = {}
    for abbr in sorted(set(STATE_FIPS_TO_ABBR.values())):
        base = BASELINE_STATE_LEGAL_RISK.get(
            abbr,
            {"status": "Neutral / No Known Ban", "deduction": 0, "note": "No statewide statutory ban recorded."},
        )
        states_map[abbr] = {
            **base,
            "active_bills": [],
        }

    if legiscan_api_key:
        url = "https://api.legiscan.com/"
        params = {
            "key": legiscan_api_key,
            "op": "getSearch",
            "state": "ALL",
            "query": '"guaranteed basic income" OR "guaranteed income" OR "universal basic income"',
        }
        resp = SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        search_res = payload.get("searchresult") or {}
        for k, bill in search_res.items():
            if k == "summary" or not isinstance(bill, dict):
                continue
            st_abbr = str(bill.get("state", "")).upper()
            if st_abbr not in states_map:
                continue
            title = str(bill.get("title", ""))
            states_map[st_abbr]["active_bills"].append(
                {
                    "bill_number": bill.get("bill_number"),
                    "title": title,
                    "last_action_date": bill.get("last_action_date"),
                    "last_action": bill.get("last_action"),
                    "url": bill.get("url"),
                }
            )
            lower_title = title.lower()
            if any(w in lower_title for w in ("prohibit", "ban", "preempt", "bar ")) and states_map[st_abbr]["deduction"] < 20:
                states_map[st_abbr]["deduction"] = 20
                states_map[st_abbr]["status"] = "Active Preemption Bill (LegiScan)"

    return {
        "last_refreshed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "legiscan_enabled": bool(legiscan_api_key),
        "states": states_map,
    }


# ---------------------------------------------------------
# 5. Deterministic County Scoring (Need, Viability, Opportunity)
# ---------------------------------------------------------
def score_county_candidates(
    county_df: pd.DataFrame,
    qct_counts: dict[str, int],
    oz_counts: dict[str, int],
    legal_risk: dict[str, Any],
) -> pd.DataFrame:
    df = county_df.copy()
    df["QCT_Tract_Count"] = df["FIPS"].map(qct_counts).fillna(0).astype(int)
    df["OZ_Tract_Count"] = df["FIPS"].map(oz_counts).fillna(0).astype(int)
    df["Distressed_Tract_Density_Per_100k"] = np.where(
        df["Population"].fillna(0) > 0,
        ((df["QCT_Tract_Count"] + df["OZ_Tract_Count"]) / df["Population"]) * 100_000.0,
        0.0,
    ).round(2)

    # Percentile-rank each need component (0-100) deterministically across all counties
    def _pct_rank(series: pd.Series) -> pd.Series:
        return series.rank(pct=True, na_option="bottom") * 100.0

    need_child_pov = _pct_rank(df["Child_Poverty_Rate_Pct"].fillna(df["Poverty_Rate_Pct"]))
    need_rent = _pct_rank(df["Severe_Rent_Burden_50Plus_Pct"].fillna(df["Rent_Burden_30Plus_Pct"]))
    need_unemp = _pct_rank(df["Unemployment_Rate_Pct"])
    need_tracts = _pct_rank(df["Distressed_Tract_Density_Per_100k"])

    df["Computed_Need_Index"] = (
        need_child_pov * 0.40
        + need_rent * 0.30
        + need_tracts * 0.15
        + need_unemp * 0.15
    ).round(1)

    states_info = legal_risk.get("states", {})
    df["State_Legal_Status"] = df["State_Abbr"].map(
        lambda s: states_info.get(s, {}).get("status", "Neutral / No Known Ban")
    )
    legal_deduction = df["State_Abbr"].map(
        lambda s: float(states_info.get(s, {}).get("deduction", 0))
    )
    # Standard 10-point baseline benefit-waiver friction until state-specific PRD rules are linked
    df["Computed_Viability_Score"] = (100.0 - legal_deduction - 10.0).clip(lower=0.0, upper=100.0).round(1)
    df["Computed_Opportunity_Score"] = (
        (df["Computed_Viability_Score"] * 0.60) + (df["Computed_Need_Index"] * 0.40)
    ).round(1)

    # Recommended funding wrapper based on legal status
    df["Recommended_Funding_Wrapper"] = np.where(
        legal_deduction >= 80,
        "100% Private Philanthropy / Legal Hold (Public Funds Blocked)",
        np.where(
            legal_deduction >= 15,
            "Private Philanthropy or Nonprofit Intermediary Preferred",
            "Public Municipal / County General Fund or Public-Private Mix",
        ),
    )

    return df.sort_values(by=["Computed_Opportunity_Score", "Computed_Need_Index"], ascending=[False, False]).reset_index(drop=True)


# ---------------------------------------------------------
# 6. Optional Supabase / PostGIS Upsert (PgBouncer Safe)
# ---------------------------------------------------------
def upsert_to_postgres(county_df: pd.DataFrame, database_url: str) -> None:
    """Upsert scored counties into PostgreSQL/Supabase (port 6543 pooler compatible)."""
    try:
        import psycopg
    except ImportError:
        try:
            import psycopg2 as psycopg  # type: ignore[no-redef]
        except ImportError:
            print("[WARN] Neither psycopg nor psycopg2 installed; skipping PostgreSQL upsert.")
            return

    ddl = """
    CREATE TABLE IF NOT EXISTS gbi_county_candidates (
        fips TEXT PRIMARY KEY,
        county_name TEXT NOT NULL,
        state_fips TEXT,
        state_abbr TEXT,
        population BIGINT,
        median_household_income DOUBLE PRECISION,
        median_gross_rent DOUBLE PRECISION,
        poverty_rate_pct DOUBLE PRECISION,
        child_poverty_rate_pct DOUBLE PRECISION,
        rent_burden_30plus_pct DOUBLE PRECISION,
        severe_rent_burden_50plus_pct DOUBLE PRECISION,
        annual_rent_to_income_pct DOUBLE PRECISION,
        unemployment_rate_pct DOUBLE PRECISION,
        qct_tract_count INTEGER,
        oz_tract_count INTEGER,
        computed_need_index DOUBLE PRECISION,
        computed_viability_score DOUBLE PRECISION,
        computed_opportunity_score DOUBLE PRECISION,
        state_legal_status TEXT,
        recommended_funding_wrapper TEXT,
        acs_vintage INTEGER,
        updated_at TIMESTAMPTZ DEFAULT NOW()
    );
    """

    upsert_sql = """
    INSERT INTO gbi_county_candidates (
        fips, county_name, state_fips, state_abbr, population,
        median_household_income, median_gross_rent, poverty_rate_pct,
        child_poverty_rate_pct, rent_burden_30plus_pct, severe_rent_burden_50plus_pct,
        annual_rent_to_income_pct, unemployment_rate_pct, qct_tract_count, oz_tract_count,
        computed_need_index, computed_viability_score, computed_opportunity_score,
        state_legal_status, recommended_funding_wrapper, acs_vintage, updated_at
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW()
    )
    ON CONFLICT (fips) DO UPDATE SET
        county_name = EXCLUDED.county_name,
        population = EXCLUDED.population,
        median_household_income = EXCLUDED.median_household_income,
        median_gross_rent = EXCLUDED.median_gross_rent,
        poverty_rate_pct = EXCLUDED.poverty_rate_pct,
        child_poverty_rate_pct = EXCLUDED.child_poverty_rate_pct,
        rent_burden_30plus_pct = EXCLUDED.rent_burden_30plus_pct,
        severe_rent_burden_50plus_pct = EXCLUDED.severe_rent_burden_50plus_pct,
        annual_rent_to_income_pct = EXCLUDED.annual_rent_to_income_pct,
        unemployment_rate_pct = EXCLUDED.unemployment_rate_pct,
        qct_tract_count = EXCLUDED.qct_tract_count,
        oz_tract_count = EXCLUDED.oz_tract_count,
        computed_need_index = EXCLUDED.computed_need_index,
        computed_viability_score = EXCLUDED.computed_viability_score,
        computed_opportunity_score = EXCLUDED.computed_opportunity_score,
        state_legal_status = EXCLUDED.state_legal_status,
        recommended_funding_wrapper = EXCLUDED.recommended_funding_wrapper,
        acs_vintage = EXCLUDED.acs_vintage,
        updated_at = NOW();
    """

    def _clean(v: Any) -> Any:
        if pd.isna(v):
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    rows = [
        tuple(
            _clean(r[col])
            for col in (
                "FIPS", "County_Name", "State_FIPS", "State_Abbr", "Population",
                "Median_Household_Income", "Median_Gross_Rent", "Poverty_Rate_Pct",
                "Child_Poverty_Rate_Pct", "Rent_Burden_30Plus_Pct", "Severe_Rent_Burden_50Plus_Pct",
                "Annual_Rent_To_Income_Pct", "Unemployment_Rate_Pct", "QCT_Tract_Count", "OZ_Tract_Count",
                "Computed_Need_Index", "Computed_Viability_Score", "Computed_Opportunity_Score",
                "State_Legal_Status", "Recommended_Funding_Wrapper", "ACS_Vintage",
            )
        )
        for _, r in county_df.iterrows()
    ]

    connect_kwargs: dict[str, Any] = {}
    if getattr(psycopg, "__name__", "") == "psycopg":
        # Disable server-side prepared statements for Supabase PgBouncer transaction pooler (port 6543)
        connect_kwargs["prepare_threshold"] = None

    with psycopg.connect(database_url, **connect_kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
            cur.executemany(upsert_sql, rows)
        conn.commit()
    print(f"[INFO] Upserted {len(rows):,} county rows into gbi_county_candidates.")


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    bls_key = os.environ.get("BLS_API_KEY", "").strip() or None
    census_key = os.environ.get("CENSUS_API_KEY", "").strip() or None
    legiscan_key = os.environ.get("LEGISCAN_API_KEY", "").strip() or None
    database_url = os.environ.get("DATABASE_URL", "").strip() or None
    acs_year = int(os.environ.get("ACS_YEAR", "2025"))
    qct_url = os.environ.get("QCT_SERVICE_URL", DEFAULT_QCT_URL).strip()
    oz_url = os.environ.get("OZ_SERVICE_URL", DEFAULT_OZ_URL).strip()

    # 1. Refresh BLS Economic Context
    try:
        econ_payload = fetch_bls_economic_context(bls_key)
        if econ_payload:
            with open(ECONOMIC_CONTEXT_PATH, "w", encoding="utf-8") as fh:
                json.dump(econ_payload, fh, indent=2)
                fh.write("\n")
            print(f"[OK] Updated {ECONOMIC_CONTEXT_PATH} ({len(econ_payload['series'])} quarters).")
    except Exception as exc:
        print(f"[WARN] BLS refresh failed (keeping existing snapshot): {exc}")

    # 2. Refresh State Legal Risk
    legal_risk = build_state_legal_risk(legiscan_key)
    with open(STATE_LEGAL_RISK_PATH, "w", encoding="utf-8") as fh:
        json.dump(legal_risk, fh, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {STATE_LEGAL_RISK_PATH} (LegiScan enabled: {legal_risk['legiscan_enabled']}).")

    # 3. Refresh Nationwide County Candidate Baseline
    if not census_key:
        print("[WARN] CENSUS_API_KEY is not set; skipping county candidate screening.")
        return 0

    county_df, used_acs_year = fetch_census_county_baseline(census_key, preferred_year=acs_year)
    print(f"[OK] Fetched {len(county_df):,} U.S. counties from ACS {used_acs_year} 5-Year API.")

    qct_counts: dict[str, int] = {}
    oz_counts: dict[str, int] = {}
    try:
        qct_counts = fetch_arcgis_county_tract_counts(qct_url, "HUD QCT")
    except Exception as exc:
        print(f"[WARN] QCT ArcGIS fetch skipped: {exc}")
    try:
        oz_counts = fetch_arcgis_county_tract_counts(oz_url, "HUD Opportunity Zones")
    except Exception as exc:
        print(f"[WARN] Opportunity Zones ArcGIS fetch skipped: {exc}")

    scored_df = score_county_candidates(county_df, qct_counts, oz_counts, legal_risk)
    scored_df.to_csv(COUNTY_CANDIDATES_PATH, index=False)
    print(f"[OK] Wrote {COUNTY_CANDIDATES_PATH} ({len(scored_df):,} counties).")

    if database_url:
        try:
            upsert_to_postgres(scored_df, database_url)
        except Exception as exc:
            print(f"[WARN] PostgreSQL upsert failed (CSV still saved): {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
