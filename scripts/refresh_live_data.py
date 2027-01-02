"""Automated live government data collector for the GBI Strategic Evaluation Engine.

Designed to live at `scripts/refresh_live_data.py` without modifying or breaking existing
Dash CI workflows. Reads ALL credentials strictly from environment variables / GitHub
Actions Secrets (never hardcode keys in source files).

Data Sources Integrated:
  1. BLS Public Data API v2 (`BLS_API_KEY`):
     - Refreshes `data/economic_context.json` (U.S. Unemployment LNS14000000 & CPI-U CUSR0000SA0).
  2. U.S. Census Bureau ACS 5-Year API (`CENSUS_API_KEY`, `ACS_YEAR`):
     - Screens all ~3,200+ U.S. counties for poverty, child poverty (S1701_C03_002E),
       median household income, median gross rent, rent burden (>=30% & >=50%), and
       civilian unemployment, with automatic fallback from `ACS_YEAR` (e.g., 2025) to 2024 on 404.
  3. HUD ArcGIS FeatureServers (`QCT_SERVICE_URL`, `OZ_SERVICE_URL` — public, no key needed):
     - Paginates Qualified Census Tracts and Opportunity Zones (`returnGeometry=false`)
       and aggregates distressed-tract counts per 5-digit county FIPS.
  4. CDC PLACES County Data, 2025 Release (Socrata Open Data API — public, no key needed):
     - Pulls county-level adult uninsured rate (`access2_crudeprev`), frequent mental distress
       (`mhlth_crudeprev`), and depression prevalence (`depression_crudeprev`) keyed on 5-digit FIPS
       from `https://data.cdc.gov/resource/i46a-9kgh.json` as contextual health indicators.
  5. LegiScan Public API (`LEGISCAN_API_KEY`, optional — 10,000 monthly query limit):
     - Strictly follows LegiScan API Crash Course compliance rules:
       * Checks `payload.get("status") == "OK"` before processing (handles `"ERROR"` cleanly).
       * Rate-limited to <= 1.6 req/sec (`time.sleep(0.6)`), strictly below 2 req/sec sustained limit.
       * Caches `bill_id` + 32-char `change_hash` in `data/state_legal_risk.json` to detect
         changes and avoid redundant bill fetches.
       * Enforces >= 1-hour freshness cooldown on identical `getSearch` queries.
       * Embeds mandatory Creative Commons Attribution 4.0 (LegiScan LLC) metadata & bill URLs.
  6. Optional Supabase / PostgreSQL Upsert (`DATABASE_URL`, omitted for CSV-only GBI deployments).

Outputs:
  - `data/economic_context.json`
  - `data/state_legal_risk.json`
  - `data/county_candidates.csv`
"""

from __future__ import annotations

import datetime
import json
import os
import re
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
MASTER_EXPANSION_PATH = os.path.join(DATA_DIR, "national_pilots_master.json")
PILOT_SYNC_REPORT_PATH = os.path.join(DATA_DIR, "pilot_directory_sync_report.json")
STANFORD_BIL_DASHBOARD_URL = "https://guaranteedincome.us/"

DEFAULT_QCT_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "QUALIFIED_CENSUS_TRACTS/FeatureServer/0/query"
)
DEFAULT_OZ_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "Opportunity_Zones/FeatureServer/13/query"
)
DEFAULT_CDC_PLACES_URL = "https://data.cdc.gov/resource/i46a-9kgh.json"

LEGISCAN_SEARCH_QUERY = (
    '"guaranteed basic income" OR "guaranteed income" OR "universal basic income"'
)
LEGISCAN_MIN_INTERVAL_SECONDS = 0.6  # <= 1.67 req/sec (strictly below 2 req/sec limit)
LEGISCAN_MAX_SEARCH_PAGES = 4  # Cap at 200 bills (4 queries max per run)
LEGISCAN_COOLDOWN_SECONDS = 3600  # Respect 1-hour minimum freshness window for identical getSearch

STATE_FIPS_TO_ABBR: dict[str, str] = {
    "01": "AL",
    "02": "AK",
    "04": "AZ",
    "05": "AR",
    "06": "CA",
    "08": "CO",
    "09": "CT",
    "10": "DE",
    "11": "DC",
    "12": "FL",
    "13": "GA",
    "15": "HI",
    "16": "ID",
    "17": "IL",
    "18": "IN",
    "19": "IA",
    "20": "KS",
    "21": "KY",
    "22": "LA",
    "23": "ME",
    "24": "MD",
    "25": "MA",
    "26": "MI",
    "27": "MN",
    "28": "MS",
    "29": "MO",
    "30": "MT",
    "31": "NE",
    "32": "NV",
    "33": "NH",
    "34": "NJ",
    "35": "NM",
    "36": "NY",
    "37": "NC",
    "38": "ND",
    "39": "OH",
    "40": "OK",
    "41": "OR",
    "42": "PA",
    "44": "RI",
    "45": "SC",
    "46": "SD",
    "47": "TN",
    "48": "TX",
    "49": "UT",
    "50": "VT",
    "51": "VA",
    "53": "WA",
    "54": "WV",
    "55": "WI",
    "56": "WY",
    "72": "PR",
}

BASELINE_STATE_LEGAL_RISK: dict[str, dict[str, Any]] = {
    "IA": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Iowa HF 2319 prohibits local guaranteed income programs.",
    },
    "SD": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "South Dakota enacted statutory restriction on local UBI/GBI.",
    },
    "ID": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Idaho enacted statutory restriction on local guaranteed income.",
    },
    "AR": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Arkansas enacted statutory restriction on municipal GBI.",
    },
    "TX": {
        "status": "Active Litigation / Injunction",
        "deduction": 80,
        "note": "Texas AG & Supreme Court gift-clause challenges halted public pilots.",
    },
    "MO": {
        "status": "State Scrutiny / Preemption Risk",
        "deduction": 20,
        "note": "Recurring state preemption proposals targeting municipal cash pilots.",
    },
    "AL": {
        "status": "State Opposition Risk",
        "deduction": 20,
        "note": "Hostile state environment for public cash; private philanthropy preferred.",
    },
    "SC": {
        "status": "Preemption Risk",
        "deduction": 18,
        "note": "State-level legislative scrutiny on municipal unconditional cash.",
    },
    "NC": {
        "status": "Preemption Risk",
        "deduction": 20,
        "note": "Dillon's Rule constraints require careful statutory framing.",
    },
    "GA": {
        "status": "State Opposition Risk",
        "deduction": 15,
        "note": "Private philanthropic models bypass state restrictions.",
    },
    "FL": {
        "status": "State Opposition Risk",
        "deduction": 15,
        "note": "Private nonprofit models bypass state preemption scrutiny.",
    },
    "MS": {
        "status": "Preemption Risk",
        "deduction": 15,
        "note": "Private philanthropic funding structure recommended.",
    },
    "VA": {
        "status": "Dillon's Rule Scrutiny",
        "deduction": 10,
        "note": "Dillon's Rule authority check needed for public municipal funds.",
    },
    "PA": {
        "status": "Moderate Regulatory Friction",
        "deduction": 8,
        "note": "Requires state TANF/SNAP benefit waiver coordination.",
    },
    "MD": {
        "status": "Low Preemption Risk",
        "deduction": 5,
        "note": "Requires state public-benefit disregard verification.",
    },
}

HTTP_TIMEOUT = 45
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "GBI-Strategic-Evaluation-Engine/2.1"})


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

    cpi_yoy_monthly: dict[tuple[int, int], float] = {}
    for (yr, mo), val in monthly["CUSR0000SA0"].items():
        prev = monthly["CUSR0000SA0"].get((yr - 1, mo))
        if prev and prev > 0:
            cpi_yoy_monthly[(yr, mo)] = ((val - prev) / prev) * 100.0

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
            "last_refreshed_utc": datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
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
def _fetch_census_table(
    year: int, dataset_path: str, variables: list[str], api_key: str
) -> pd.DataFrame:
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


def fetch_census_county_baseline(
    api_key: str, preferred_year: int = 2025
) -> tuple[pd.DataFrame, int]:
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
                print(
                    f"[INFO] ACS {candidate_year} 5-year not yet published (404); trying {candidate_year - 1}..."
                )
                continue
            raise

    if detail_df is None:
        raise RuntimeError(
            "Could not retrieve Census ACS 5-Year detailed table for any fallback year."
        )

    subject_df = _fetch_census_table(used_year, "acs/acs5/subject", subject_vars, api_key)
    merged = detail_df.merge(subject_df[["FIPS", "S1701_C03_002E"]], on="FIPS", how="left")

    for col in [*detail_vars, *subject_vars]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        merged.loc[merged[col] < 0, col] = np.nan

    merged["State_FIPS"] = merged["state"].str.zfill(2)
    merged["State_Abbr"] = merged["State_FIPS"].map(STATE_FIPS_TO_ABBR)
    merged["Poverty_Rate_Pct"] = ((merged["B17001_002E"] / merged["B17001_001E"]) * 100.0).round(2)
    merged["Child_Poverty_Rate_Pct"] = merged["S1701_C03_002E"].round(2)
    merged["Rent_Burden_30Plus_Pct"] = (
        (
            (
                merged["B25070_007E"]
                + merged["B25070_008E"]
                + merged["B25070_009E"]
                + merged["B25070_010E"]
            )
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
def fetch_arcgis_county_tract_counts(
    service_url: str, label: str, page_size: int = 2000
) -> dict[str, int]:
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

    print(
        f"[INFO] {label}: aggregated {sum(counts.values()):,} tracts across {len(counts):,} counties."
    )
    return dict(counts)


def _extract_county_fips_from_attrs(attrs: dict[str, Any]) -> str | None:
    upper = {str(k).upper(): v for k, v in attrs.items() if v is not None}
    for key in ("GEOID", "GEOID10", "GEOID20", "TRACT", "FIPS", "STCNTY"):
        val = str(upper.get(key, "")).strip()
        digits = "".join(ch for ch in val if ch.isdigit())
        if len(digits) >= 5:
            return digits[:5]
    st_val = str(upper.get("STATE") or upper.get("STATEFP") or upper.get("STATEFP10") or "").strip()
    ct_val = str(
        upper.get("COUNTY") or upper.get("COUNTYFP") or upper.get("COUNTYFP10") or ""
    ).strip()
    if st_val.isdigit() and ct_val.isdigit():
        return st_val.zfill(2) + ct_val.zfill(3)
    return None


# ---------------------------------------------------------
# 4. CDC PLACES County Health Context Collector (Public Socrata API)
# ---------------------------------------------------------
def fetch_cdc_places_county_context(endpoint_url: str = DEFAULT_CDC_PLACES_URL) -> pd.DataFrame:
    """Fetch CDC PLACES 2025 county-level uninsured, mental distress, and depression prevalence."""
    params = {
        "$select": "countyfips,access2_crudeprev,mhlth_crudeprev,depression_crudeprev",
        "$limit": 5000,
    }
    resp = SESSION.get(endpoint_url, params=params, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame(
            columns=[
                "FIPS",
                "CDC_Uninsured_18_64_Pct",
                "CDC_Mental_Distress_Pct",
                "CDC_Depression_Pct",
            ]
        )

    cdc_df = pd.DataFrame(rows)
    cdc_df["FIPS"] = cdc_df["countyfips"].astype(str).str.strip().str.zfill(5)
    for src_col, dst_col in (
        ("access2_crudeprev", "CDC_Uninsured_18_64_Pct"),
        ("mhlth_crudeprev", "CDC_Mental_Distress_Pct"),
        ("depression_crudeprev", "CDC_Depression_Pct"),
    ):
        cdc_df[dst_col] = pd.to_numeric(cdc_df.get(src_col), errors="coerce").round(1)

    out = cdc_df[
        ["FIPS", "CDC_Uninsured_18_64_Pct", "CDC_Mental_Distress_Pct", "CDC_Depression_Pct"]
    ].drop_duplicates(subset=["FIPS"])
    print(f"[INFO] CDC PLACES 2025: loaded health context for {len(out):,} counties.")
    return out


# ---------------------------------------------------------
# 4B. HUD User FMR & Income Limits Collector (Optional HUD_API_TOKEN)
# ---------------------------------------------------------
def _normalize_county_key(name: str) -> str:
    cleaned = re.sub(r",.*$", "", str(name or "").strip().lower())
    cleaned = re.sub(
        r"\s+(county|parish|borough|census area|municipality|city and borough|city)$", "", cleaned
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_hud_area_counties(
    area_obj: dict[str, Any], state_abbr: str
) -> list[tuple[str | None, str | None]]:
    """Extract (fips5, normalized_county_name) keys from a HUD statedata county or metroarea record."""
    results: list[tuple[str | None, str | None]] = []
    raw_fips = str(area_obj.get("fips_code") or area_obj.get("code") or "").strip()
    digits = "".join(ch for ch in raw_fips if ch.isdigit())
    fips5 = digits[:5] if len(digits) >= 5 else None

    c_name = str(area_obj.get("county_name") or "").strip()
    if fips5 or c_name:
        results.append((fips5, _normalize_county_key(c_name) if c_name else None))

    # Metro areas list member counties in `counties_msa` (e.g., "Allegheny County, PA; Butler County, PA")
    msa_counties = str(area_obj.get("counties_msa") or "").strip()
    if msa_counties:
        for chunk in re.split(r"[;]", msa_counties):
            chunk = chunk.strip()
            if not chunk:
                continue
            chunk = re.sub(r"^and\s+", "", chunk, flags=re.IGNORECASE).strip()
            # Filter to counties belonging to the requested state if state suffix is present
            m_st = re.search(r",\s*([A-Z]{2})$", chunk)
            if m_st and m_st.group(1).upper() != state_abbr.upper():
                continue
            norm = _normalize_county_key(chunk)
            if norm:
                results.append((None, norm))
    return results


def fetch_hud_fmr_and_il(
    hud_api_token: str | None,
    state_abbrs: list[str],
) -> tuple[dict[str, dict[str, float]], dict[tuple[str, str], dict[str, float]]]:
    """Fetch HUD Fair Market Rents (1BR/2BR) and Income Limits (AMI/IL50/IL30) via statedata endpoints.

    Returns (by_fips5, by_state_and_county_name) lookup dicts so both non-metro counties (with FIPS)
    and metro counties (listed in `counties_msa`) match accurately.
    """
    by_fips: dict[str, dict[str, float]] = {}
    by_name: dict[tuple[str, str], dict[str, float]] = {}
    if not hud_api_token:
        return by_fips, by_name

    token = hud_api_token.strip()
    parts = token.split(".")
    if len(parts) != 3 or not token.startswith("eyJ") or len(parts[2]) < 150:
        print(
            "[WARN] HUD_API_TOKEN looks malformed or truncated (must be a complete 3-part RS256 JWT "
            "starting with lowercase 'eyJ'). Attempting request anyway..."
        )

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    def _merge(fips5: str | None, norm_name: str | None, st: str, vals: dict[str, float]) -> None:
        clean_vals = {k: v for k, v in vals.items() if v is not None}
        if not clean_vals:
            return
        if fips5:
            by_fips.setdefault(fips5, {}).update(clean_vals)
        if norm_name:
            by_name.setdefault((st, norm_name), {}).update(clean_vals)

    def _to_float(v: Any) -> float | None:
        if v is None:
            return None
        try:
            return float(str(v).replace(",", "").strip())
        except (TypeError, ValueError):
            return None

    states_ok = 0
    for st in sorted(set(state_abbrs)):
        # 1. Fair Market Rents (statedata)
        fmr_url = f"https://www.huduser.gov/hudapi/public/fmr/statedata/{st}"
        try:
            resp = SESSION.get(fmr_url, headers=headers, timeout=HTTP_TIMEOUT)
            if resp.status_code == 401:
                raise RuntimeError(
                    "HUD API returned 401 Unauthorized — check that HUD_API_TOKEN is complete and starts with lowercase 'eyJ'."
                )
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                for group_key in ("counties", "metroareas"):
                    items = data.get(group_key) or []
                    if not isinstance(items, list):
                        continue
                    for area in items:
                        if not isinstance(area, dict):
                            continue
                        vals = {
                            "HUD_FMR_1BR": _to_float(area.get("One-Bedroom")),
                            "HUD_FMR_2BR": _to_float(area.get("Two-Bedroom")),
                        }
                        for fips5, norm_name in _parse_hud_area_counties(area, st):
                            _merge(fips5, norm_name, st, vals)
                states_ok += 1
        except RuntimeError:
            raise
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] HUD FMR fetch skipped for {st}: {exc}")

        # 2. Income Limits (statedata)
        il_url = f"https://www.huduser.gov/hudapi/public/il/statedata/{st}"
        try:
            resp = SESSION.get(il_url, headers=headers, timeout=HTTP_TIMEOUT)
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                for group_key in ("counties", "metroareas"):
                    items = data.get(group_key) or []
                    if not isinstance(items, list):
                        continue
                    for area in items:
                        if not isinstance(area, dict):
                            continue
                        vlow = (
                            area.get("very_low") if isinstance(area.get("very_low"), dict) else {}
                        )
                        elow = (
                            area.get("extremely_low")
                            if isinstance(area.get("extremely_low"), dict)
                            else {}
                        )
                        vals = {
                            "HUD_AMI_Median": _to_float(area.get("median_income")),
                            "HUD_IL50_4Person": _to_float(vlow.get("il50_p4")),
                            "HUD_IL30_4Person": _to_float(elow.get("il30_p4")),
                        }
                        for fips5, norm_name in _parse_hud_area_counties(area, st):
                            _merge(fips5, norm_name, st, vals)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] HUD IL fetch skipped for {st}: {exc}")

        time.sleep(0.1)

    print(
        f"[INFO] HUD User FMR & IL: enriched {len(by_fips):,} FIPS entries and "
        f"{len(by_name):,} county-name entries across {states_ok} states."
    )
    return by_fips, by_name


# ---------------------------------------------------------
# 5. LegiScan Compliant State Legal Risk Collector
# ---------------------------------------------------------
def _load_existing_legal_risk(path: str = STATE_LEGAL_RISK_PATH) -> dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _is_within_legiscan_cooldown(existing: dict[str, Any], now_utc: datetime.datetime) -> bool:
    last_ts = existing.get("legiscan_last_query_utc")
    if not isinstance(last_ts, str) or not last_ts.strip():
        return False
    try:
        parsed = datetime.datetime.strptime(last_ts.strip(), "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.UTC
        )
        return (now_utc - parsed).total_seconds() < LEGISCAN_COOLDOWN_SECONDS
    except ValueError:
        return False


def build_state_legal_risk(
    legiscan_api_key: str | None,
    *,
    existing_path: str = STATE_LEGAL_RISK_PATH,
    force_legiscan: bool = False,
) -> dict[str, Any]:
    """Merge verified statutory baseline with compliant LegiScan getSearch polling & change_hash caching."""
    now_utc = datetime.datetime.now(datetime.UTC)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    existing = _load_existing_legal_risk(existing_path)

    # Respect 1-hour freshness cooldown on identical getSearch queries (LegiScan Crash Course rule)
    if (
        legiscan_api_key
        and not force_legiscan
        and existing.get("legiscan_enabled")
        and _is_within_legiscan_cooldown(existing, now_utc)
    ):
        print(
            "[INFO] LegiScan getSearch called < 1 hour ago; reusing cached data/state_legal_risk.json."
        )
        return existing

    # Build lookup of cached bill_id -> change_hash so we track hash deltas cleanly
    cached_hashes: dict[str, str] = {}
    for st_obj in (existing.get("states") or {}).values():
        if not isinstance(st_obj, dict):
            continue
        for b in st_obj.get("active_bills") or []:
            bid = b.get("bill_id")
            chash = b.get("change_hash")
            if bid is not None and isinstance(chash, str) and chash:
                cached_hashes[str(bid)] = chash

    states_map: dict[str, dict[str, Any]] = {}
    for abbr in sorted(set(STATE_FIPS_TO_ABBR.values())):
        base = BASELINE_STATE_LEGAL_RISK.get(
            abbr,
            {
                "status": "Neutral / No Known Ban",
                "deduction": 0,
                "note": "No statewide statutory ban recorded.",
            },
        )
        states_map[abbr] = {**base, "active_bills": []}

    queries_spent = 0
    bills_unchanged = 0
    bills_new_or_changed = 0
    legiscan_status = "disabled"

    if legiscan_api_key:
        url = "https://api.legiscan.com/"
        page = 1
        seen_bill_ids: set[str] = set()

        while page <= LEGISCAN_MAX_SEARCH_PAGES:
            params = {
                "key": legiscan_api_key,
                "op": "getSearch",
                "state": "ALL",
                "query": LEGISCAN_SEARCH_QUERY,
                "page": str(page),
            }
            resp = SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            queries_spent += 1

            # Mandatory Crash Course Rule: always check payload["status"] for "OK" or "ERROR"
            api_status = str(payload.get("status", "")).upper()
            if api_status != "OK":
                err_msg = (payload.get("alert") or {}).get("message") or payload
                raise RuntimeError(f"LegiScan API returned status={api_status!r}: {err_msg}")

            search_res = payload.get("searchresult") or {}
            summary = search_res.get("summary") if isinstance(search_res, dict) else {}
            page_total = int(summary.get("page_total", 1)) if isinstance(summary, dict) else 1

            for key, bill in search_res.items():
                if key == "summary" or not isinstance(bill, dict):
                    continue
                st_abbr = str(bill.get("state", "")).upper()
                if st_abbr not in states_map:
                    continue

                bill_id = bill.get("bill_id")
                bill_id_str = str(bill_id) if bill_id is not None else ""
                if bill_id_str and bill_id_str in seen_bill_ids:
                    continue
                if bill_id_str:
                    seen_bill_ids.add(bill_id_str)

                change_hash = str(bill.get("change_hash") or "")
                if bill_id_str and cached_hashes.get(bill_id_str) == change_hash and change_hash:
                    bills_unchanged += 1
                else:
                    bills_new_or_changed += 1

                title = str(bill.get("title", "")).strip()
                states_map[st_abbr]["active_bills"].append(
                    {
                        "bill_id": bill_id,
                        "bill_number": bill.get("bill_number"),
                        "title": title,
                        "last_action_date": bill.get("last_action_date"),
                        "last_action": bill.get("last_action"),
                        "change_hash": change_hash,
                        "url": bill.get("url"),
                    }
                )

                lower_title = title.lower()
                if (
                    any(w in lower_title for w in ("prohibit", "ban", "preempt", "bar "))
                    and states_map[st_abbr]["deduction"] < 20
                ):
                    states_map[st_abbr]["deduction"] = 20
                    states_map[st_abbr]["status"] = "Active Preemption Bill (LegiScan)"

            if page >= page_total:
                break
            page += 1
            # Mandatory Crash Course Rule: throttle <= 2 req/sec sustained
            time.sleep(LEGISCAN_MIN_INTERVAL_SECONDS)

        legiscan_status = "OK"
        print(
            f"[INFO] LegiScan getSearch OK: {queries_spent} query(ies) spent; "
            f"{bills_new_or_changed} new/changed bills, {bills_unchanged} unchanged via change_hash."
        )

    return {
        "last_refreshed_utc": now_iso,
        "legiscan_enabled": bool(legiscan_api_key),
        "legiscan_status": legiscan_status,
        "legiscan_last_query_utc": now_iso
        if legiscan_api_key
        else existing.get("legiscan_last_query_utc"),
        "legiscan_queries_spent_last_run": queries_spent,
        "attribution": {
            "provider": "LegiScan LLC",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "url": "https://legiscan.com/",
        },
        "states": states_map,
    }


# ---------------------------------------------------------
# 5B. Monthly Pilot Lifecycle Audit & Stanford BIL Monitor
# ---------------------------------------------------------
def _extract_year_end(timeline_text: str) -> int | None:
    if not timeline_text or "present" in timeline_text.lower():
        return None
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", timeline_text)]
    return max(years) if years else None


def monitor_pilot_directory_and_sbil(
    master_path: str = MASTER_EXPANSION_PATH,
    sbil_url: str = STANFORD_BIL_DASHBOARD_URL,
) -> dict[str, Any]:
    """Run monthly post-ARPA lifecycle audit and detect new Stanford BIL dashboard updates.

    Performs at most one lightweight GET against guaranteedincome.us to read its public
    'Data last updated <Month Year>' banner and pilot navigation slugs.
    """
    now_utc = datetime.datetime.now(datetime.UTC)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_year = now_utc.year

    sbil_last_updated: str | None = None
    sbil_pilot_slugs: list[str] = []
    sbil_status = "skipped"

    try:
        resp = SESSION.get(sbil_url, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        html = resp.text
        m_upd = re.search(
            r"Data\s+last\s+updated\s+([A-Za-z]+\s+\d{4})",
            html,
            flags=re.IGNORECASE,
        )
        if m_upd:
            sbil_last_updated = m_upd.group(1).strip()

        raw_hrefs = re.findall(r'href="/([a-z0-9-]+)/"', html)
        ignored = {
            "about",
            "in-the-news",
            "stories",
            "partners",
            "contact",
            "methodology",
            "faq",
            "press",
            "privacy",
            "terms",
        }
        sbil_pilot_slugs = sorted({slug for slug in raw_hrefs if slug not in ignored})
        sbil_status = "OK"
    except (requests.RequestException, ValueError, TypeError) as exc:
        print(f"[WARN] Stanford BIL dashboard check skipped: {exc}")
        sbil_status = f"error: {exc}"

    tracked_urls: set[str] = set()
    expired_active_flags: list[dict[str, str]] = []
    expanded_count = 0

    if os.path.exists(master_path):
        try:
            with open(master_path, encoding="utf-8") as fh:
                supp = json.load(fh)
            progs = supp.get("additional_programs", []) if isinstance(supp, dict) else []
            expanded_count = len(progs)
            for p in progs:
                if not isinstance(p, dict):
                    continue
                for u_key in ("Source_URL", "Eval_Link"):
                    u_val = str(p.get(u_key) or "").strip().lower()
                    if u_val:
                        tracked_urls.add(u_val)
                if str(p.get("Status", "")) == "Active Pilot":
                    end_yr = _extract_year_end(str(p.get("Timeline", "")))
                    if end_yr is not None and end_yr < today_year:
                        expired_active_flags.append(
                            {
                                "jurisdiction": str(p.get("Jurisdiction", "")),
                                "timeline": str(p.get("Timeline", "")),
                                "reason": f"Timeline ended in {end_yr}; review status -> Completed",
                            }
                        )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"[WARN] Could not audit {master_path}: {exc}")

    base_json_path = os.path.join(DATA_DIR, "gbi_programs.json")
    if os.path.exists(base_json_path):
        try:
            with open(base_json_path, encoding="utf-8") as fh:
                base_data = json.load(fh)
            for p in base_data.get("programs", []):
                if not isinstance(p, dict):
                    continue
                for u_key in ("Source_URL", "Eval_Link"):
                    u_val = str(p.get(u_key) or "").strip().lower()
                    if u_val:
                        tracked_urls.add(u_val)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    untracked_sbil_slugs = [
        slug
        for slug in sbil_pilot_slugs
        if not any(f"guaranteedincome.us/{slug}" in url for url in tracked_urls)
    ]

    return {
        "last_checked_utc": now_iso,
        "arpa_expenditure_deadline": "2026-12-31",
        "sbil_dashboard_status": sbil_status,
        "sbil_data_last_updated": sbil_last_updated,
        "sbil_discovered_pilot_slugs_count": len(sbil_pilot_slugs),
        "sbil_untracked_pilot_slugs": untracked_sbil_slugs,
        "expanded_programs_count": expanded_count,
        "expired_active_pilot_flags": expired_active_flags,
    }


# ---------------------------------------------------------
# 6. Deterministic County Scoring (Need, Viability, Opportunity)
# ---------------------------------------------------------
def score_county_candidates(
    county_df: pd.DataFrame,
    qct_counts: dict[str, int],
    oz_counts: dict[str, int],
    legal_risk: dict[str, Any],
    cdc_df: pd.DataFrame | None = None,
    hud_by_fips: dict[str, dict[str, float]] | None = None,
    hud_by_name: dict[tuple[str, str], dict[str, float]] | None = None,
) -> pd.DataFrame:
    df = county_df.copy()
    df["QCT_Tract_Count"] = df["FIPS"].map(qct_counts).fillna(0).astype(int)
    df["OZ_Tract_Count"] = df["FIPS"].map(oz_counts).fillna(0).astype(int)
    df["Distressed_Tract_Density_Per_100k"] = np.where(
        df["Population"].fillna(0) > 0,
        ((df["QCT_Tract_Count"] + df["OZ_Tract_Count"]) / df["Population"]) * 100_000.0,
        0.0,
    ).round(2)

    if cdc_df is not None and not cdc_df.empty:
        df = df.merge(cdc_df, on="FIPS", how="left")
    else:
        for col in ("CDC_Uninsured_18_64_Pct", "CDC_Mental_Distress_Pct", "CDC_Depression_Pct"):
            if col not in df.columns:
                df[col] = np.nan

    hud_cols = (
        "HUD_FMR_1BR",
        "HUD_FMR_2BR",
        "HUD_AMI_Median",
        "HUD_IL50_4Person",
        "HUD_IL30_4Person",
    )
    if hud_by_fips or hud_by_name:
        fips_map = hud_by_fips or {}
        name_map = hud_by_name or {}
        hud_rows = []
        for _, r in df.iterrows():
            f5 = str(r.get("FIPS", "")).strip()
            st_a = str(r.get("State_Abbr", "")).strip().upper()
            cname = _normalize_county_key(str(r.get("County_Name", "")))
            matched = fips_map.get(f5) or name_map.get((st_a, cname)) or {}
            hud_rows.append({col: matched.get(col, np.nan) for col in hud_cols})
        hud_df = pd.DataFrame(hud_rows, index=df.index)
        for col in hud_cols:
            df[col] = pd.to_numeric(hud_df[col], errors="coerce").round(0)
    else:
        for col in hud_cols:
            if col not in df.columns:
                df[col] = np.nan

    def _pct_rank(series: pd.Series) -> pd.Series:
        return series.rank(pct=True, na_option="bottom") * 100.0

    need_child_pov = _pct_rank(df["Child_Poverty_Rate_Pct"].fillna(df["Poverty_Rate_Pct"]))
    need_rent = _pct_rank(df["Severe_Rent_Burden_50Plus_Pct"].fillna(df["Rent_Burden_30Plus_Pct"]))
    need_unemp = _pct_rank(df["Unemployment_Rate_Pct"])
    need_tracts = _pct_rank(df["Distressed_Tract_Density_Per_100k"])

    df["Computed_Need_Index"] = (
        need_child_pov * 0.40 + need_rent * 0.30 + need_tracts * 0.15 + need_unemp * 0.15
    ).round(1)

    states_info = legal_risk.get("states", {})
    df["State_Legal_Status"] = df["State_Abbr"].map(
        lambda s: states_info.get(s, {}).get("status", "Neutral / No Known Ban")
    )
    df["State_Active_GBI_Bills"] = df["State_Abbr"].map(
        lambda s: len(states_info.get(s, {}).get("active_bills") or [])
    )
    legal_deduction = df["State_Abbr"].map(
        lambda s: float(states_info.get(s, {}).get("deduction", 0))
    )
    df["Computed_Viability_Score"] = (
        (100.0 - legal_deduction - 10.0).clip(lower=0.0, upper=100.0).round(1)
    )
    df["Computed_Opportunity_Score"] = (
        (df["Computed_Viability_Score"] * 0.60) + (df["Computed_Need_Index"] * 0.40)
    ).round(1)

    df["Recommended_Funding_Wrapper"] = np.where(
        legal_deduction >= 80,
        "100% Private Philanthropy / Legal Hold (Public Funds Blocked)",
        np.where(
            legal_deduction >= 15,
            "Private Philanthropy or Nonprofit Intermediary Preferred",
            "Public Municipal / County General Fund or Public-Private Mix",
        ),
    )

    return df.sort_values(
        by=["Computed_Opportunity_Score", "Computed_Need_Index"],
        ascending=[False, False],
    ).reset_index(drop=True)


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    bls_key = os.environ.get("BLS_API_KEY", "").strip() or None
    census_key = os.environ.get("CENSUS_API_KEY", "").strip() or None
    legiscan_key = os.environ.get("LEGISCAN_API_KEY", "").strip() or None
    hud_token = os.environ.get("HUD_API_TOKEN", "").strip() or None
    acs_year = int(os.environ.get("ACS_YEAR", "2025"))
    qct_url = os.environ.get("QCT_SERVICE_URL", DEFAULT_QCT_URL).strip()
    oz_url = os.environ.get("OZ_SERVICE_URL", DEFAULT_OZ_URL).strip()
    cdc_url = os.environ.get("CDC_PLACES_URL", DEFAULT_CDC_PLACES_URL).strip()

    # 1. Refresh BLS Economic Context
    try:
        econ_payload = fetch_bls_economic_context(bls_key)
        if econ_payload:
            with open(ECONOMIC_CONTEXT_PATH, "w", encoding="utf-8") as fh:
                json.dump(econ_payload, fh, indent=2)
                fh.write("\n")
            print(f"[OK] Updated {ECONOMIC_CONTEXT_PATH} ({len(econ_payload['series'])} quarters).")
    except (requests.RequestException, RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"[WARN] BLS refresh failed (keeping existing snapshot): {exc}")

    # 2. Refresh State Legal Risk (LegiScan compliant with change_hash & status checks)
    try:
        legal_risk = build_state_legal_risk(legiscan_key)
        with open(STATE_LEGAL_RISK_PATH, "w", encoding="utf-8") as fh:
            json.dump(legal_risk, fh, indent=2)
            fh.write("\n")
        print(
            f"[OK] Wrote {STATE_LEGAL_RISK_PATH} "
            f"(LegiScan={legal_risk['legiscan_status']}, queries={legal_risk['legiscan_queries_spent_last_run']})."
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"[WARN] LegiScan refresh failed (falling back to cached/baseline risk): {exc}")
        legal_risk = _load_existing_legal_risk() or build_state_legal_risk(None)

    # 3. Refresh Nationwide County Candidate Baseline
    if not census_key:
        print("[WARN] CENSUS_API_KEY is not set; skipping county candidate screening.")
        return 0

    county_df, used_acs_year = fetch_census_county_baseline(census_key, preferred_year=acs_year)
    print(f"[OK] Fetched {len(county_df):,} U.S. counties from ACS {used_acs_year} 5-Year API.")

    qct_counts: dict[str, int] = {}
    oz_counts: dict[str, int] = {}
    cdc_df: pd.DataFrame | None = None
    try:
        qct_counts = fetch_arcgis_county_tract_counts(qct_url, "HUD QCT")
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        print(f"[WARN] QCT ArcGIS fetch skipped: {exc}")
    try:
        oz_counts = fetch_arcgis_county_tract_counts(oz_url, "HUD Opportunity Zones")
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        print(f"[WARN] Opportunity Zones ArcGIS fetch skipped: {exc}")
    try:
        cdc_df = fetch_cdc_places_county_context(cdc_url)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        print(f"[WARN] CDC PLACES fetch skipped: {exc}")

    hud_by_fips: dict[str, dict[str, float]] = {}
    hud_by_name: dict[tuple[str, str], dict[str, float]] = {}
    if hud_token:
        try:
            avail_states = [s for s in county_df["State_Abbr"].dropna().unique().tolist() if s]
            hud_by_fips, hud_by_name = fetch_hud_fmr_and_il(hud_token, avail_states)
        except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            print(f"[WARN] HUD User FMR & IL fetch skipped: {exc}")

    scored_df = score_county_candidates(
        county_df,
        qct_counts,
        oz_counts,
        legal_risk,
        cdc_df=cdc_df,
        hud_by_fips=hud_by_fips,
        hud_by_name=hud_by_name,
    )
    scored_df.to_csv(COUNTY_CANDIDATES_PATH, index=False)
    print(f"[OK] Wrote {COUNTY_CANDIDATES_PATH} ({len(scored_df):,} counties).")

    # 4. Run monthly pilot-directory lifecycle audit & Stanford BIL update check
    try:
        sync_report = monitor_pilot_directory_and_sbil()
        with open(PILOT_SYNC_REPORT_PATH, "w", encoding="utf-8") as fh:
            json.dump(sync_report, fh, indent=2)
            fh.write("\n")
        print(
            f"[OK] Wrote {PILOT_SYNC_REPORT_PATH} "
            f"(SBIL={sync_report['sbil_dashboard_status']}, "
            f"untracked_slugs={len(sync_report['sbil_untracked_pilot_slugs'])}, "
            f"expired_flags={len(sync_report['expired_active_pilot_flags'])})."
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"[WARN] Pilot directory monitor skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
