"""Deterministic PDF evaluation extractor for GBI research reports (DBIP, CGIR, Stanford BIL).

Designed to live at `scripts/extract_eval_pdf.py`. Uses strict deterministic text extraction
(`pypdf`) and explicit regular expressions (zero generative AI guessing) to stage candidate
records matching `data/pilot_evaluations.json` with exact page numbers and verbatim quotes
for human PR audit before merging into production.

Usage:
    python scripts/extract_eval_pdf.py \
        --jurisdiction "Denver, CO (Basic Income Project)" \
        --source "https://example.org/dbip_year_one_report.pdf" \
        --evaluator "DU Center for Housing and Homelessness Research"
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import re
from typing import Any

import requests
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGING_DIR = os.path.join(BASE_DIR, "data", "staged_evaluations")

PATTERNS: dict[str, re.Pattern[str]] = {
    "study_design": re.compile(
        r"\b(randomized controlled trial|RCT|quasi-experimental|longitudinal cohort|control group)\b",
        re.IGNORECASE,
    ),
    "monthly_payment": re.compile(
        r"\$\s*([\d,]+)\s*(?:per month|a month|/mo(?:nth)?|monthly)\b",
        re.IGNORECASE,
    ),
    "lump_sum": re.compile(
        r"\$\s*([\d,]+)\s*(?:lump[- ]sum|initial payment|prenatal)\b",
        re.IGNORECASE,
    ),
    "duration_months": re.compile(
        r"\b(\d{1,2})[- ]month(?:s)?\s+(?:pilot|program|period|disbursement|duration|study)\b",
        re.IGNORECASE,
    ),
    "sample_size": re.compile(
        r"\b(\d{2,5})\s+(?:participants|recipients|individuals|households|families|mothers|youth)\b",
        re.IGNORECASE,
    ),
    "housing_finding": re.compile(
        r"[^.\n]*\b(?:housing stability|stably housed|housed|rent|homeless(?:ness)?)\b[^.\n]*\d+(?:\.\d+)?%[^.\n]*\.",
        re.IGNORECASE,
    ),
    "employment_finding": re.compile(
        r"[^.\n]*\b(?:full[- ]time employment|employed|workforce|employment rate)\b[^.\n]*\d+(?:\.\d+)?%[^.\n]*\.",
        re.IGNORECASE,
    ),
    "food_finding": re.compile(
        r"[^.\n]*\b(?:food insecurity|food security|groceries|nutrition)\b[^.\n]*\d+(?:\.\d+)?%[^.\n]*\.",
        re.IGNORECASE,
    ),
    "cost_savings_finding": re.compile(
        r"[^.\n]*\b(?:cost savings?|public costs?|healthcare costs?|shelter costs?|saved)\b[^.\n]*\$[\d,.]+[^.\n]*\.",
        re.IGNORECASE,
    ),
}


def load_pdf_pages(source: str) -> list[tuple[int, str]]:
    if source.lower().startswith(("http://", "https://")):
        resp = requests.get(source, timeout=60, headers={"User-Agent": "GBI-Eval-Extractor/1.0"})
        resp.raise_for_status()
        reader = PdfReader(io.BytesIO(resp.content))
    else:
        reader = PdfReader(source)

    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw)
        pages.append((idx, cleaned))
    return pages


def extract_candidate_record(
    pages: list[tuple[int, str]],
    jurisdiction: str,
    evaluator: str,
    report_url: str,
) -> dict[str, Any]:
    monthly_vals: list[int] = []
    lump_vals: list[int] = []
    durations: list[int] = []
    study_designs: set[str] = set()
    evidence_citations: dict[str, list[dict[str, Any]]] = {
        "housing_finding": [],
        "employment_finding": [],
        "food_finding": [],
        "cost_savings_finding": [],
    }

    for page_num, text in pages:
        for m in PATTERNS["study_design"].finditer(text):
            token = m.group(1).lower()
            study_designs.add("RCT" if "random" in token or token == "rct" else m.group(1))
        for m in PATTERNS["monthly_payment"].finditer(text):
            val = int(m.group(1).replace(",", ""))
            if 50 <= val <= 5000:
                monthly_vals.append(val)
        for m in PATTERNS["lump_sum"].finditer(text):
            val = int(m.group(1).replace(",", ""))
            if 500 <= val <= 25000:
                lump_vals.append(val)
        for m in PATTERNS["duration_months"].finditer(text):
            val = int(m.group(1))
            if 3 <= val <= 60:
                durations.append(val)

        for key in evidence_citations:
            if len(evidence_citations[key]) >= 5:
                continue
            for m in PATTERNS[key].finditer(text):
                snippet = re.sub(r"\s+", " ", m.group(0)).strip()
                if len(snippet) > 360:
                    snippet = snippet[:357] + "..."
                evidence_citations[key].append({"page": page_num, "excerpt": snippet})
                if len(evidence_citations[key]) >= 5:
                    break

    unique_monthly = sorted(set(monthly_vals))
    if "RCT" in study_designs:
        study_design: str | None = "RCT"
    elif study_designs:
        study_design = sorted(study_designs)[0]
    else:
        study_design = None

    return {
        "review_status": "PENDING_HUMAN_AUDIT",
        "extracted_at_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_pages_scanned": len(pages),
        "candidate_evaluation": {
            "jurisdiction": jurisdiction,
            "evaluator": evaluator,
            "study_design": study_design,
            "cohort_treatment": None,
            "cohort_control": None,
            "duration_months": max(set(durations), key=durations.count) if durations else None,
            "payment_structure": None,
            "monthly_usd_min": min(unique_monthly) if unique_monthly else None,
            "monthly_usd_max": max(unique_monthly) if unique_monthly else None,
            "lump_sum_usd": max(lump_vals) if lump_vals else 0,
            "metrics": {
                "full_time_employment_delta_pp": None,
                "housing_stability_pct": None,
                "food_insecurity_delta_pp": None,
                "income_volatility_cushion_pct": None,
                "food_spending_share_pct": None,
                "recidivism_rate_pct": None,
                "public_cost_offset_usd": None,
            },
            "spending_excludes_cash_transactions": None,
            "qualitative_findings": None,
            "report_url": report_url,
            "last_verified_date": datetime.date.today().isoformat(),
        },
        "detected_monthly_amounts_usd": unique_monthly,
        "evidence_citations": evidence_citations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage GBI evaluation metrics from a PDF report.",
    )
    parser.add_argument(
        "--jurisdiction",
        required=True,
        help="Jurisdiction key matching gbi_programs.json",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local PDF path or HTTPS PDF URL",
    )
    parser.add_argument(
        "--evaluator",
        default="Pending Verification",
        help="Evaluating research institution",
    )
    parser.add_argument(
        "--report-url",
        default="",
        help="Canonical public URL for report_url",
    )
    args = parser.parse_args()

    os.makedirs(STAGING_DIR, exist_ok=True)
    pages = load_pdf_pages(args.source)
    canonical_url = args.report_url or (args.source if args.source.startswith("http") else "")
    staged = extract_candidate_record(pages, args.jurisdiction, args.evaluator, canonical_url)

    slug = re.sub(r"[^a-z0-9]+", "_", args.jurisdiction.lower()).strip("_")
    out_path = os.path.join(STAGING_DIR, f"{slug}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(staged, fh, indent=2)
        fh.write("\n")

    print(f"[OK] Staged {len(pages)} pages -> {out_path}")
    print(
        "[NEXT] Audit excerpts in evidence_citations, add metrics, "
        "and merge into data/pilot_evaluations.json."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
