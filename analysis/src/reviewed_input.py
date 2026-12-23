"""Preserve reviewed values and derive the inputs needed by the analysis notebook."""

from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pycountry
from scipy import stats

from .data_cleaning import extract_validation_types
from .coding_review import (
    RECALL_REVIEW_CUTOFF_YEAR, RECALL_SEPARATE_SCOPE, TRAINING_COUNTRIES, TRAINING_FIELDS,
    TRAINING_FIELD_WITHHOLDINGS, TRAINING_FLAG_WITHHOLDINGS,
    VALIDATION_COUNTRIES, VALIDATION_SITE_LOWER_BOUNDS,
)

WORKBOOK_HASH = "d986c9b14a057fc72737334acc2f89a9c76e2bf8723363c3c44a10fc9620f572"
SID = "A1-Submission_Number"
COHORT = "AI/ML cohort disposition"
PENDING = "Retained (eligibility unresolved)"
K1 = "K1-Document_Quality"
K1_LEVELS = ["Opaque", "Sparse", "Moderate", "Rich"]
VALIDATION_NOTE = "Eligibility or validation note"
SCORE_COLS = ["J1_Score", "J2_Score", "J3_Score", "J4_Composite_Score"]
LIMITED_VALIDATION = {"K241665", "K242275", "K251455", "K251656", "K252539", "P010034"}


def load_reviewed(workbook):
    workbook = Path(workbook)
    assert sha256(workbook.read_bytes()).hexdigest() == WORKBOOK_HASH, "Workbook differs from the verified release"
    inventory = pd.read_excel(workbook, sheet_name="Inventory")
    analysis = pd.read_excel(workbook, sheet_name="Eligibility sensitivity")
    assert len(inventory) == inventory[SID].nunique() == 1295
    eligible = inventory.loc[inventory[COHORT].eq("Included")].reset_index(drop=True)
    pd.testing.assert_frame_equal(eligible, analysis, check_dtype=False)
    assert len(analysis) == analysis[SID].nunique() == 1265
    assert analysis["Published Year"].between(2001, 2026).all()
    return analysis, inventory


def reported(value):
    if pd.isna(value):
        return False
    return not bool(re.match(r"^(?:—|n\s*/?\s*a\b|nr\b|none\b|no\b|not\b|unknown\b|un(?:resolved|available)\b|$)", str(value).strip(), re.I))


def positive_flag(series):
    return series.astype("string").str.fullmatch(r"(?i)yes(?:\.|\s*[;–—-].*)?", na=False)


def training_demographics_flag(series, submissions):
    """Identify explicit affirmative flags attributable to training or development."""
    text = series.astype("string").str.strip()
    affirmative = text.str.match(r"(?i)^yes(?:$|[. ,;–—(-])", na=False)
    mixed_cohort = text.str.contains(r"(?i)pooled.*(?:validation|test)|without separate training",
                                    regex=True, na=False)
    return affirmative & ~mixed_cohort & ~submissions.isin(TRAINING_FLAG_WITHHOLDINGS)


def optional_flag(series):
    text = series.astype("string").str.strip()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[text.str.fullmatch(r"(?i)no(?:\.| for current submission|\s*[;–—-].*)?", na=False)] = 0
    result.loc[positive_flag(text)] = 1
    return result


def normalize_pathway(series):
    original = series.astype("string").str.strip()
    coarse = original.replace({"Traditional": "510(k)", "Special": "510(k)", "Abbreviated": "510(k)"})
    assert coarse.isin(["510(k)", "De Novo", "PMA"]).all()
    return coarse


COUNTRIES = {c.name.upper(): c.name.upper() for c in pycountry.countries}
COUNTRIES.update({c.official_name.upper(): c.name.upper() for c in pycountry.countries if hasattr(c, "official_name")})
COUNTRIES.update({
    "USA": "UNITED STATES", "US": "UNITED STATES", "U.S.": "UNITED STATES", "U.S.A.": "UNITED STATES",
    "UK": "UNITED KINGDOM", "U.K.": "UNITED KINGDOM", "NHS UK": "UNITED KINGDOM",
    "HOLLAND": "NETHERLANDS", "KOREA, REPUBLIC OF": "SOUTH KOREA", "REPUBLIC OF KOREA": "SOUTH KOREA",
    "SOUTH KOREA": "SOUTH KOREA", "KOREA": "SOUTH KOREA", "TAIWAN": "TAIWAN",
    "VIETNAM": "VIETNAM", "CZECH REPUBLIC": "CZECHIA", "TURKEY": "TURKEY",
})
COUNTRY_ISO = {c.name.upper(): c.alpha_3 for c in pycountry.countries}
COUNTRY_ISO.update({"SOUTH KOREA": "KOR", "TAIWAN": "TWN", "VIETNAM": "VNM", "TURKEY": "TUR"})
NAME_PATTERN = "|".join(re.escape(x) for x in sorted(COUNTRIES, key=len, reverse=True))
LOCATION_LIST = re.compile(rf"^(?P<place>{NAME_PATTERN})\s*(?:\s+only|\s*\([^)]*\)|\s*:\s*\d+|\s+\d+[\w %.,-]*)?$", re.I)
SIMPLE_SITE = re.compile(
    rf"^(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|multiple|several)\s+)?"
    rf"(?P<place>{NAME_PATTERN})\s+(?:(?:clinical|academic|community|independent|hospital|network|acquisition|academic/community)\s+)*"
    r"(?:site[s]?|center[s]?|centre[s]?|hospital[s]?)(?:\s+for standalone only)?\.?$", re.I
)


def named_countries(text):
    # Country-only entries and explicit counts, with no inference from geographic adjectives.
    if not reported(text):
        return []
    countries = set()
    for item in re.split(r"\s*(?:;|\band\b|,(?![^()]*\))|\|)\s*", str(text), flags=re.I):
        match = LOCATION_LIST.fullmatch(item.strip().rstrip("."))
        if match:
            countries.add(COUNTRIES[match["place"].upper()])
    return sorted(countries)


def validation_countries(value):
    text = str(value).strip()
    if re.search(r"(?i)\b(indeterminate|unestablished|unresolved|not established|not linked|combined heading|"
                 r"parent (?:study|trial)|predicate|training only|patient (?:region|location))\b", text):
        return []
    section = re.search(r"(?i)\bCountr(?:y|ies)\s*:\s*(.*?)(?:\s*;\s*Types?\s*:|$)", text)
    if section:
        return named_countries(section[1])
    match = SIMPLE_SITE.fullmatch(text)
    return [COUNTRIES[match["place"].upper()]] if match else []


def sponsor_country(value):
    match = re.match(r"(?i)\s*(?:HQ|Applicant(?:/submitter)?|Submitter|Sponsor)\s*:\s*([^;]+)", str(value))
    found = named_countries(match[1]) if match else []
    return found[0] if len(found) == 1 else "NR"


def participant_size(value):
    # Restrict to one clearly identified participant-level cohort. Do not pool units or cohorts.
    text = str(value)
    if re.search(r"(?i)\b(?:unresolved|unknown|not established|at least|approximately|up to|"
                 r"overlap|distinct cohorts|separate cohort|collected|recruit|exclu\w*)\b", text):
        return np.nan
    matched = list(re.finditer(r"(?i)(?<![\d\u2013-])\b([1-9][0-9,]*)\s+(?:patients?|participants?|subjects?|volunteers?)\b", text))
    if len(matched) != 1:
        return np.nan
    return float(matched[0][1].replace(",", ""))


def predicate_id(value):
    text = str(value).strip()
    ids = set(re.findall(r"(?i)\b(?:K\d{6}|P\d{6}(?:/S\d+)?|DEN\d{6})\b", text))
    if len(ids) != 1 or re.search(r"(?i)references? as labeled|reference devices? only|no predicate", text):
        return None
    return ids.pop().upper()


def known_ancestor_chain(parent_map, submission):
    order, seen = [], {submission}
    while (parent := parent_map.get(submission)) and parent not in seen:
        order.append(parent)
        seen.add(parent)
        submission = parent
    return order


def reported_manufacturers(value):
    # Match explicit vendor names at token boundaries. Each device contributes once per vendor.
    patterns = {
        "GE": r"\b(?:GE(?: HEALTHCARE| MEDICAL SYSTEMS)?|GENERAL ELECTRIC)\b",
        "SIEMENS": r"\bSIEMENS\b", "PHILIPS": r"\bPHILIPS\b",
        "CANON/TOSHIBA": r"\b(?:CANON|TOSHIBA)\b",
        "FUJIFILM": r"\bFUJIFILM\b", "HITACHI": r"\bHITACHI\b", "UNITED IMAGING": r"\bUNITED IMAGING\b",
        "SAMSUNG": r"\bSAMSUNG\b", "HOLOGIC": r"\bHOLOGIC\b", "MINDRAY": r"\bMINDRAY\b",
    }
    text = str(value)
    if re.search(r"(?i)\b(predicate|training|compatib\w*|unconfirmed|not established|not exercise\w*)\b", text):
        return []
    return [vendor for vendor, pattern in patterns.items() if re.search(pattern, text, re.I)]


def recall_text(value):
    """Retain the whole recall field, including semicolon-delimited qualifiers."""
    block = str(value)
    match = re.search(r"(?i)\bRecall\s*:\s*(.*?)(?=(?:\s*[;.])?\s*(?:Third[ -]party|NCT(?: and Expedited)?|Expedited)\s*:|$)",
                      block, flags=re.S)
    return match[1].strip(" ;").upper() if match else "NR"


def recall_status(value, submission=""):
    text = recall_text(value)
    initial = text.split(";", 1)[0]
    years = [int(y) for y in re.findall(r"\bZ[-–]\d{3,5}[-–](20\d{2})\b", text)]
    if years and min(years) > RECALL_REVIEW_CUTOFF_YEAR:
        return "Indeterminate / unreported"
    uncertain = re.search(r"INDETERMINATE|UNESTABLISHED|UNRESOLVED|NOT ESTABLISHED|ADJ-0007|CHECK DATABASE|\bNR\b", text)
    if uncertain and submission not in RECALL_SEPARATE_SCOPE:
        return "Indeterminate / unreported"
    if re.search(r"\b(?:OUTSIDE|INAPPLICABLE|DOES NOT COVER|OUT OF SCOPE|EARLIER .*EXCLUDE)\b", initial):
        return "Outside cleared scope"
    if re.match(r"NO\b", initial):
        return "No match in scoped review"
    if re.match(r"YES\b", initial) or re.search(
        r"CONFIRMED|EXACT SUBMISSION|DIRECTLY (?:LISTS|LINKS|APPLIES|REFERENCE)|"
        r"\bAPPLIES TO (?:LISTED|SPECIFIED)|\bLISTS (?:K\d{6}|RAYSTATION)|"
        r"\bK\d{6}\b.*\bSPECIFIED UNITS",
        initial,
    ):
        return "Confirmed applicable"
    return "Indeterminate / unreported"


def site_limits(value):
    """Returns lower and upper bounds for explicit structured numeric values."""
    text = str(value).strip().replace("–", "-")
    if match := re.fullmatch(r"(\d+)(?:\.0+|\.|\s*\(single.site\))?", text, re.I):
        return (int(match[1]),) * 2
    if match := re.fullmatch(r"(\d+)\s*-\s*(\d+)", text):
        return int(match[1]), int(match[2])
    if match := re.fullmatch(r"(\d+)\s*\+(?:\s+.*|\s*\(.*\))?", text):
        return int(match[1]), np.inf
    if match := re.fullmatch(r">\s*(\d+)", text):
        return int(match[1])+1, np.inf
    return np.nan, np.nan


def add_reviewed_variables(df, inventory):
    df = df.rename(columns={"Published Year": "Published_Year"}).copy()
    df["Pathway_original"] = df["Pathway"]
    df["Pathway"] = normalize_pathway(df["Pathway"])
    raw_numeric_sites = df["D2_Sites_Numeric"].copy()
    for col in ["Published_Year", *SCORE_COLS, "D2_Sites_Numeric", "F1_Manufacturer_Count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    base_scores = df[SCORE_COLS[:3]].sum(axis=1, min_count=3)
    assert base_scores.equals(df[SCORE_COLS[-1]].astype(base_scores.dtype))
    df["K1_ordered"] = df[K1].where(df[K1].isin(K1_LEVELS))
    evidence_ambiguous = df[COHORT].eq(PENDING) | df[SID].isin(LIMITED_VALIDATION) | df["Score status"].eq("Withheld")
    df["Evidence_limit"] = evidence_ambiguous
    df["Sponsor_Country"] = df["B4-Company_Country_and_Market"].map(sponsor_country)
    # Keep the old variable inside the notebook for plots using documented submitter or HQ country.
    df["HQ_Country"] = df["Sponsor_Country"]
    df["Train_Countries_Set"] = [
        sorted(set(named_countries(value)) | TRAINING_COUNTRIES.get(sid, set()))
        for sid, value in zip(df[SID], df["C1d-Training_Data_Countries"], strict=True)
    ]
    df["Val_Countries_Set"] = [
        [] if restricted else sorted(set(validation_countries(value)) | VALIDATION_COUNTRIES.get(sid, set()))
        for sid, restricted, value in zip(df[SID], evidence_ambiguous, df["D3-Validation_Sites_Detail"], strict=True)
    ]
    df["Val_Types_Clean"] = df["D3-Validation_Sites_Detail"].map(extract_validation_types).where(~evidence_ambiguous, "NR")
    df["Validation_participants"] = df["D1-Study_Design_and_Size"].map(participant_size).where(~evidence_ambiguous)
    vendors = df["F1-Scanner_Manufacturers"].map(reported_manufacturers)
    df["Named_test_manufacturers"] = [
        names if score > 0 and not restricted else []
        for names, score, restricted in zip(vendors, df["J3_Score"], evidence_ambiguous, strict=True)
    ]
    df["Recall_Flag"] = [recall_status(value, sid) for sid, value in zip(df[SID], df["H3-Regulatory_Flags"], strict=True)]
    df["Has_PCCP"] = optional_flag(df["H2-PCCP_Filed"])
    df["Recall_raw"] = df["H3-Regulatory_Flags"].map(recall_text)
    df["Clinical_Task"] = df["B2-Clinical_Task_and_Role"].astype("string").str.split(r"[;│]", n=1).str[0].fillna("NR")
    df["Decision_Date"] = pd.to_datetime(df["A3-Decision_Date"], format="mixed", errors="coerce")
    # A reviewed count is usable for a threshold check. Only explicit single sites
    # or known categorized intervals are classified where numerical count is missing.
    site_text = df["D2-Number_of_Validation_Sites"]
    bounds = []
    for sid, raw, text, restricted in zip(df[SID], raw_numeric_sites, site_text, evidence_ambiguous, strict=True):
        exact_or_bound = site_limits(raw) if not pd.isna(raw) else (np.nan, np.nan)
        if np.isnan(exact_or_bound[0]):
            exact_or_bound = site_limits(text)
        explicit = VALIDATION_SITE_LOWER_BOUNDS.get(sid)
        if explicit is not None and np.isnan(exact_or_bound[0]):
            exact_or_bound = (explicit, np.inf)
        bounds.append((np.nan, np.nan) if restricted else exact_or_bound)
    df["Validation_Site_Lower"], df["Validation_Site_Upper"] = map(np.asarray, zip(*bounds, strict=True))
    lower, upper = df["Validation_Site_Lower"], df["Validation_Site_Upper"]
    df["Single_Site_Flag"] = np.select([lower.eq(1) & upper.eq(1), lower.gt(1)], [1., 0.], default=np.nan)
    df["Multi_Site_Flag"] = np.select([lower.ge(4), upper.lt(4)], [1., 0.], default=np.nan)
    parent_map = dict(zip(inventory[SID], inventory["H1-Predicate_Chain"].map(predicate_id), strict=True))
    predicate_years = dict(zip(inventory[SID], inventory["Published Year"], strict=True))
    df["Predicate_Chain_Depth"] = df[SID].apply(lambda sid: len(known_ancestor_chain(parent_map, sid)))
    df["Predicate_Age"] = df["Published_Year"] - df[SID].map(parent_map).map(predicate_years)
    df["Predicate_Age"] = df["Predicate_Age"].where(df["Predicate_Age"].ge(0))
    return df, parent_map, predicate_years


def reporting_indicators(df, fields):
    validated = {"E1-Val_Age": "E1_Reported", "E2-Val_Sex": "E2_Reported",
                 "E3-Val_Race": "E3_Reported", "E4-Val_BMI": "E4_Reported"}
    flags = pd.DataFrame({
        label: positive_flag(df[validated[field]]) if field in validated else df[field].map(reported)
        for label, field in fields.items()
    })
    for i, field in enumerate(TRAINING_FIELDS):
        excluded = {sid for sid, columns in TRAINING_FIELD_WITHHOLDINGS.items() if i in columns}
        for label, source_field in fields.items():
            if source_field == field:
                flags.loc[df[SID].isin(excluded), label] = False
    return flags


def reporting_tests(df, group, indicators, seed=41095):
    rows = []
    for label in indicators:
        table = pd.crosstab(df[group], indicators[label])
        if table.shape[0] < 2 or table.shape[1] < 2:
            rows.append({"field": label, "n": int(table.to_numpy().sum()), "method": "Not estimable"})
            continue
        result = stats.chi2_contingency(table, correction=False)
        method = "Pearson chi-square"
        if result.expected_freq.min() < 1 or (result.expected_freq < 5).mean() > .20:
            result = stats.chi2_contingency(
                table, correction=False, method=stats.MonteCarloMethod(n_resamples=19999, rng=np.random.default_rng(seed)),
            )
            method = "Monte Carlo conditional chi-square (19,999 draws)"
        rows.append({"field": label, "n": int(table.to_numpy().sum()), "statistic": result.statistic,
                     "p": result.pvalue, "method": method})
    result = pd.DataFrame(rows)
    if "p" in result:
        result["p_bonferroni"] = (result["p"] * len(indicators.columns)).clip(upper=1)
    return result
