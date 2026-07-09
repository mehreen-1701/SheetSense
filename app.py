"""
SheetSense — Spreadsheet data quality analyzer for operations teams.

Upload a CSV, review quality metrics and formatting issues, and download a cleaned file.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from rapidfuzz import fuzz, process

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SheetSense",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

FUZZY_MATCH_THRESHOLD = 85

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_csv(uploaded_file) -> pd.DataFrame:
    """Read an uploaded CSV file into a DataFrame."""
    return pd.read_csv(uploaded_file)


# ---------------------------------------------------------------------------
# Basic statistics
# ---------------------------------------------------------------------------


def count_missing_by_column(df: pd.DataFrame) -> pd.Series:
    """Return the number of missing values per column."""
    return df.isna().sum()


def count_empty_columns(df: pd.DataFrame) -> list[str]:
    """Return column names where every value is missing or blank."""
    empty: list[str] = []
    for col in df.columns:
        series = df[col]
        if series.isna().all():
            empty.append(col)
            continue
        if series.dtype == object:
            stripped = series.dropna().astype(str).str.strip()
            if stripped.empty or (stripped == "").all():
                empty.append(col)
    return empty


def count_exact_duplicates(df: pd.DataFrame) -> int:
    """Return the number of duplicate rows (excluding the first occurrence)."""
    return int(df.duplicated().sum())


def overall_missing_percentage(df: pd.DataFrame) -> float:
    """Return the percentage of cells that are missing or blank."""
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return 0.0

    missing_count = int(df.isna().sum().sum())
    for col in df.select_dtypes(include="object").columns:
        blank_cells = df[col].dropna().astype(str).str.strip().eq("").sum()
        missing_count += int(blank_cells)

    return round((missing_count / total_cells) * 100, 2)


# ---------------------------------------------------------------------------
# Formatting issue detection
# ---------------------------------------------------------------------------


def _text_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return non-null string values for a column."""
    return df[col].dropna().astype(str)


def detect_leading_trailing_spaces(df: pd.DataFrame) -> dict[str, int]:
    """Count values with leading or trailing whitespace per text column."""
    issues: dict[str, int] = {}
    for col in df.select_dtypes(include="object").columns:
        series = _text_series(df, col)
        count = int((series != series.str.strip()).sum())
        if count:
            issues[col] = count
    return issues


def detect_mixed_capitalisation(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """
    Detect columns where text values use inconsistent casing styles.

    Styles checked: ALL CAPS, Title Case, lowercase, and mixed/other.
    """
    issues: dict[str, dict[str, int]] = {}

    for col in df.select_dtypes(include="object").columns:
        series = _text_series(df, col).str.strip()
        series = series[series != ""]

        if series.empty:
            continue

        styles: dict[str, int] = {"UPPER": 0, "TITLE": 0, "LOWER": 0, "MIXED": 0}

        for value in series:
            if value.isupper():
                styles["UPPER"] += 1
            elif value.islower():
                styles["LOWER"] += 1
            elif value.istitle() or (len(value.split()) > 1 and all(w.istitle() for w in value.split())):
                styles["TITLE"] += 1
            else:
                styles["MIXED"] += 1

        active_styles = [k for k, v in styles.items() if v > 0]
        if len(active_styles) > 1:
            issues[col] = {k: v for k, v in styles.items() if v > 0}

    return issues


def detect_inconsistent_formatting(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Flag text columns with inconsistent separators or punctuation patterns.

    Examples: mixed use of commas vs semicolons, or inconsistent phone/date separators.
    """
    issues: dict[str, list[str]] = {}

    for col in df.select_dtypes(include="object").columns:
        series = _text_series(df, col).str.strip()
        series = series[series != ""]
        if len(series) < 2:
            continue

        notes: list[str] = []

        # Multiple consecutive spaces (beyond normal single spaces)
        multi_space = int(series.str.contains(r"  +", regex=True).sum())
        if multi_space:
            notes.append(f"{multi_space} value(s) contain multiple consecutive spaces")

        # Inconsistent delimiter usage within the column
        for pattern, label in [
            (r",", "commas"),
            (r";", "semicolons"),
            (r"\|", "pipes"),
            (r"/", "forward slashes"),
            (r"-", "hyphens"),
        ]:
            with_sep = series.str.contains(pattern, regex=True)
            if 0 < with_sep.sum() < len(series):
                notes.append(
                    f"Mixed use of {label} ({with_sep.sum()} of {len(series)} values)"
                )

        if notes:
            issues[col] = notes

    return issues


def collect_formatting_issues(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate all formatting checks into a single report."""
    return {
        "leading_trailing_spaces": detect_leading_trailing_spaces(df),
        "mixed_capitalisation": detect_mixed_capitalisation(df),
        "inconsistent_formatting": detect_inconsistent_formatting(df),
    }


def count_formatting_issue_cells(issues: dict[str, Any]) -> int:
    """Estimate total affected cells across formatting checks."""
    total = sum(issues["leading_trailing_spaces"].values())
    for style_counts in issues["mixed_capitalisation"].values():
        total += sum(style_counts.values()) - max(style_counts.values(), default=0)
    for notes in issues["inconsistent_formatting"].values():
        total += len(notes)
    return total


# ---------------------------------------------------------------------------
# Fuzzy duplicate detection (RapidFuzz)
# ---------------------------------------------------------------------------


def _row_signature(row: pd.Series) -> str:
    """Build a comparable string signature for a row."""
    parts = []
    for value in row:
        if pd.isna(value):
            parts.append("")
        else:
            parts.append(str(value).strip().lower())
    return " | ".join(parts)


def find_fuzzy_duplicates(
    df: pd.DataFrame,
    threshold: int = 85,
    max_rows: int = 500,
) -> list[dict[str, Any]]:
    """
    Find pairs of rows that are similar but not identical using RapidFuzz.

    For performance, analysis is limited to the first `max_rows` rows.
    """
    if len(df) < 2:
        return []

    work_df = df.head(max_rows).reset_index(drop=True)
    signatures = [_row_signature(work_df.iloc[i]) for i in range(len(work_df))]
    pairs: list[dict[str, Any]] = []

    for i, j in combinations(range(len(work_df)), 2):
        if signatures[i] == signatures[j]:
            continue

        score = fuzz.token_sort_ratio(signatures[i], signatures[j])
        if score >= threshold:
            pairs.append(
                {
                    "row_a": i + 1,
                    "row_b": j + 1,
                    "similarity": score,
                    "preview_a": signatures[i][:120],
                    "preview_b": signatures[j][:120],
                }
            )

    pairs.sort(key=lambda p: p["similarity"], reverse=True)
    return pairs[:50]


# ---------------------------------------------------------------------------
# Quality score
# ---------------------------------------------------------------------------


@dataclass
class QualityScoreResult:
    """Overall score plus transparent deduction breakdown."""

    score: int
    breakdown: list[dict[str, Any]]


def _dataset_penalty_context(df: pd.DataFrame) -> dict[str, float]:
    """Return dataset size context used to soften penalties on small files."""
    rows = max(len(df), 1)
    cols = max(len(df.columns), 1)
    softness = min(1.0, max(0.55, math.log10(rows + 9) / math.log10(209)))
    return {
        "rows": float(rows),
        "cols": float(cols),
        "total_cells": float(rows * cols),
        "softness": softness,
    }


def _add_score_penalty(
    score: float,
    breakdown: list[dict[str, Any]],
    category: str,
    raw_points: float,
    cap: float,
    softness: float,
) -> float:
    """Apply a size-adjusted penalty and record it in the breakdown."""
    deduction = min(cap, raw_points) * softness
    if deduction >= 0.5:
        breakdown.append({"Category": category, "Deduction": -int(round(deduction))})
        return score - deduction
    return score


def build_quality_score_breakdown(
    df: pd.DataFrame,
    missing_pct: float,
    exact_duplicates: int,
    empty_columns: list[str],
    formatting_issues: dict[str, Any],
    fuzzy_pairs: list[dict[str, Any]],
    validation_issues: list[dict[str, Any]] | None = None,
) -> QualityScoreResult:
    """Calculate the quality score and a line-by-line deduction breakdown."""
    validation_issues = validation_issues or []
    validation_summary = summarize_validation_issues(validation_issues)
    breakdown: list[dict[str, Any]] = []
    score = 100.0
    context = _dataset_penalty_context(df)
    rows = context["rows"]
    softness = context["softness"]

    dup_product_rows = sum(
        1 for issue in validation_issues if issue["Issue Type"] == "Duplicate Product ID"
    )
    if dup_product_rows:
        score = _add_score_penalty(
            score,
            breakdown,
            "Duplicate Product IDs",
            (dup_product_rows / rows) * 35,
            15,
            softness,
        )

    if exact_duplicates:
        score = _add_score_penalty(
            score,
            breakdown,
            "Duplicate Rows",
            (exact_duplicates / rows) * 30,
            10,
            softness,
        )

    negative_stock = validation_summary.get("Negative stock value", 0)
    if negative_stock:
        score = _add_score_penalty(
            score,
            breakdown,
            "Negative Stock",
            (negative_stock / rows) * 35,
            15,
            softness,
        )

    negative_price = validation_summary.get("Negative price", 0)
    if negative_price:
        score = _add_score_penalty(
            score,
            breakdown,
            "Negative Price",
            (negative_price / rows) * 28,
            12,
            softness,
        )

    dup_sku_rows = sum(1 for issue in validation_issues if issue["Issue Type"] == "Duplicate SKU")
    if dup_sku_rows:
        score = _add_score_penalty(
            score,
            breakdown,
            "Duplicate SKUs",
            (dup_sku_rows / rows) * 30,
            12,
            softness,
        )

    invalid_emails = validation_summary.get("Invalid email format", 0)
    if invalid_emails:
        score = _add_score_penalty(
            score,
            breakdown,
            "Invalid Emails",
            (invalid_emails / rows) * 22,
            8,
            softness,
        )

    missing_issues = sum(1 for issue in validation_issues if "Missing" in issue["Issue Type"])
    if missing_pct > 0 or missing_issues:
        score = _add_score_penalty(
            score,
            breakdown,
            "Missing Values",
            missing_pct * 0.22 + (missing_issues / rows) * 14,
            10,
            softness,
        )

    below_reorder = validation_summary.get("Stock below reorder level", 0)
    if below_reorder:
        score = _add_score_penalty(
            score,
            breakdown,
            "Below Reorder Level",
            (below_reorder / rows) * 22,
            8,
            softness,
        )

    fmt_cells = count_formatting_issue_cells(formatting_issues)
    if fmt_cells and context["total_cells"] > 0:
        fmt_rate = fmt_cells / context["total_cells"]
        score = _add_score_penalty(
            score,
            breakdown,
            "Formatting Issues",
            fmt_rate * 100 * 0.28,
            4,
            softness,
        )

    if fuzzy_pairs:
        score = _add_score_penalty(
            score,
            breakdown,
            "Potential Duplicates",
            (len(fuzzy_pairs) / rows) * 18,
            8,
            softness,
        )

    if empty_columns:
        score = _add_score_penalty(
            score,
            breakdown,
            "Empty Columns",
            (len(empty_columns) / max(context["cols"], 1)) * 18,
            5,
            softness,
        )

    final_score = max(0, min(100, int(round(score))))
    return QualityScoreResult(score=final_score, breakdown=breakdown)


def calculate_quality_score(
    df: pd.DataFrame,
    missing_pct: float,
    exact_duplicates: int,
    empty_columns: list[str],
    formatting_issues: dict[str, Any],
    fuzzy_pairs: list[dict[str, Any]],
    validation_issues: list[dict[str, Any]] | None = None,
) -> int:
    """Return the overall quality score from the transparent breakdown."""
    return build_quality_score_breakdown(
        df,
        missing_pct,
        exact_duplicates,
        empty_columns,
        formatting_issues,
        fuzzy_pairs,
        validation_issues,
    ).score


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------


def _find_column(df: pd.DataFrame, keywords: tuple[str, ...]) -> str | None:
    """Return the first column whose normalised name matches any keyword."""
    for col in df.columns:
        if _column_name_matches(col, keywords):
            return col
    return None


def _is_blank(value: Any) -> bool:
    """Return True when a value is missing or an empty string."""
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def _to_number(value: Any) -> float | None:
    """Convert a value to float, returning None when not numeric."""
    if _is_blank(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _append_validation_issue(
    issues: list[dict[str, Any]],
    *,
    issue_type: str,
    row_number: int,
    column: str,
    current_value: Any,
    why_it_matters: str,
    recommended_action: str,
    severity: str,
) -> None:
    """Append a single validation issue record."""
    display_value = "" if _is_blank(current_value) else current_value
    issues.append(
        {
            "Issue Type": issue_type,
            "Row": row_number,
            "Column": column,
            "Current Value": display_value,
            "Why It Matters": why_it_matters,
            "Recommended Action": recommended_action,
            "severity": severity,
        }
    )


def detect_validation_issues(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Detect business-rule validation issues such as negative stock,
    invalid emails, duplicate identifiers, and missing required fields.
    """
    issues: list[dict[str, Any]] = []

    stock_col = _find_column(df, ("stock", "quantity", "qty", "inventory"))
    reorder_col = _find_column(df, ("reorder", "min_stock", "minimum_stock"))
    price_col = _find_column(df, ("unit_price", "price", "cost"))
    product_id_col = _find_column(df, ("product_id", "productid"))
    sku_col = _find_column(df, ("sku",))
    email_cols = [col for col in df.columns if _is_email_column(col, df[col])]

    if stock_col:
        for idx, value in df[stock_col].items():
            numeric = _to_number(value)
            if numeric is not None and numeric < 0:
                _append_validation_issue(
                    issues,
                    issue_type="Negative stock value",
                    row_number=int(idx) + 1,
                    column=stock_col,
                    current_value=value,
                    why_it_matters="Stock cannot be below zero",
                    recommended_action="Check inventory count and correct the stock level",
                    severity="critical",
                )

    if price_col:
        for idx, value in df[price_col].items():
            numeric = _to_number(value)
            if numeric is not None and numeric < 0:
                _append_validation_issue(
                    issues,
                    issue_type="Negative price",
                    row_number=int(idx) + 1,
                    column=price_col,
                    current_value=value,
                    why_it_matters="Prices cannot be negative",
                    recommended_action="Verify pricing and update the unit price",
                    severity="critical",
                )

    if stock_col and reorder_col:
        for idx, row in df.iterrows():
            stock_val = _to_number(row[stock_col])
            reorder_val = _to_number(row[reorder_col])
            if stock_val is not None and reorder_val is not None and stock_val < reorder_val:
                _append_validation_issue(
                    issues,
                    issue_type="Stock below reorder level",
                    row_number=int(idx) + 1,
                    column=stock_col,
                    current_value=row[stock_col],
                    why_it_matters="Stock is below the reorder threshold — replenishment may be needed",
                    recommended_action="Review stock levels and place a reorder if required",
                    severity="warning",
                )

    for email_col in email_cols:
        for idx, value in df[email_col].items():
            if _is_blank(value):
                continue
            text = _normalize_whitespace(str(value))
            if not EMAIL_PATTERN.match(text):
                _append_validation_issue(
                    issues,
                    issue_type="Invalid email format",
                    row_number=int(idx) + 1,
                    column=email_col,
                    current_value=value,
                    why_it_matters="Invalid emails cannot be used for notifications or contact workflows",
                    recommended_action="Correct the email address format",
                    severity="critical",
                )

    if product_id_col:
        duplicated_ids = df[product_id_col][df[product_id_col].duplicated(keep=False)]
        for idx, value in duplicated_ids.items():
            _append_validation_issue(
                issues,
                issue_type="Duplicate Product ID",
                row_number=int(idx) + 1,
                column=product_id_col,
                current_value=value,
                why_it_matters="Duplicate product IDs break unique record matching and reporting",
                recommended_action="Assign a unique Product ID or merge duplicate records",
                severity="critical",
            )

    if sku_col:
        duplicated_skus = df[sku_col][df[sku_col].duplicated(keep=False)]
        for idx, value in duplicated_skus.items():
            if _is_blank(value):
                continue
            _append_validation_issue(
                issues,
                issue_type="Duplicate SKU",
                row_number=int(idx) + 1,
                column=sku_col,
                current_value=value,
                why_it_matters="Duplicate SKUs cause inventory and ordering conflicts",
                recommended_action="Use a unique SKU for each product variant",
                severity="critical",
            )

    for label, keywords in REQUIRED_IDENTIFIER_KEYWORDS.items():
        col = _find_column(df, keywords)
        if col is None:
            continue
        for idx, value in df[col].items():
            if _is_blank(value):
                _append_validation_issue(
                    issues,
                    issue_type=f"Missing required field ({label})",
                    row_number=int(idx) + 1,
                    column=col,
                    current_value=value,
                    why_it_matters=f"{label} is required for reliable product and supplier records",
                    recommended_action=f"Fill in the missing {label} value",
                    severity="critical",
                )

    # Flag missing stock, warehouse, and manager email explicitly when columns exist.
    warehouse_col = _find_column(df, ("warehouse", "location"))
    for col, label in [
        (stock_col, "Stock"),
        (warehouse_col, "Warehouse"),
        (email_cols[0] if email_cols else None, "Manager Email"),
    ]:
        if col is None:
            continue
        for idx, value in df[col].items():
            if _is_blank(value):
                issue_type = f"Missing {label}"
                if any(i["Row"] == int(idx) + 1 and i["Column"] == col for i in issues):
                    continue
                _append_validation_issue(
                    issues,
                    issue_type=issue_type,
                    row_number=int(idx) + 1,
                    column=col,
                    current_value=value,
                    why_it_matters=f"Missing {label.lower()} reduces operational visibility",
                    recommended_action=f"Provide the {label.lower()} value",
                    severity="warning",
                )

    return issues


def summarize_validation_issues(issues: list[dict[str, Any]]) -> dict[str, int]:
    """Return counts grouped by issue type for summaries and scoring."""
    summary: dict[str, int] = {}
    for issue in issues:
        key = issue["Issue Type"]
        summary[key] = summary.get(key, 0) + 1
    return summary


def severity_badge_label(severity: str) -> str:
    """Map internal severity to a display badge label."""
    mapping = {
        "critical": "Critical",
        "warning": "Warning",
        "info": "Information",
    }
    return mapping.get(severity, "Information")


def validation_issues_to_dataframe(issues: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert validation issues to a display DataFrame with severity badges."""
    if not issues:
        return pd.DataFrame(
            columns=[
                "Severity",
                "Issue Type",
                "Row",
                "Column",
                "Current Value",
                "Why It Matters",
                "Recommended Action",
            ]
        )
    display_rows = []
    for issue in issues:
        row = {k: v for k, v in issue.items() if k != "severity"}
        row["Severity"] = severity_badge_label(issue.get("severity", "info"))
        display_rows.append(row)
    columns = [
        "Severity",
        "Issue Type",
        "Row",
        "Column",
        "Current Value",
        "Why It Matters",
        "Recommended Action",
    ]
    return pd.DataFrame(display_rows)[columns]


def style_validation_dataframe(df: pd.DataFrame) -> Any:
    """Apply colour-coded severity badges to the validation table."""

    def _style_severity(value: str) -> str:
        if value == "Critical":
            return "background-color: #fef2f2; color: #dc2626; font-weight: 700"
        if value == "Warning":
            return "background-color: #fffbeb; color: #d97706; font-weight: 700"
        return "background-color: #eff6ff; color: #2563eb; font-weight: 700"

    if df.empty:
        return df
    return df.style.map(_style_severity, subset=["Severity"])


# ---------------------------------------------------------------------------
# Suggested fixes (review-only, never auto-applied)
# ---------------------------------------------------------------------------

SUGGESTED_FIX_COLUMN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Product Name": ("product_name", "productname"),
    "Supplier": ("supplier", "vendor"),
    "Category": ("category", "categories"),
}


def _suggested_fix_reason(column_label: str, current: str, suggested: str) -> str:
    """Return a human-readable reason for a suggested fix."""
    if current.lower() == suggested.lower():
        return "Possible capitalisation variant"
    if column_label == "Supplier":
        return "Possible supplier name variant"
    if fuzz.ratio(current.lower(), suggested.lower()) >= 85:
        return "Possible spelling mistake"
    return "Similar to an existing value"


def _similarity_score(left: str, right: str) -> float:
    """Compare two values case-insensitively for clustering and suggestions."""
    return float(fuzz.token_sort_ratio(left.lower(), right.lower()))


def _build_similarity_clusters(unique_values: list[str], threshold: int) -> list[list[str]]:
    """Group similar column values into clusters for canonical naming."""
    count = len(unique_values)
    if count < 2:
        return []

    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for left in range(count):
        for right in range(left + 1, count):
            if _similarity_score(unique_values[left], unique_values[right]) >= threshold:
                union(left, right)

    clusters: dict[int, list[str]] = {}
    for index in range(count):
        root = find(index)
        clusters.setdefault(root, []).append(unique_values[index])
    return list(clusters.values())


def _is_title_case_value(value: str) -> bool:
    """Return True when a value uses title-style capitalisation."""
    if not value or value.isupper():
        return False
    words = value.split()
    if len(words) > 1:
        return all(
            word[:1].isupper() and (len(word) == 1 or word[1:].islower())
            for word in words
            if word
        )
    return value[0].isupper() and (len(value) == 1 or value[1:].islower())


def _pick_cluster_canonical(
    cluster: list[str],
    value_counts: pd.Series,
    column_label: str,
) -> str:
    """Pick the preferred value within a cluster of similar names."""
    max_count = max(int(value_counts.get(value, 0)) for value in cluster)
    contenders = [value for value in cluster if int(value_counts.get(value, 0)) == max_count]
    if len(contenders) == 1:
        return contenders[0]

    if column_label == "Supplier":
        return min(contenders, key=lambda value: (value.count(" "), len(value), value.lower()))

    titled = [value for value in contenders if _is_title_case_value(value)]
    if len(titled) == 1:
        return titled[0]
    if len(titled) > 1:
        return min(titled, key=lambda value: value.lower())

    return min(contenders, key=lambda value: value.lower())


def _build_canonical_value_map(
    unique_values: list[str],
    value_counts: pd.Series,
    column_label: str,
    threshold: int,
) -> dict[str, str]:
    """Map each value to the canonical form used for review-only suggestions."""
    canonical_map = {value: value for value in unique_values}
    for cluster in _build_similarity_clusters(unique_values, threshold):
        if len(cluster) < 2:
            continue
        canonical = _pick_cluster_canonical(cluster, value_counts, column_label)
        for value in cluster:
            canonical_map[value] = canonical
    return canonical_map


def detect_suggested_fixes(df: pd.DataFrame, threshold: int = 82) -> list[dict[str, Any]]:
    """
    Detect possible misspellings and naming inconsistencies using RapidFuzz.

    Suggestions are recommendations only — they are never applied automatically.
    """
    suggestions: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str, str]] = set()

    for column_label, keywords in SUGGESTED_FIX_COLUMN_KEYWORDS.items():
        col = _find_column(df, keywords)
        if col is None:
            continue

        all_values = df[col].dropna().astype(str).str.strip()
        all_values = all_values[all_values != ""]
        if all_values.empty:
            continue

        value_counts = all_values.value_counts()
        unique_values = all_values.unique().tolist()
        canonical_map = _build_canonical_value_map(
            unique_values,
            value_counts,
            column_label,
            threshold,
        )

        for idx, raw in df[col].items():
            if _is_blank(raw):
                continue

            current = str(raw).strip()
            suggested = canonical_map.get(current, current)
            if suggested == current:
                continue

            score = _similarity_score(current, suggested)
            if score < threshold:
                continue

            key = (int(idx) + 1, col, current, suggested)
            if key in seen:
                continue
            seen.add(key)

            suggestions.append(
                {
                    "Row": int(idx) + 1,
                    "Column": col,
                    "Current Value": current,
                    "Suggested Value": suggested,
                    "Similarity %": round(float(score), 1),
                    "Reason": _suggested_fix_reason(column_label, current, suggested),
                }
            )

    suggestions.sort(key=lambda item: item["Similarity %"], reverse=True)
    return suggestions[:100]


# ---------------------------------------------------------------------------
# Plain-English summary
# ---------------------------------------------------------------------------


def generate_summary(
    df: pd.DataFrame,
    missing_pct: float,
    missing_by_col: pd.Series,
    exact_duplicates: int,
    empty_columns: list[str],
    formatting_issues: dict[str, Any],
    fuzzy_pairs: list[dict[str, Any]],
    quality_score: int,
) -> str:
    """Build a readable summary of the most important findings."""
    lines: list[str] = []

    if quality_score >= 90:
        lines.append(
            f"Overall, this spreadsheet is in good shape with a quality score of {quality_score}/100."
        )
    elif quality_score >= 70:
        lines.append(
            f"This spreadsheet has a fair quality score of {quality_score}/100, "
            "but several issues could be improved."
        )
    else:
        lines.append(
            f"This spreadsheet needs attention — the quality score is {quality_score}/100."
        )

    if missing_pct > 0:
        worst_col = missing_by_col.idxmax() if missing_by_col.max() > 0 else None
        lines.append(
            f"About {missing_pct}% of all cells are missing or blank."
            + (
                f" The column '{worst_col}' has the most gaps ({int(missing_by_col.max())} missing values)."
                if worst_col
                else ""
            )
        )

    if exact_duplicates:
        lines.append(
            f"There are {exact_duplicates} exact duplicate row(s) that should be removed "
            "to avoid double-counting records."
        )

    if empty_columns:
        cols = ", ".join(f"'{c}'" for c in empty_columns[:5])
        suffix = f" (and {len(empty_columns) - 5} more)" if len(empty_columns) > 5 else ""
        lines.append(f"The following column(s) are completely empty: {cols}{suffix}.")

    space_cols = formatting_issues["leading_trailing_spaces"]
    if space_cols:
        top = max(space_cols, key=space_cols.get)
        lines.append(
            f"Leading or trailing spaces were found in {sum(space_cols.values())} cell(s); "
            f"'{top}' is the most affected column."
        )

    cap_cols = formatting_issues["mixed_capitalisation"]
    if cap_cols:
        examples = ", ".join(f"'{c}'" for c in list(cap_cols.keys())[:3])
        lines.append(
            f"Mixed capitalisation detected in column(s) {examples}. "
            "Standardising case will make filtering and matching more reliable."
        )

    inconsistent = formatting_issues["inconsistent_formatting"]
    if inconsistent:
        examples = ", ".join(f"'{c}'" for c in list(inconsistent.keys())[:3])
        lines.append(
            f"Inconsistent text formatting found in {examples} — "
            "for example, mixed delimiters or extra spaces within values."
        )

    if fuzzy_pairs:
        best = fuzzy_pairs[0]
        lines.append(
            f"RapidFuzz found {len(fuzzy_pairs)} pair(s) of similar (but not identical) records. "
            f"The closest match is between rows {best['row_a']} and {best['row_b']} "
            f"({best['similarity']}% similar) — these may be accidental duplicates."
        )

    if (
        missing_pct == 0
        and exact_duplicates == 0
        and not empty_columns
        and not space_cols
        and not cap_cols
        and not inconsistent
        and not fuzzy_pairs
    ):
        lines.append("No major data quality issues were detected.")

    return " ".join(lines)


# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------

EMAIL_COLUMN_KEYWORDS = ("email", "e-mail", "e_mail")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

REQUIRED_IDENTIFIER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Product ID": ("product_id", "productid"),
    "Product Name": ("product_name", "productname"),
    "SKU": ("sku",),
    "Supplier": ("supplier", "vendor"),
}


@dataclass
class CleaningResult:
    """Outcome of cleaning a DataFrame, including per-cell change tracking."""

    cleaned_df: pd.DataFrame
    change_mask: pd.DataFrame
    changes_by_column: dict[str, int]
    change_types_by_column: dict[str, dict[str, int]]
    change_log: list[dict[str, Any]] = field(default_factory=list)
    duplicate_rows_removed: int = 0
    removed_duplicate_rows: list[int] = field(default_factory=list)
    original_row_numbers: list[int] = field(default_factory=list)
    total_cell_changes: int = 0


def _column_name_matches(col: str, keywords: tuple[str, ...]) -> bool:
    """Return True when a normalised column name contains any keyword."""
    normalised = col.lower().replace("-", "_").replace(" ", "_")
    return any(keyword in normalised for keyword in keywords)


def _is_email_column(col: str, series: pd.Series) -> bool:
    """Detect email columns by name or by value pattern."""
    if _column_name_matches(col, EMAIL_COLUMN_KEYWORDS):
        return True

    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if sample.empty:
        return False

    email_like = sample.str.match(EMAIL_PATTERN).sum()
    return email_like / len(sample) >= 0.6


def _normalize_whitespace(value: str) -> str:
    """Trim edges and collapse repeated internal spaces."""
    return re.sub(r"\s+", " ", value.strip())


def _clean_text_value(value: Any, *, lowercase_email: bool) -> Any:
    """Clean a single text cell using safe automatic fixes only."""
    if pd.isna(value):
        return value

    text = str(value)
    if text.strip() == "":
        return text.strip()

    if lowercase_email:
        return _normalize_whitespace(text).lower()
    return _normalize_whitespace(text)


def _values_differ(original: Any, cleaned: Any) -> bool:
    """Return True when a cleaned value differs from the original."""
    if pd.isna(original) and pd.isna(cleaned):
        return False
    if pd.isna(original) or pd.isna(cleaned):
        return True
    return str(original) != str(cleaned)


def _classify_change(
    original: Any,
    cleaned: Any,
    *,
    is_email: bool,
) -> str:
    """Return a single accurate change label for a safely modified cell."""
    orig_text = "" if pd.isna(original) else str(original)
    clean_text = "" if pd.isna(cleaned) else str(cleaned)
    orig_norm = re.sub(r"\s+", " ", orig_text.strip())
    clean_norm = re.sub(r"\s+", " ", clean_text.strip())

    if is_email and orig_text != clean_text:
        if _normalize_whitespace(orig_text).lower() == clean_text:
            return "Email Normalisation"
        if orig_text.strip() == clean_text.strip() and orig_text != clean_text:
            return "Whitespace"
        if orig_norm != clean_norm:
            return "Spacing"
        return "Email Normalisation"
    if orig_text.strip() == clean_text.strip() and orig_text != clean_text:
        return "Whitespace"
    if orig_norm != clean_norm:
        return "Spacing"
    return "Whitespace"


def _quote_display_value(value: Any) -> str:
    """Wrap a value in quotes so leading/trailing whitespace is visible."""
    if pd.isna(value):
        return '"(blank)"'
    return f'"{value}"'


def _is_whitespace_only_change(original: Any, cleaned: Any) -> bool:
    """Return True when only invisible whitespace differs between two values."""
    if pd.isna(original) or pd.isna(cleaned):
        return False
    return str(original).strip() == str(cleaned).strip() and str(original) != str(cleaned)


def format_change_log_for_display(change_log: list[dict[str, Any]]) -> pd.DataFrame:
    """Format the change log with quoted before/after values for clarity."""
    if not change_log:
        return pd.DataFrame(columns=["Row", "Column", "Before", "After", "Change Type"])
    rows = [
        {
            "Row": entry["Row"],
            "Column": entry["Column"],
            "Before": _quote_display_value(entry["Before"]),
            "After": _quote_display_value(entry["After"]),
            "Change Type": entry["Change Type"],
        }
        for entry in change_log
    ]
    return pd.DataFrame(rows)


def style_change_log_dataframe(df: pd.DataFrame) -> Any:
    """Colour Before values red and After values green for easier scanning."""

    def _style_before(_value: str) -> str:
        return "background-color: #fef2f2; color: #991b1b; font-weight: 600"

    def _style_after(_value: str) -> str:
        return "background-color: #f0fdf4; color: #166534; font-weight: 600"

    if df.empty:
        return df
    return df.style.map(_style_before, subset=["Before"]).map(_style_after, subset=["After"])


def clean_dataframe_with_report(
    df: pd.DataFrame,
    formatting_issues: dict[str, Any] | None = None,
) -> CleaningResult:
    """
    Clean a DataFrame and record every cell-level change.

    Safe automatic fixes only:
    - Trim whitespace and collapse duplicate spaces (preserving capitalisation)
    - Lowercase email columns
    - Remove exact duplicate rows (first occurrence kept)
    """
    working = df.copy()
    change_mask = pd.DataFrame(False, index=working.index, columns=working.columns)
    changes_by_column: dict[str, int] = {col: 0 for col in working.columns}
    change_types_by_column: dict[str, dict[str, int]] = {
        col: {"Whitespace": 0, "Spacing": 0, "Email Normalisation": 0}
        for col in working.columns
    }
    change_log: list[dict[str, Any]] = []

    text_columns = working.select_dtypes(include="object").columns

    for col in text_columns:
        series = working[col]
        is_email = _is_email_column(col, series)

        cleaned_values = series.apply(
            lambda value: _clean_text_value(value, lowercase_email=is_email)
        )

        for row_idx, (original, cleaned) in zip(series.index, zip(series, cleaned_values)):
            if _values_differ(original, cleaned):
                change_type = _classify_change(original, cleaned, is_email=is_email)
                change_mask.at[row_idx, col] = True
                changes_by_column[col] += 1
                change_types_by_column[col][change_type] = (
                    change_types_by_column[col].get(change_type, 0) + 1
                )
                change_log.append(
                    {
                        "Row": int(row_idx) + 1,
                        "Column": col,
                        "Before": original,
                        "After": cleaned,
                        "Change Type": change_type,
                    }
                )

        working[col] = cleaned_values

    duplicate_mask = working.duplicated(keep="first")
    duplicate_rows_removed = int(duplicate_mask.sum())
    removed_duplicate_rows = [int(i) + 1 for i in working.index[duplicate_mask]]
    surviving_indices = working.index[~duplicate_mask]
    original_row_numbers = [int(i) + 1 for i in surviving_indices]
    cleaned_df = working.loc[surviving_indices].reset_index(drop=True)
    surviving_mask = change_mask.loc[surviving_indices].reset_index(drop=True)

    # Drop columns with zero changes from the summary for readability.
    changes_by_column = {col: count for col, count in changes_by_column.items() if count > 0}
    change_types_by_column = {
        col: {k: v for k, v in types.items() if v > 0}
        for col, types in change_types_by_column.items()
        if changes_by_column.get(col, 0) > 0
    }

    return CleaningResult(
        cleaned_df=cleaned_df,
        change_mask=surviving_mask,
        changes_by_column=changes_by_column,
        change_types_by_column=change_types_by_column,
        change_log=change_log,
        duplicate_rows_removed=duplicate_rows_removed,
        removed_duplicate_rows=removed_duplicate_rows,
        original_row_numbers=original_row_numbers,
        total_cell_changes=sum(changes_by_column.values()),
    )


def build_cleaning_summary_df(result: CleaningResult) -> pd.DataFrame:
    """Build a summary table of modifications per column."""
    rows: list[dict[str, Any]] = []

    for col, count in sorted(
        result.changes_by_column.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        type_counts = result.change_types_by_column.get(col, {})
        rows.append(
            {
                "Column": col,
                "Automatic Fixes Applied": count,
                "Whitespace": type_counts.get("Whitespace", 0),
                "Spacing": type_counts.get("Spacing", 0),
                "Email Normalisation": type_counts.get("Email Normalisation", 0),
            }
        )

    if result.duplicate_rows_removed:
        rows.append(
            {
                "Column": "Duplicate Removal",
                "Automatic Fixes Applied": result.duplicate_rows_removed,
                "Whitespace": 0,
                "Spacing": 0,
                "Email Normalisation": 0,
            }
        )

    if not rows:
        rows.append(
            {
                "Column": "(no changes needed)",
                "Automatic Fixes Applied": 0,
                "Whitespace": 0,
                "Spacing": 0,
                "Email Normalisation": 0,
            }
        )

    return pd.DataFrame(rows)


def build_highlight_preview(
    cleaned_df: pd.DataFrame,
    change_mask: pd.DataFrame,
    change_log: list[dict[str, Any]],
    original_row_numbers: list[int],
) -> pd.DataFrame:
    """Build a preview DataFrame with quoted before → after values for changed cells."""
    preview = cleaned_df.copy()
    changes_lookup = {
        (entry["Row"], entry["Column"]): entry
        for entry in change_log
        if entry["Column"] in preview.columns
    }

    for row_idx in preview.index:
        original_row_num = original_row_numbers[row_idx]
        for col in preview.columns:
            if col in change_mask.columns and bool(change_mask.at[row_idx, col]):
                entry = changes_lookup.get((original_row_num, col))
                if entry:
                    before = _quote_display_value(entry["Before"])
                    after = _quote_display_value(entry["After"])
                    preview.at[row_idx, col] = f"{before} → {after}"

    return preview


def build_highlight_display_df(
    cleaned_df: pd.DataFrame,
    change_mask: pd.DataFrame,
    change_log: list[dict[str, Any]],
    original_row_numbers: list[int],
) -> pd.DataFrame:
    """Build a display DataFrame for highlighted preview with visible whitespace markers."""
    display = cleaned_df.copy()
    changes_lookup = {
        (entry["Row"], entry["Column"]): entry
        for entry in change_log
        if entry["Column"] in display.columns
    }

    for row_idx in display.index:
        original_row_num = original_row_numbers[row_idx]
        for col in display.columns:
            if col in change_mask.columns and bool(change_mask.at[row_idx, col]):
                entry = changes_lookup.get((original_row_num, col))
                if not entry:
                    continue
                if _is_whitespace_only_change(entry["Before"], entry["After"]):
                    display.at[row_idx, col] = _quote_display_value(entry["After"])
                else:
                    display.at[row_idx, col] = entry["After"]

    return display


def style_changed_cells(df: pd.DataFrame, change_mask: pd.DataFrame) -> Any:
    """Return a Styler that highlights only genuinely changed cells."""

    def _highlight_column(col_series: pd.Series) -> list[str]:
        styles: list[str] = []
        col_name = col_series.name
        for row_idx in col_series.index:
            changed = (
                col_name in change_mask.columns
                and row_idx in change_mask.index
                and bool(change_mask.at[row_idx, col_name])
            )
            if changed:
                styles.append(
                    "background-color: #fef08a; color: #854d0e; font-weight: 600; "
                    "border: 1px solid #eab308"
                )
            else:
                styles.append("")
        return styles

    return df.style.apply(_highlight_column)


def build_audit_report_dataframe(
    quality_score: int,
    score_breakdown: list[dict[str, Any]],
    validation_issues: list[dict[str, Any]],
    suggested_fixes: list[dict[str, Any]],
    fuzzy_pairs: list[dict[str, Any]],
    change_log: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build a single CSV-friendly audit report across all findings."""
    columns = [
        "Report Area",
        "Issue Type",
        "Row",
        "Column",
        "Current Value",
        "Details",
        "Recommended Action",
    ]
    rows: list[dict[str, Any]] = []

    rows.append(
        {
            "Report Area": "Summary",
            "Issue Type": "Quality Score",
            "Row": "",
            "Column": "",
            "Current Value": f"{quality_score}/100",
            "Details": "Overall data quality score",
            "Recommended Action": "",
        }
    )

    for item in score_breakdown:
        rows.append(
            {
                "Report Area": "Quality Score Breakdown",
                "Issue Type": item["Category"],
                "Row": "",
                "Column": "",
                "Current Value": str(item["Deduction"]),
                "Details": "Points deducted from the quality score",
                "Recommended Action": "",
            }
        )

    for issue in validation_issues:
        rows.append(
            {
                "Report Area": "Validation",
                "Issue Type": issue.get("Issue Type", ""),
                "Row": issue.get("Row", ""),
                "Column": issue.get("Column", ""),
                "Current Value": issue.get("Current Value", ""),
                "Details": issue.get("Why It Matters", ""),
                "Recommended Action": issue.get("Recommended Action", ""),
            }
        )

    for fix in suggested_fixes:
        rows.append(
            {
                "Report Area": "Suggested Fixes",
                "Issue Type": fix.get("Reason", "Suggested fix"),
                "Row": fix.get("Row", ""),
                "Column": fix.get("Column", ""),
                "Current Value": fix.get("Current Value", ""),
                "Details": f"Suggested: {fix.get('Suggested Value', '')} "
                f"({fix.get('Similarity %', '')}% similarity)",
                "Recommended Action": "Review only — not applied automatically",
            }
        )

    for pair in fuzzy_pairs:
        rows.append(
            {
                "Report Area": "Similar Records",
                "Issue Type": "Potential duplicate",
                "Row": f"{pair.get('row_a', '')} / {pair.get('row_b', '')}",
                "Column": "",
                "Current Value": f"{pair.get('similarity', '')}%",
                "Details": f"{pair.get('preview_a', '')} | {pair.get('preview_b', '')}",
                "Recommended Action": "Review manually — not merged automatically",
            }
        )

    for change in change_log:
        rows.append(
            {
                "Report Area": "Automatic Cleaning",
                "Issue Type": change.get("Change Type", "Change"),
                "Row": change.get("Row", ""),
                "Column": change.get("Column", ""),
                "Current Value": change.get("Before", ""),
                "Details": f"After: {change.get('After', '')}",
                "Recommended Action": "Applied automatically in cleaned export",
            }
        )

    if len(rows) == 1:
        rows.append(
            {
                "Report Area": "Summary",
                "Issue Type": "Status",
                "Row": "",
                "Column": "",
                "Current Value": "No issues found",
                "Details": "The audit found no additional items to report",
                "Recommended Action": "",
            }
        )

    return pd.DataFrame(rows, columns=columns)


def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to CSV bytes for download."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------


def score_color(score: int) -> str:
    """Return a hex colour for the quality score badge."""
    if score >= 85:
        return "#16a34a"
    if score >= 60:
        return "#d97706"
    return "#dc2626"


def score_label(score: int) -> str:
    """Return a human-readable status label for the quality score."""
    if score >= 85:
        return "Healthy"
    if score >= 60:
        return "Needs Attention"
    return "At Risk"


def score_bg(score: int) -> str:
    """Return a subtle background tint for score-related UI."""
    if score >= 85:
        return "#f0fdf4"
    if score >= 60:
        return "#fffbeb"
    return "#fef2f2"


def inject_custom_css() -> None:
    """Inject global styles for a modern B2B SaaS dashboard look."""
    st.markdown(
        """
        <style>
            /* Hide default Streamlit header/footer clutter */
            #MainMenu {visibility: hidden;}
            [data-testid="stFooter"] {visibility: hidden;}

            /* Page background */
            .stApp {
                background:
                    radial-gradient(ellipse 80% 55% at 12% -8%, rgba(59, 130, 246, 0.12), transparent 55%),
                    radial-gradient(ellipse 65% 45% at 88% 2%, rgba(99, 102, 241, 0.09), transparent 50%),
                    linear-gradient(180deg, #eef2f7 0%, #f3f6fa 40%, #ffffff 100%);
            }

            /* Hero stage with soft background glows */
            .ss-hero-stage {
                position: relative;
                margin-bottom: 1.65rem;
                overflow: visible;
            }
            .ss-bg-blob {
                position: absolute;
                border-radius: 50%;
                filter: blur(80px);
                pointer-events: none;
                z-index: 0;
            }
            .ss-bg-blob-1 {
                width: 280px;
                height: 280px;
                background: rgba(59, 130, 246, 0.19);
                top: -60px;
                right: 10%;
            }
            .ss-bg-blob-2 {
                width: 200px;
                height: 200px;
                background: rgba(99, 102, 241, 0.14);
                bottom: -40px;
                left: 6%;
            }

            /* Hero */
            .ss-hero {
                position: relative;
                z-index: 1;
                background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1e40af 100%);
                border-radius: 18px;
                padding: 2.5rem 2.75rem;
                color: #ffffff;
                box-shadow: 0 8px 32px rgba(15, 23, 42, 0.14);
                border: 1px solid rgba(255, 255, 255, 0.08);
                overflow: hidden;
            }
            .ss-hero-inner {
                display: grid;
                grid-template-columns: 1.15fr 0.85fr;
                gap: 2rem;
                align-items: center;
            }
            @media (max-width: 900px) {
                .ss-hero-inner { grid-template-columns: 1fr; }
                .ss-hero-visual { display: none; }
            }
            .ss-hero-badge {
                display: inline-block;
                background: rgba(255,255,255,0.12);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 999px;
                padding: 0.25rem 0.85rem;
                font-size: 0.7rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                margin-bottom: 1.1rem;
                color: #bfdbfe;
            }
            .ss-hero h1 {
                font-size: 2.65rem;
                font-weight: 800;
                margin: 0 0 0.7rem 0;
                letter-spacing: -0.035em;
                line-height: 1.1;
                color: #ffffff;
            }
            .ss-hero-sub {
                font-size: 1.18rem;
                font-weight: 500;
                color: #93c5fd;
                margin: 0 0 1.05rem 0;
                letter-spacing: -0.01em;
            }
            .ss-hero-desc {
                font-size: 0.93rem;
                line-height: 1.7;
                color: #cbd5e1;
                margin: 0 0 1.4rem 0;
                max-width: 520px;
            }
            .ss-hero-badges {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin-bottom: 1.15rem;
            }
            .ss-hero-pill {
                display: inline-block;
                padding: 0.38rem 0.8rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 600;
                color: #dbeafe;
                background: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(191, 219, 254, 0.35);
            }
            .ss-hero-trust {
                font-size: 0.78rem;
                color: #94a3b8;
                margin: 0;
                letter-spacing: 0.01em;
            }
            .ss-hero-visual {
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .ss-hero-visual-frame {
                width: 100%;
                max-width: 330px;
                padding: 1.35rem 1.5rem;
                border-radius: 14px;
                background: linear-gradient(145deg, rgba(255,255,255,0.09) 0%, rgba(255,255,255,0.03) 100%);
                border: 1px solid rgba(255, 255, 255, 0.12);
                box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
            }
            .ss-hero-illustration {
                width: 100%;
                height: auto;
                display: block;
                opacity: 0.95;
            }

            /* Upload zone */
            .ss-upload-header {
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                width: 100%;
                margin-bottom: 1.15rem;
            }
            .ss-upload-header p {
                text-align: center !important;
                width: 100%;
            }
            .ss-upload-icon {
                width: 64px;
                height: 64px;
                margin: 0 auto 1rem;
                border-radius: 16px;
                background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
                border: 1px solid #bfdbfe;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .ss-upload-title {
                font-size: 1.2rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.45rem 0;
                letter-spacing: -0.02em;
            }
            .ss-upload-subtitle {
                font-size: 0.9rem;
                color: #64748b;
                margin: 0;
                line-height: 1.55;
                max-width: 480px;
                text-align: center !important;
            }
            .ss-upload-shell {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 16px;
                padding: 1.75rem 2rem 1.25rem;
                margin-bottom: 1.75rem;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
            }
            [data-testid="stVerticalBlockBorderWrapper"]:has(.ss-upload-header) {
                background: #ffffff !important;
                border: 1px solid #e2e8f0 !important;
                border-radius: 16px !important;
                padding: 2rem 2.25rem 1.5rem !important;
                margin-bottom: 1.75rem !important;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04) !important;
                transition: box-shadow 0.2s ease, border-color 0.2s ease;
            }
            [data-testid="stVerticalBlockBorderWrapper"]:has(.ss-upload-header) [data-testid="stMarkdown"]:has(.ss-upload-header) {
                width: 100%;
                margin-left: 0 !important;
                margin-right: 0 !important;
                padding-left: 0 !important;
                padding-right: 0 !important;
            }
            [data-testid="stVerticalBlockBorderWrapper"]:has(.ss-upload-header):hover {
                box-shadow: 0 6px 28px rgba(59, 130, 246, 0.08) !important;
                border-color: #cbd5e1 !important;
            }
            div[data-testid="stFileUploader"] {
                margin-top: 0.5rem;
            }
            div[data-testid="stFileUploader"] section {
                padding: 1.7rem 1.75rem !important;
                border: 2px dashed #cbd5e1 !important;
                border-radius: 12px !important;
                background: #f8fafc !important;
                transition: border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
            }
            div[data-testid="stFileUploader"] section:hover {
                border-color: #60a5fa !important;
                background: #f0f9ff !important;
                box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.08) !important;
            }
            div[data-testid="stFileUploader"] small {
                color: #64748b !important;
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: min(1400px, 100%);
                margin-left: auto;
                margin-right: auto;
                padding-left: 2.5rem;
                padding-right: 2.5rem;
            }

            /* Hide sidebar and reclaim full page width */
            section[data-testid="stSidebar"] {
                display: none !important;
                width: 0 !important;
                min-width: 0 !important;
            }
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="collapsedControl"] {
                display: none !important;
            }
            [data-testid="stAppViewContainer"] {
                margin-left: 0 !important;
                width: 100% !important;
                max-width: 100% !important;
            }
            [data-testid="stAppViewContainer"] > section.main {
                width: 100% !important;
                max-width: 100% !important;
            }
            [data-testid="stMain"] {
                width: 100% !important;
            }
            header[data-testid="stHeader"] {
                background: transparent;
            }

            @media (max-width: 768px) {
                .block-container {
                    padding-left: 1.25rem;
                    padding-right: 1.25rem;
                }
            }

            /* Metric cards */
            [data-testid="stHorizontalBlock"]:has(.ss-metric-card) {
                align-items: stretch !important;
            }
            [data-testid="stHorizontalBlock"]:has(.ss-metric-card) [data-testid="column"] {
                display: flex;
                flex-direction: column;
            }
            [data-testid="stHorizontalBlock"]:has(.ss-metric-card) [data-testid="column"] > div {
                flex: 1 1 auto;
                width: 100%;
                display: flex;
                flex-direction: column;
            }
            [data-testid="stHorizontalBlock"]:has(.ss-metric-card) [data-testid="stMarkdownContainer"],
            [data-testid="stHorizontalBlock"]:has(.ss-metric-card) [data-testid="stMarkdown"] {
                flex: 1 1 auto;
                width: 100%;
                display: flex;
                flex-direction: column;
            }
            .ss-metric-wrap {
                text-decoration: none;
                color: inherit;
                display: flex;
                flex-direction: column;
                flex: 1 1 auto;
                width: 100%;
                height: 100%;
            }
            .ss-metric-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.1rem 1.25rem;
                box-shadow: 0 1px 3px rgba(15,23,42,0.06);
                flex: 1 1 auto;
                width: 100%;
                height: 100%;
                display: flex;
                flex-direction: column;
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            }
            .ss-metric-card:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 20px rgba(30,64,175,0.12);
                border-color: #bfdbfe;
            }

            .ss-score-breakdown-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 0.45rem 0;
                border-bottom: 1px solid #f1f5f9;
                font-size: 0.85rem;
            }
            .ss-score-breakdown-row:last-child { border-bottom: none; }
            .ss-score-breakdown-label { color: #475569; }
            .ss-score-breakdown-deduction {
                color: #dc2626;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
            }
            .ss-score-breakdown-total {
                display: flex;
                justify-content: space-between;
                margin-top: 0.75rem;
                padding-top: 0.75rem;
                border-top: 1px solid #e2e8f0;
                font-size: 0.9rem;
                font-weight: 700;
                color: #0f172a;
            }

            .ss-exec-stat-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 0.75rem;
                margin: 0.75rem 0 1rem;
            }
            @media (max-width: 768px) {
                .ss-exec-stat-grid { grid-template-columns: 1fr; }
            }
            .ss-exec-stat {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 0.65rem 0.8rem;
            }
            .ss-exec-stat-label {
                font-size: 0.68rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #94a3b8;
            }
            .ss-exec-stat-value {
                font-size: 1.1rem;
                font-weight: 800;
                color: #0f172a;
                margin-top: 0.15rem;
            }
            .ss-metric-icon {
                font-size: 1.3rem;
                margin-bottom: 0.35rem;
            }
            .ss-metric-label {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #64748b;
                margin-bottom: 0.3rem;
                text-decoration: none;
            }
            .ss-metric-value {
                font-size: 1.75rem;
                font-weight: 800;
                color: #0f172a;
                line-height: 1.1;
                letter-spacing: -0.02em;
                text-decoration: none;
            }
            .ss-metric-value span {
                text-decoration: none;
            }
            .ss-metric-sub {
                font-size: 0.8rem;
                color: #94a3b8;
                margin-top: 0.25rem;
                min-height: 1.2rem;
                text-decoration: none;
            }

            /* Section headings */
            .ss-section-title {
                font-size: 1.2rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.01em;
                text-align: center;
            }
            .ss-section-sub {
                font-size: 0.875rem;
                color: #64748b;
                margin: 0 0 1rem 0;
                text-align: center;
            }
            .ss-subsection-title {
                font-size: 1rem;
                font-weight: 700;
                color: #0f172a;
                margin: 1rem 0 0.5rem 0;
            }

            /* Cards */
            .ss-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1rem;
                box-shadow: 0 1px 3px rgba(15,23,42,0.05);
            }
            .ss-card-title {
                font-size: 0.95rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.75rem 0;
            }

            /* Executive summary */
            .ss-status-badge {
                display: inline-block;
                padding: 0.3rem 0.85rem;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 700;
                margin-bottom: 1rem;
            }
            .ss-issue-item {
                padding: 0.55rem 0;
                border-bottom: 1px solid #f1f5f9;
                font-size: 0.9rem;
                color: #334155;
            }
            .ss-issue-item:last-child { border-bottom: none; }
            .ss-action-item {
                font-size: 0.875rem;
                color: #475569;
                padding: 0.35rem 0;
                line-height: 1.5;
            }

            /* Business impact */
            .ss-impact-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 1rem;
            }
            @media (max-width: 768px) {
                .ss-impact-grid { grid-template-columns: 1fr; }
            }
            .ss-impact-item {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 1.1rem 1.25rem;
            }
            .ss-impact-item h4 {
                font-size: 0.875rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.4rem 0;
            }
            .ss-impact-item p {
                font-size: 0.82rem;
                color: #64748b;
                margin: 0;
                line-height: 1.55;
            }
            .ss-impact-kpi-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 1rem;
            }
            @media (max-width: 768px) {
                .ss-impact-kpi-grid { grid-template-columns: 1fr; }
            }
            .ss-impact-kpi {
                background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 1.15rem 1.25rem;
                text-align: center;
            }
            .ss-impact-kpi-value {
                font-size: 1.65rem;
                font-weight: 800;
                color: #1e40af;
                letter-spacing: -0.02em;
                line-height: 1.1;
            }
            .ss-impact-kpi-label {
                font-size: 0.78rem;
                font-weight: 600;
                color: #64748b;
                margin-top: 0.35rem;
                line-height: 1.4;
            }
            .ss-impact-kpi-sub {
                font-size: 0.72rem;
                color: #94a3b8;
                margin-top: 0.25rem;
            }

            /* Hide Streamlit's decorative heading anchor icons in card titles */
            .ss-why-card a,
            .ss-impact-kpi a,
            .ss-impact-item a,
            .ss-card .ss-impact-kpi-label a {
                display: none !important;
                visibility: hidden !important;
                pointer-events: none !important;
            }

            /* Sticky section navigation */
            html {
                scroll-behavior: smooth;
            }
            .ss-section-anchor {
                display: block;
                height: 0;
                scroll-margin-top: 5.5rem;
            }
            #ss-overview,
            #ss-audit-report,
            #ss-suggested-fixes,
            #ss-cleaning,
            #ss-export {
                scroll-margin-top: 5.5rem;
            }
            .ss-sticky-nav-wrap {
                position: -webkit-sticky;
                position: sticky;
                top: 0;
                z-index: 1000;
                width: 100vw;
                margin-left: calc(50% - 50vw);
                margin-right: calc(50% - 50vw);
                padding: 0.65rem max(1.25rem, calc(50vw - 700px));
                background: rgba(248, 250, 252, 0.96);
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px);
                border-bottom: 1px solid #e2e8f0;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
                margin-bottom: 1.5rem;
            }
            .ss-sticky-nav {
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 0.35rem;
                flex-wrap: wrap;
                max-width: 1400px;
                margin: 0 auto;
            }
            a.ss-nav-link {
                display: inline-block;
                padding: 0.45rem 0.95rem;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 600;
                color: #475569;
                text-decoration: none;
                border: 1px solid transparent;
                transition: color 0.15s ease, background 0.15s ease;
            }
            a.ss-nav-link:hover {
                color: #1e40af;
                background: #f1f5f9;
            }
            a.ss-nav-link:focus-visible {
                outline: 2px solid #2563eb;
                outline-offset: 2px;
            }

            /* Ensure sticky nav works inside Streamlit's scroll container */
            section.main {
                overflow: visible !important;
            }

            /* Divider */
            .ss-divider {
                border: none;
                border-top: 1px solid #e2e8f0;
                margin: 2rem 0 1.5rem 0;
            }

            /* Upload zone hint */
            .ss-upload-hint {
                background: #eff6ff;
                border: 1px dashed #93c5fd;
                border-radius: 10px;
                padding: 1rem 1.25rem;
                font-size: 0.875rem;
                color: #1e40af;
                margin-top: 0.5rem;
            }

            /* Empty-state homepage sections */
            @keyframes ss-fade-in {
                from { opacity: 0; transform: translateY(10px); }
                to   { opacity: 1; transform: translateY(0); }
            }
            .ss-empty-section {
                opacity: 0;
                animation: ss-fade-in 0.45s ease forwards;
                margin-bottom: 2.75rem;
            }
            .ss-empty-section.ss-delay-1 { animation-delay: 0.08s; }
            .ss-empty-section.ss-delay-2 { animation-delay: 0.15s; }
            .ss-empty-section.ss-delay-3 { animation-delay: 0.22s; }
            .ss-empty-section.ss-delay-4 { animation-delay: 0.29s; }

            .ss-empty-heading {
                font-size: 1.05rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.35rem 0;
                letter-spacing: -0.015em;
            }
            .ss-empty-subheading {
                font-size: 0.84rem;
                color: #64748b;
                margin: 0 0 1.25rem 0;
                line-height: 1.5;
            }

            /* Trust / statistics row */
            .ss-trust-row {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 1rem;
                margin-bottom: 2.75rem;
                opacity: 0;
                animation: ss-fade-in 0.45s ease 0.02s forwards;
            }
            @media (max-width: 768px) {
                .ss-trust-row { grid-template-columns: 1fr; }
            }
            .ss-trust-card {
                text-align: center;
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.3rem 1.1rem;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            }
            .ss-trust-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
                border-color: #dbeafe;
            }
            .ss-trust-icon {
                width: 36px;
                height: 36px;
                margin: 0 auto 0.65rem;
                border-radius: 9px;
                background: #eff6ff;
                border: 1px solid #dbeafe;
                color: #2563eb;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .ss-trust-icon svg {
                width: 18px;
                height: 18px;
            }
            .ss-trust-value {
                font-size: 1.55rem;
                font-weight: 800;
                color: #1e40af;
                letter-spacing: -0.02em;
                line-height: 1.2;
            }
            .ss-trust-label {
                font-size: 0.8rem;
                font-weight: 600;
                color: #64748b;
                margin-top: 0.35rem;
            }

            /* Product stats row */
            .ss-product-stats {
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 0.9rem;
            }
            @media (max-width: 900px) {
                .ss-product-stats { grid-template-columns: repeat(2, 1fr); }
            }
            @media (max-width: 480px) {
                .ss-product-stats { grid-template-columns: 1fr; }
            }
            .ss-product-stat {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.05rem 1.15rem;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            }
            .ss-product-stat:hover {
                transform: translateY(-3px);
                box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
                border-color: #dbeafe;
            }
            .ss-product-stat-icon {
                font-size: 1rem;
                line-height: 1;
                margin-bottom: 0.55rem;
            }
            .ss-product-stat-title {
                font-size: 0.82rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.25rem 0;
                letter-spacing: -0.01em;
            }
            .ss-product-stat-desc {
                font-size: 0.76rem;
                color: #64748b;
                margin: 0;
                line-height: 1.45;
            }

            .ss-check-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 1rem;
            }
            @media (max-width: 900px) {
                .ss-check-grid { grid-template-columns: repeat(2, 1fr); }
            }
            @media (max-width: 560px) {
                .ss-check-grid { grid-template-columns: 1fr; }
            }
            .ss-check-card {
                display: flex;
                flex-direction: column;
                min-height: 172px;
                background: linear-gradient(#ffffff, #ffffff) padding-box,
                            linear-gradient(135deg, #e2e8f0 0%, #dbeafe 100%) border-box;
                border: 1px solid transparent;
                border-radius: 12px;
                padding: 1.35rem 1.3rem;
                box-shadow: 0 1px 3px rgba(15,23,42,0.04);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }
            .ss-check-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(30, 64, 175, 0.08);
            }
            .ss-check-card-icon {
                width: 52px;
                height: 52px;
                border-radius: 12px;
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 0.95rem;
                flex-shrink: 0;
            }
            .ss-check-card-icon svg {
                width: 22px;
                height: 22px;
            }
            .ss-check-card-icon.ss-icon-blue {
                background: #eff6ff;
                border: 1px solid #bfdbfe;
                color: #2563eb;
            }
            .ss-check-card-icon.ss-icon-amber {
                background: #fffbeb;
                border: 1px solid #fde68a;
                color: #d97706;
            }
            .ss-check-card-icon.ss-icon-violet {
                background: #f5f3ff;
                border: 1px solid #ddd6fe;
                color: #7c3aed;
            }
            .ss-check-card-icon.ss-icon-teal {
                background: #f0fdfa;
                border: 1px solid #99f6e4;
                color: #0d9488;
            }
            .ss-check-card-icon.ss-icon-indigo {
                background: #eef2ff;
                border: 1px solid #c7d2fe;
                color: #4f46e5;
            }
            .ss-check-card-icon.ss-icon-slate {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                color: #475569;
            }
            .ss-check-card-title {
                font-size: 0.9rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.45rem 0;
                letter-spacing: -0.01em;
            }
            .ss-check-card-desc {
                font-size: 0.8rem;
                color: #64748b;
                margin: 0;
                line-height: 1.5;
            }

            .ss-timeline {
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 0;
                flex-wrap: wrap;
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.35rem 1.5rem;
                box-shadow: 0 2px 8px rgba(15,23,42,0.04);
            }

            /* Product workflow */
            .ss-workflow-section {
                margin-bottom: 2.75rem;
                opacity: 0;
                animation: ss-fade-in 0.45s ease 0.04s forwards;
            }
            .ss-workflow {
                display: flex;
                align-items: stretch;
                justify-content: center;
                gap: 0.5rem;
                flex-wrap: wrap;
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                padding: 1.5rem 1.35rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            }
            .ss-workflow-step {
                flex: 1;
                min-width: 140px;
                text-align: center;
                padding: 0.75rem 0.85rem;
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            }
            .ss-workflow-step:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.06);
                border-color: #dbeafe;
            }
            .ss-workflow-num {
                width: 30px;
                height: 30px;
                margin: 0 auto 0.6rem;
                border-radius: 999px;
                background: #eff6ff;
                border: 1px solid #bfdbfe;
                color: #1d4ed8;
                font-size: 0.78rem;
                font-weight: 700;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .ss-workflow-label {
                font-size: 0.82rem;
                font-weight: 600;
                color: #0f172a;
                line-height: 1.35;
            }
            .ss-workflow-connector {
                display: flex;
                align-items: center;
                color: #94a3b8;
                font-size: 1.05rem;
                padding: 0 0.5rem;
                margin-top: 0.5rem;
                font-weight: 500;
            }
            .ss-workflow-connector::before {
                content: "→";
            }
            @media (max-width: 768px) {
                .ss-workflow { flex-direction: column; align-items: stretch; gap: 0.35rem; }
                .ss-workflow-step { min-width: unset; }
                .ss-workflow-connector {
                    justify-content: center;
                    margin: 0;
                    padding: 0.15rem 0;
                }
                .ss-workflow-connector::before {
                    content: "↓";
                }
            }

            /* Demo preview card */
            .ss-demo-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                padding: 1.35rem 1.5rem;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }
            .ss-demo-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
            }
            .ss-demo-label {
                font-size: 0.72rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #94a3b8;
                margin-bottom: 1rem;
            }
            .ss-demo-metrics {
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 0.85rem;
            }
            @media (max-width: 768px) {
                .ss-demo-metrics { grid-template-columns: repeat(2, 1fr); }
            }
            .ss-demo-metric {
                background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 0.85rem 1rem;
            }
            .ss-demo-metric-name {
                font-size: 0.68rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748b;
                margin-bottom: 0.3rem;
            }
            .ss-demo-metric-value {
                font-size: 1.35rem;
                font-weight: 800;
                color: #0f172a;
                letter-spacing: -0.02em;
            }
            .ss-demo-metric-value.accent {
                color: #1d4ed8;
            }
            .ss-demo-bar {
                margin-top: 1.1rem;
                height: 6px;
                background: #e2e8f0;
                border-radius: 999px;
                overflow: hidden;
            }
            .ss-demo-bar-fill {
                width: 79%;
                height: 100%;
                background: linear-gradient(90deg, #3b82f6, #60a5fa);
                border-radius: 999px;
            }
            .ss-timeline-step {
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                min-width: 120px;
            }
            .ss-timeline-icon {
                width: 40px;
                height: 40px;
                border-radius: 10px;
                background: #eff6ff;
                border: 1px solid #bfdbfe;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.1rem;
                margin-bottom: 0.45rem;
            }
            .ss-timeline-label {
                font-size: 0.82rem;
                font-weight: 600;
                color: #0f172a;
            }
            .ss-timeline-arrow {
                font-size: 1.1rem;
                color: #94a3b8;
                padding: 0 1rem;
                margin-bottom: 1.5rem;
            }
            @media (max-width: 560px) {
                .ss-timeline { flex-direction: column; gap: 0.5rem; }
                .ss-timeline-arrow { transform: rotate(90deg); padding: 0.25rem 0; margin-bottom: 0; }
            }

            .ss-why-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 0.85rem;
            }
            @media (max-width: 768px) {
                .ss-why-grid { grid-template-columns: 1fr; }
            }
            .ss-why-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 1.15rem 1.3rem;
                box-shadow: 0 1px 3px rgba(15,23,42,0.05);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }
            .ss-why-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(15,23,42,0.08);
            }
            .ss-why-card h4,
            .ss-why-card-title {
                font-size: 0.875rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.4rem 0;
            }
            .ss-why-card p {
                font-size: 0.78rem;
                color: #64748b;
                margin: 0;
                line-height: 1.5;
            }

            .ss-mock-wrap {
                position: relative;
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid #e2e8f0;
                box-shadow: 0 1px 3px rgba(15,23,42,0.05);
            }
            .ss-mock-dashboard {
                background: #ffffff;
                padding: 1.25rem 1.5rem 1.5rem;
                filter: blur(3px);
                opacity: 0.65;
                pointer-events: none;
                user-select: none;
            }
            .ss-mock-overlay {
                position: absolute;
                inset: 0;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                background: rgba(248,250,252,0.55);
            }
            .ss-mock-overlay-label {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 0.5rem 1rem;
                font-size: 0.82rem;
                font-weight: 600;
                color: #475569;
                box-shadow: 0 2px 8px rgba(15,23,42,0.06);
            }
            .ss-mock-metrics {
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 0.6rem;
                margin-bottom: 1rem;
            }
            @media (max-width: 768px) {
                .ss-mock-metrics { grid-template-columns: repeat(2, 1fr); }
            }
            .ss-mock-metric {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 0.65rem 0.75rem;
            }
            .ss-mock-metric-label {
                font-size: 0.65rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #94a3b8;
            }
            .ss-mock-metric-value {
                font-size: 1.1rem;
                font-weight: 800;
                color: #0f172a;
                margin-top: 0.15rem;
            }
            .ss-mock-bar-track {
                background: #e2e8f0;
                border-radius: 999px;
                height: 8px;
                margin-top: 0.75rem;
            }
            .ss-mock-bar-fill {
                background: #d97706;
                border-radius: 999px;
                height: 8px;
                width: 72%;
            }
            .ss-mock-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 0.72rem;
                margin-top: 0.75rem;
            }
            .ss-mock-table th {
                text-align: left;
                padding: 0.4rem 0.5rem;
                background: #f8fafc;
                color: #64748b;
                font-weight: 600;
                border-bottom: 1px solid #e2e8f0;
            }
            .ss-mock-table td {
                padding: 0.4rem 0.5rem;
                color: #475569;
                border-bottom: 1px solid #f1f5f9;
            }

            /* Subtle button hover brighten */
            .stDownloadButton button,
            .stButton > button {
                transition: filter 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease !important;
            }
            .stDownloadButton button:hover,
            .stButton > button:hover {
                filter: brightness(1.06) !important;
            }
            .stDownloadButton button:active,
            .stButton > button:active {
                transform: translateY(1px) !important;
            }

            /* Page footer */
            .ss-page-footer {
                margin-top: 32px;
                padding: 20px 0 16px;
                border-top: 1px solid #e2e8f0;
                text-align: center;
                width: 100%;
                visibility: visible !important;
                display: block !important;
            }
            .ss-page-footer-title {
                font-size: 0.95rem;
                font-weight: 600;
                color: #475569;
                margin: 0 0 0.4rem 0;
                letter-spacing: -0.01em;
            }
            .ss-page-footer-tagline {
                font-size: 0.84rem;
                font-weight: 500;
                color: #64748b;
                margin: 0 0 0.75rem 0;
                line-height: 1.5;
            }
            .ss-page-footer-meta {
                font-size: 0.7rem;
                font-weight: 400;
                color: #94a3b8;
                margin: 0;
                letter-spacing: 0.01em;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_navigation_script() -> None:
    """Install click-to-scroll navigation for the sticky nav and dashboard links."""
    components.html(
        """
        <script>
        (function () {
            const NAV_SECTIONS = [
                "ss-overview",
                "ss-audit-report",
                "ss-suggested-fixes",
                "ss-cleaning",
                "ss-export",
            ];
            const TAB_MAP = {
                "ss-missing-values": "Missing Values",
                "ss-duplicates": "Duplicates",
                "ss-similar-records": "Similar Records",
            };

            function resolveAppContext() {
                let candidate = window;
                for (let depth = 0; depth < 8; depth += 1) {
                    try {
                        const candidateDoc = candidate.document;
                        if (
                            candidateDoc.querySelector(".ss-sticky-nav") ||
                            candidateDoc.getElementById("ss-overview")
                        ) {
                            return { win: candidate, doc: candidateDoc };
                        }
                    } catch (error) {
                        break;
                    }
                    if (!candidate.parent || candidate.parent === candidate) {
                        break;
                    }
                    candidate = candidate.parent;
                }
                return { win: window.parent, doc: window.parent.document };
            }

            const context = resolveAppContext();
            const win = context.win;
            const doc = context.doc;

            if (doc.documentElement.dataset.ssNavInit === "1") {
                return;
            }
            doc.documentElement.dataset.ssNavInit = "1";

            function getNavOffset() {
                const navWrap = doc.querySelector(".ss-sticky-nav-wrap");
                return navWrap ? navWrap.offsetHeight + 16 : 80;
            }

            function activateAuditTab(sectionId) {
                const tabLabel = TAB_MAP[sectionId];
                if (!tabLabel) {
                    return;
                }
                const buttons = doc.querySelectorAll('button[data-baseweb="tab"]');
                for (const button of buttons) {
                    if ((button.innerText || "").includes(tabLabel)) {
                        button.click();
                        break;
                    }
                }
            }

            function scrollToSection(sectionId) {
                const target = doc.getElementById(sectionId);
                if (!target) {
                    return false;
                }

                activateAuditTab(sectionId);

                const offset = getNavOffset();
                try {
                    target.style.scrollMarginTop = offset + "px";
                    target.scrollIntoView({ behavior: "smooth", block: "start" });
                } catch (error) {
                    target.scrollIntoView(true);
                }

                return true;
            }

            function initKeyboardNav() {
                const nav = doc.querySelector(".ss-sticky-nav");
                if (!nav) {
                    return;
                }

                nav.addEventListener("keydown", function (event) {
                    const links = Array.from(nav.querySelectorAll("a.ss-nav-link"));
                    const index = links.indexOf(doc.activeElement);
                    if (index === -1) {
                        return;
                    }

                    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
                        event.preventDefault();
                        links[Math.min(index + 1, links.length - 1)].focus();
                    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
                        event.preventDefault();
                        links[Math.max(index - 1, 0)].focus();
                    }
                });
            }

            doc.addEventListener(
                "click",
                function (event) {
                    const navLink = event.target.closest("a.ss-nav-link");
                    if (navLink) {
                        event.preventDefault();
                        const sectionId = (navLink.getAttribute("href") || "")
                            .replace("#", "")
                            .trim();
                        scrollToSection(sectionId);
                        if (navLink.blur) {
                            navLink.blur();
                        }
                        return;
                    }
                },
                true
            );

            initKeyboardNav();
        })();
        </script>
        """,
        height=0,
    )


def render_hero() -> None:
    """Render the homepage hero section."""
    st.markdown(
        """
        <div class="ss-hero-stage">
            <div class="ss-bg-blob ss-bg-blob-1"></div>
            <div class="ss-bg-blob ss-bg-blob-2"></div>
            <div class="ss-hero">
                <div class="ss-hero-inner">
                    <div class="ss-hero-content">
                        <div class="ss-hero-badge">Operations Data Quality</div>
                        <h1>SheetSense</h1>
                        <p class="ss-hero-sub">Audit messy operational spreadsheets in seconds.</p>
                        <p class="ss-hero-desc">
                            Upload any CSV file to instantly detect duplicate records, missing values,
                            formatting inconsistencies, and data quality risks — then export a clean,
                            standardised dataset your team can trust.
                        </p>
                        <div class="ss-hero-badges">
                            <span class="ss-hero-pill">Safe automatic cleaning</span>
                            <span class="ss-hero-pill">Review-only suggestions</span>
                        </div>
                        <p class="ss-hero-trust">No sign-up required &bull; Your original CSV is never modified</p>
                    </div>
                    <div class="ss-hero-visual">
                        <div class="ss-hero-visual-frame">
                            <svg class="ss-hero-illustration" viewBox="0 0 240 200" fill="none"
                                 xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                            <rect x="24" y="28" width="56" height="56" rx="10"
                                  fill="rgba(96,165,250,0.35)" stroke="rgba(191,219,254,0.5)" stroke-width="1.5"/>
                            <rect x="92" y="28" width="56" height="56" rx="10"
                                  fill="rgba(59,130,246,0.55)" stroke="rgba(191,219,254,0.6)" stroke-width="1.5"/>
                            <rect x="160" y="28" width="56" height="56" rx="10"
                                  fill="rgba(96,165,250,0.25)" stroke="rgba(191,219,254,0.4)" stroke-width="1.5"/>
                            <rect x="24" y="96" width="56" height="56" rx="10"
                                  fill="rgba(59,130,246,0.4)" stroke="rgba(191,219,254,0.5)" stroke-width="1.5"/>
                            <rect x="92" y="96" width="56" height="56" rx="10"
                                  fill="rgba(37,99,235,0.65)" stroke="rgba(191,219,254,0.7)" stroke-width="1.5"/>
                            <rect x="160" y="96" width="56" height="56" rx="10"
                                  fill="rgba(96,165,250,0.3)" stroke="rgba(191,219,254,0.45)" stroke-width="1.5"/>
                            <path d="M108 52 L118 62 L138 42" stroke="#ffffff" stroke-width="3"
                                  stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
                            <circle cx="120" cy="124" r="6" fill="#ffffff" opacity="0.85"/>
                            <line x1="44" y1="168" x2="196" y2="168" stroke="rgba(191,219,254,0.35)"
                                  stroke-width="2" stroke-linecap="round"/>
                            <line x1="60" y1="178" x2="140" y2="178" stroke="rgba(191,219,254,0.2)"
                                  stroke-width="2" stroke-linecap="round"/>
                            </svg>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_header() -> None:
    """Render the premium upload card header above the file uploader."""
    st.markdown(
        """
        <div class="ss-upload-header">
            <div class="ss-upload-icon" aria-hidden="true">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 16V4M12 4L8 8M12 4L16 8" stroke="#2563eb" stroke-width="2"
                          stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M4 14v4a2 2 0 002 2h12a2 2 0 002-2v-4" stroke="#2563eb"
                          stroke-width="2" stroke-linecap="round"/>
                </svg>
            </div>
            <p class="ss-upload-title">Upload your CSV dataset</p>
            <p class="ss-upload-subtitle">Drag and drop a CSV or browse your files.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_homepage_stats() -> None:
    """Render trust statistic cards below the upload area."""
    st.markdown(
        """
        <div class="ss-trust-row">
            <div class="ss-trust-card">
                <div class="ss-trust-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                         stroke-linecap="round" stroke-linejoin="round">
                        <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
                        <path d="m9 12 2 2 4-4"/>
                    </svg>
                </div>
                <div class="ss-trust-value">15+</div>
                <div class="ss-trust-label">Validation Checks</div>
            </div>
            <div class="ss-trust-card">
                <div class="ss-trust-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                         stroke-linecap="round" stroke-linejoin="round">
                        <path d="M4 22h14a2 2 0 0 0 2-2V7l-5-5H6a2 2 0 0 0-2 2v4"/>
                        <path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M2 15h10"/><path d="m9 18 3-3-3-3"/>
                    </svg>
                </div>
                <div class="ss-trust-value">CSV</div>
                <div class="ss-trust-label">Import &amp; Export</div>
            </div>
            <div class="ss-trust-card">
                <div class="ss-trust-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                         stroke-linecap="round" stroke-linejoin="round">
                        <path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>
                    </svg>
                </div>
                <div class="ss-trust-value">&lt;5 sec</div>
                <div class="ss-trust-label">Average Audit Time</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_homepage_workflow() -> None:
    """Render the four-step product workflow below the statistics cards."""
    st.markdown(
        """
        <div class="ss-workflow-section">
            <div class="ss-workflow">
                <div class="ss-workflow-step">
                    <div class="ss-workflow-num">1</div>
                    <div class="ss-workflow-label">Upload CSV</div>
                </div>
                <span class="ss-workflow-connector" aria-hidden="true"></span>
                <div class="ss-workflow-step">
                    <div class="ss-workflow-num">2</div>
                    <div class="ss-workflow-label">Audit Data</div>
                </div>
                <span class="ss-workflow-connector" aria-hidden="true"></span>
                <div class="ss-workflow-step">
                    <div class="ss-workflow-num">3</div>
                    <div class="ss-workflow-label">Review Issues</div>
                </div>
                <span class="ss-workflow-connector" aria-hidden="true"></span>
                <div class="ss-workflow-step">
                    <div class="ss-workflow-num">4</div>
                    <div class="ss-workflow-label">Export Clean Dataset</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_homepage_empty_content() -> None:
    """Render informational sections shown before a CSV is uploaded."""
    st.markdown(
        """
        <div class="ss-empty-section ss-delay-1">
            <p class="ss-empty-heading">What SheetSense Checks</p>
            <p class="ss-empty-subheading">Automated data quality checks run on every upload.</p>
            <div class="ss-check-grid">
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-blue">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                            <path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Duplicate Records</p>
                    <p class="ss-check-card-desc">Find exact duplicate rows.</p>
                </div>
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-amber">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="10"/>
                            <path d="M12 8v4M12 16h.01"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Missing Values</p>
                    <p class="ss-check-card-desc">Detect missing or blank data.</p>
                </div>
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-violet">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7"/>
                            <path d="M18.5 2.5a2.12 2.12 0 013 3L12 15l-4 1 1-4 9.5-9.5z"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Formatting Issues</p>
                    <p class="ss-check-card-desc">Find inconsistent spacing and capitalisation.</p>
                </div>
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-teal">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="11" cy="11" r="8"/>
                            <path d="M21 21l-4.35-4.35"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Similar Records</p>
                    <p class="ss-check-card-desc">Identify potential duplicates using fuzzy matching.</p>
                </div>
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-indigo">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Data Quality Score</p>
                    <p class="ss-check-card-desc">Generate an overall quality score out of 100.</p>
                </div>
                <div class="ss-check-card">
                    <div class="ss-check-card-icon ss-icon-slate">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/>
                            <path d="M7 10l5 5 5-5M12 15V3"/>
                        </svg>
                    </div>
                    <p class="ss-check-card-title">Clean Dataset Export</p>
                    <p class="ss-check-card-desc">Export a cleaned, standardised CSV.</p>
                </div>
            </div>
        </div>

        <div class="ss-empty-section ss-delay-2">
            <p class="ss-empty-heading">Dashboard Preview</p>
            <p class="ss-empty-subheading">A sample of the audit dashboard you will see after upload.</p>
            <div class="ss-demo-card">
                <div class="ss-demo-label">Sample audit snapshot</div>
                <div class="ss-demo-metrics">
                    <div class="ss-demo-metric">
                        <div class="ss-demo-metric-name">Quality Score</div>
                        <div class="ss-demo-metric-value accent">79/100</div>
                    </div>
                    <div class="ss-demo-metric">
                        <div class="ss-demo-metric-name">Duplicate Rows</div>
                        <div class="ss-demo-metric-value">1</div>
                    </div>
                    <div class="ss-demo-metric">
                        <div class="ss-demo-metric-name">Missing Values</div>
                        <div class="ss-demo-metric-value">3</div>
                    </div>
                    <div class="ss-demo-metric">
                        <div class="ss-demo-metric-name">Suggested Fixes</div>
                        <div class="ss-demo-metric-value">7</div>
                    </div>
                </div>
                <div class="ss-demo-bar"><div class="ss-demo-bar-fill"></div></div>
            </div>
        </div>

        <div class="ss-empty-section ss-delay-3">
            <p class="ss-empty-heading">Why Use SheetSense?</p>
            <p class="ss-empty-subheading">Built for operations teams managing business-critical spreadsheets.</p>
            <div class="ss-why-grid">
                <div class="ss-why-card">
                    <p class="ss-why-card-title">Reduce Manual Cleanup</p>
                    <p>Spend less time fixing spreadsheet issues manually.</p>
                </div>
                <div class="ss-why-card">
                    <p class="ss-why-card-title">Improve Reporting Accuracy</p>
                    <p>Ensure reports and dashboards are built on reliable data.</p>
                </div>
                <div class="ss-why-card">
                    <p class="ss-why-card-title">Catch Problems Before Import</p>
                    <p>Identify issues before uploading data into ERP, CRM or inventory systems.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a consistent section heading with optional subtitle."""
    st.markdown(f'<p class="ss-section-title">{title}</p>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="ss-section-sub">{subtitle}</p>', unsafe_allow_html=True)


def render_section_divider() -> None:
    """Render a subtle horizontal divider between major sections."""
    st.markdown('<hr class="ss-divider">', unsafe_allow_html=True)


def render_footer() -> None:
    """Render the page footer at the bottom of the main layout."""
    st.markdown(
        """
        <div class="ss-page-footer">
            <p class="ss-page-footer-title">SheetSense</p>
            <p class="ss-page-footer-tagline">Operational Spreadsheet Quality Auditing</p>
            <p class="ss-page-footer-meta">Python &bull; Streamlit &bull; Pandas &bull; RapidFuzz</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, icon: str, sub: str = "") -> None:
    """Render a single polished metric card."""
    sub_html = f'<div class="ss-metric-sub">{sub}</div>'
    card_html = f"""
        <div class="ss-metric-card">
            <div class="ss-metric-icon">{icon}</div>
            <div class="ss-metric-label">{label}</div>
            <div class="ss-metric-value">{value}</div>
            {sub_html}
        </div>
    """
    st.markdown(
        f'<div class="ss-metric-wrap">{card_html}</div>',
        unsafe_allow_html=True,
    )


def render_dashboard_metrics(
    quality_score: int,
    total_rows: int,
    exact_duplicates: int,
    missing_count: int,
    missing_pct: float,
    potential_duplicates: int,
) -> None:
    """Display the five headline KPI metric cards."""
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card(
            "Data Quality Score",
            f"{quality_score}<span style='font-size:1rem;color:#94a3b8;'>/100</span>",
            "🎯",
            score_label(quality_score),
        )
    with c2:
        render_metric_card("Total Rows", f"{total_rows:,}", "📋", "In dataset")
    with c3:
        render_metric_card(
            "Duplicate Rows",
            str(exact_duplicates),
            "🔁",
            "Exact matches" if exact_duplicates else "None found",
        )
    with c4:
        render_metric_card(
            "Missing Values",
            f"{missing_count:,}",
            "⚠️",
            f"{missing_pct}% of all cells",
        )
    with c5:
        render_metric_card(
            "Potential Duplicates",
            str(potential_duplicates),
            "🔍",
            "Similar records" if potential_duplicates else "None found",
        )


def render_quality_score_breakdown(score_result: QualityScoreResult) -> None:
    """Render a transparent breakdown of how the quality score was calculated."""
    rows_html = ""
    for item in score_result.breakdown:
        rows_html += (
            f'<div class="ss-score-breakdown-row">'
            f'<span class="ss-score-breakdown-label">{item["Category"]}</span>'
            f'<span class="ss-score-breakdown-deduction">{item["Deduction"]}</span>'
            f"</div>"
        )
    if not rows_html:
        rows_html = (
            '<div class="ss-score-breakdown-row">'
            '<span class="ss-score-breakdown-label">No deductions applied</span>'
            '<span class="ss-score-breakdown-deduction">0</span>'
            "</div>"
        )

    st.markdown('<div id="ss-quality-breakdown"></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="ss-card">
            <p class="ss-card-title">📉 Quality Score Breakdown</p>
            {rows_html}
            <div class="ss-score-breakdown-total">
                <span>Final Score</span>
                <span>{score_result.score}/100</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quality_progress_bar(score: int) -> None:
    """Render a colour-coded progress bar for the data quality score."""
    color = score_color(score)
    bg = score_bg(score)
    label = score_label(score)
    st.markdown(
        f"""
        <div class="ss-card" style="background:{bg}; border-color:{color}33;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                <span style="font-size:0.85rem; font-weight:600; color:#334155;">
                    Data Quality Score
                </span>
                <span style="font-size:0.85rem; font-weight:700; color:{color};">
                    {score}/100 · {label}
                </span>
            </div>
            <div style="background:#e2e8f0; border-radius:999px; height:10px; overflow:hidden;">
                <div style="width:{score}%; background:{color}; height:10px;
                            border-radius:999px; transition:width 0.4s ease;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_executive_brief(
    quality_score: int,
    missing_pct: float,
    missing_by_col: pd.Series,
    exact_duplicates: int,
    empty_columns: list[str],
    formatting_issues: dict[str, Any],
    fuzzy_pairs: list[dict[str, Any]],
    validation_issues: list[dict[str, Any]] | None = None,
    suggested_fixes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build structured data for the Executive Summary card."""
    validation_issues = validation_issues or []
    suggested_fixes = suggested_fixes or []
    validation_summary = summarize_validation_issues(validation_issues)
    status = score_label(quality_score)
    status_color = score_color(quality_score)

    critical_count = sum(1 for issue in validation_issues if issue.get("severity") == "critical")
    warning_count = sum(1 for issue in validation_issues if issue.get("severity") == "warning")

    ranked_issues: list[tuple[int, str]] = []

    negative_stock = validation_summary.get("Negative stock value", 0)
    if negative_stock:
        ranked_issues.append((95, f"📉 {negative_stock} negative stock value(s) found"))

    dup_product_rows = [
        issue for issue in validation_issues if issue["Issue Type"] == "Duplicate Product ID"
    ]
    if dup_product_rows:
        unique_dup_ids = len({issue["Current Value"] for issue in dup_product_rows})
        ranked_issues.append((92, f"🔁 {unique_dup_ids} duplicate Product ID(s) detected"))

    dup_sku_rows = [issue for issue in validation_issues if issue["Issue Type"] == "Duplicate SKU"]
    if dup_sku_rows:
        unique_dup_skus = len({issue["Current Value"] for issue in dup_sku_rows})
        ranked_issues.append((91, f"🏷️ {unique_dup_skus} duplicate SKU(s) detected"))

    below_reorder = validation_summary.get("Stock below reorder level", 0)
    if below_reorder:
        ranked_issues.append((88, f"📦 {below_reorder} product(s) are below reorder level"))

    if suggested_fixes:
        ranked_issues.append(
            (86, f"💡 {len(suggested_fixes)} suggested naming or spelling fix(es) found")
        )

    invalid_emails = validation_summary.get("Invalid email format", 0)
    if invalid_emails:
        ranked_issues.append((87, f"✉️ {invalid_emails} invalid email format(s) found"))

    missing_operational = sum(
        1 for issue in validation_issues if issue["Issue Type"].startswith("Missing ")
    )
    if missing_operational:
        ranked_issues.append((85, f"⚠️ {missing_operational} missing operational field(s)"))

    if exact_duplicates:
        ranked_issues.append(
            (83, f"🔁 {exact_duplicates} exact duplicate row(s) — risk of double-counting in reports")
        )
    if fuzzy_pairs:
        ranked_issues.append(
            (65, f"🔍 {len(fuzzy_pairs)} similar record pair(s) flagged for manual review")
        )
    space_total = sum(formatting_issues["leading_trailing_spaces"].values())
    if space_total:
        ranked_issues.append((45, f"✂️ {space_total} cell(s) with leading or trailing whitespace"))
    cap_cols = formatting_issues["mixed_capitalisation"]
    if cap_cols:
        cols = ", ".join(list(cap_cols.keys())[:2])
        ranked_issues.append(
            (40, f"🔤 Mixed capitalisation in {cols} — flagged for review, not auto-changed")
        )

    ranked_issues.sort(key=lambda x: x[0], reverse=True)
    top_issues = [issue for _, issue in ranked_issues[:3]]
    if not top_issues:
        top_issues = ["✅ No significant data quality issues detected"]

    actions: list[str] = []
    if negative_stock:
        actions.append("Correct negative stock values before syncing inventory data.")
    if dup_product_rows or dup_sku_rows or exact_duplicates:
        actions.append("Review duplicate Product IDs and SKUs before updating your ERP or inventory system.")
    if suggested_fixes:
        actions.append(
            "Review suggested spelling and naming fixes in the Suggested Fixes section — they are not applied automatically."
        )
    if below_reorder:
        actions.append("Review products below reorder level and trigger replenishment where needed.")
    if missing_operational:
        actions.append("Fill missing stock, warehouse, and contact fields before importing this data.")
    if fuzzy_pairs:
        actions.append("Review similar records flagged by fuzzy matching — they are not merged automatically.")
    if not actions:
        actions.append("Your data is in good shape — schedule regular audits to maintain quality.")
    if len(actions) < 3:
        actions.append("Use the Data Validation tab to resolve critical issues first.")
    if len(actions) < 3:
        actions.append("Export the clean dataset to apply safe whitespace and email fixes only.")

    total_issues = len(validation_issues) + len(suggested_fixes) + len(fuzzy_pairs)
    if total_issues:
        impact = (
            f"Resolving {total_issues} flagged issue(s) could prevent reporting errors, "
            "inventory miscounts, and fragmented supplier records."
        )
    else:
        impact = "This dataset is ready for operational use with minimal manual cleanup required."

    return {
        "status": status,
        "status_color": status_color,
        "score": quality_score,
        "top_issues": top_issues,
        "actions": actions[:3],
        "critical_count": critical_count,
        "warning_count": warning_count,
        "suggested_fixes_count": len(suggested_fixes),
        "impact_estimate": impact,
    }


def render_executive_summary(brief: dict[str, Any]) -> None:
    """Render the Executive Summary card."""
    issues_html = "".join(
        f'<div class="ss-issue-item">{issue}</div>' for issue in brief["top_issues"]
    )
    actions_html = "".join(
        f'<div class="ss-action-item">→ {action}</div>' for action in brief["actions"]
    )
    st.markdown(
        f"""
        <div class="ss-card">
            <p class="ss-card-title">📋 Executive Summary</p>
            <span class="ss-status-badge"
                  style="background:{brief['status_color']}18; color:{brief['status_color']};
                         border:1px solid {brief['status_color']}44;">
                Overall Status: {brief['status']} ({brief['score']}/100)
            </span>
            <div class="ss-exec-stat-grid">
                <div class="ss-exec-stat">
                    <div class="ss-exec-stat-label">Critical Issues</div>
                    <div class="ss-exec-stat-value">{brief['critical_count']}</div>
                </div>
                <div class="ss-exec-stat">
                    <div class="ss-exec-stat-label">Warning Issues</div>
                    <div class="ss-exec-stat-value">{brief['warning_count']}</div>
                </div>
                <div class="ss-exec-stat">
                    <div class="ss-exec-stat-label">Suggested Fixes</div>
                    <div class="ss-exec-stat-value">{brief['suggested_fixes_count']}</div>
                </div>
            </div>
            <p style="font-size:0.82rem; color:#475569; margin:0 0 1rem; line-height:1.55;">
                <strong>Estimated business impact:</strong> {brief['impact_estimate']}
            </p>
            <p style="font-size:0.8rem; font-weight:700; color:#64748b;
                      text-transform:uppercase; letter-spacing:0.05em; margin:0.75rem 0 0.4rem;">
                Top Issues
            </p>
            {issues_html}
            <p style="font-size:0.8rem; font-weight:700; color:#64748b;
                      text-transform:uppercase; letter-spacing:0.05em; margin:1rem 0 0.4rem;">
                Recommended Next Actions
            </p>
            {actions_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _nav_link_onclick(section_id: str) -> str:
    """Return a safe onclick handler that scrolls to a section anchor."""
    return (
        "event.preventDefault();"
        f"var el=document.getElementById('{section_id}');"
        "if(el){el.style.scrollMarginTop='5.5rem';"
        "el.scrollIntoView({behavior:'smooth',block:'start'});}"
        "if(this.blur){this.blur();}"
        "return false;"
    )


def render_sticky_nav() -> None:
    """Render an accessible sticky section navigation bar."""
    nav_items = [
        ("ss-overview", "Overview"),
        ("ss-audit-report", "Audit Report"),
        ("ss-suggested-fixes", "Suggested Fixes"),
        ("ss-cleaning", "Cleaning"),
        ("ss-export", "Export"),
    ]
    links_html = "".join(
        f'<a href="#{section_id}" class="ss-nav-link" '
        f'onclick="{_nav_link_onclick(section_id)}">{label}</a>'
        for section_id, label in nav_items
    )
    st.markdown(
        f"""
        <div class="ss-sticky-nav-wrap">
            <nav class="ss-sticky-nav" role="navigation" aria-label="Report sections">
                {links_html}
            </nav>
        </div>
        """,
        unsafe_allow_html=True,
    )


def count_formatting_tab_issues(formatting_issues: dict[str, Any]) -> int:
    """Count distinct formatting findings for tab labels."""
    total = len(formatting_issues["leading_trailing_spaces"])
    total += len(formatting_issues["mixed_capitalisation"])
    total += sum(len(notes) for notes in formatting_issues["inconsistent_formatting"].values())
    return total


def count_duplicate_tab_issues(df: pd.DataFrame, exact_duplicates: int) -> int:
    """Count duplicate rows involved in exact duplicate groups."""
    if not exact_duplicates:
        return 0
    return int(df.duplicated(keep=False).sum())


def build_business_impact_kpis(
    df: pd.DataFrame,
    exact_duplicates: int,
    missing_pct: float,
    fuzzy_pairs: list[dict[str, Any]],
    total_cell_changes: int,
    suggested_fixes: list[dict[str, Any]],
    validation_issues: list[dict[str, Any]],
) -> dict[str, str]:
    """Build concise KPI summaries for the Business Impact cards."""
    rows = max(len(df), 1)
    critical_count = sum(1 for issue in validation_issues if issue.get("severity") == "critical")
    warning_count = sum(1 for issue in validation_issues if issue.get("severity") == "warning")
    review_items = len(suggested_fixes) + len(fuzzy_pairs) + exact_duplicates

    manual_minutes = max(
        5,
        int(total_cell_changes * 0.8 + len(suggested_fixes) * 1.5 + len(validation_issues) * 1.2),
    )
    if manual_minutes >= 60:
        time_saved = f"~{manual_minutes // 60}h {manual_minutes % 60}m"
    else:
        time_saved = f"~{manual_minutes} min"

    accuracy_gain = min(45, max(8, int((total_cell_changes + len(suggested_fixes)) / rows * 12 + 8)))
    risk_reduction = min(65, max(12, critical_count * 10 + warning_count * 4 + int(missing_pct * 0.6)))

    return {
        "time_saved": time_saved,
        "time_sub": f"{total_cell_changes:,} safe fixes + {review_items} review items flagged",
        "accuracy_gain": f"+{accuracy_gain}%",
        "accuracy_sub": "Estimated reporting consistency improvement",
        "risk_reduction": f"-{risk_reduction}%",
        "risk_sub": f"{critical_count} critical and {warning_count} warning issue(s) identified",
    }


def render_business_impact(
    df: pd.DataFrame,
    exact_duplicates: int,
    missing_pct: float,
    fuzzy_pairs: list[dict[str, Any]],
    total_cell_changes: int,
    suggested_fixes: list[dict[str, Any]] | None = None,
    validation_issues: list[dict[str, Any]] | None = None,
) -> None:
    """Render KPI-style Business Impact cards."""
    suggested_fixes = suggested_fixes or []
    validation_issues = validation_issues or []
    kpis = build_business_impact_kpis(
        df,
        exact_duplicates,
        missing_pct,
        fuzzy_pairs,
        total_cell_changes,
        suggested_fixes,
        validation_issues,
    )

    st.markdown(
        f"""
        <div class="ss-card">
            <p class="ss-card-title">💼 Business Impact</p>
            <div class="ss-impact-kpi-grid">
                <div class="ss-impact-kpi">
                    <div class="ss-impact-kpi-value">{kpis['time_saved']}</div>
                    <div class="ss-impact-kpi-label">Est. manual cleanup time saved</div>
                    <div class="ss-impact-kpi-sub">{kpis['time_sub']}</div>
                </div>
                <div class="ss-impact-kpi">
                    <div class="ss-impact-kpi-value">{kpis['accuracy_gain']}</div>
                    <div class="ss-impact-kpi-label">Reporting accuracy improvement</div>
                    <div class="ss-impact-kpi-sub">{kpis['accuracy_sub']}</div>
                </div>
                <div class="ss-impact-kpi">
                    <div class="ss-impact-kpi-value">{kpis['risk_reduction']}</div>
                    <div class="ss-impact-kpi-label">Operational risk reduction</div>
                    <div class="ss-impact-kpi-sub">{kpis['risk_sub']}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    render_hero()

    with st.container(border=True):
        render_upload_header()
        uploaded = st.file_uploader(
            "Browse files",
            type=["csv"],
            label_visibility="collapsed",
            help="Supported format: comma-separated values (.csv)",
        )

    if uploaded is None:
        render_homepage_stats()
        render_homepage_workflow()
        render_homepage_empty_content()
    else:
        try:
            df = load_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")
        else:
            if df.empty:
                st.warning("The uploaded file contains no data rows.")
            else:
                _render_dashboard(uploaded, df)

    render_footer()


def _render_dashboard(uploaded, df: pd.DataFrame) -> None:
    missing_by_col = count_missing_by_column(df)
    empty_columns = count_empty_columns(df)
    exact_duplicates = count_exact_duplicates(df)
    missing_pct = overall_missing_percentage(df)
    missing_count = int(missing_by_col.sum())
    formatting_issues = collect_formatting_issues(df)
    fuzzy_pairs = find_fuzzy_duplicates(df, threshold=FUZZY_MATCH_THRESHOLD)
    validation_issues = detect_validation_issues(df)
    suggested_fixes = detect_suggested_fixes(df)
    score_result = build_quality_score_breakdown(
        df,
        missing_pct,
        exact_duplicates,
        empty_columns,
        formatting_issues,
        fuzzy_pairs,
        validation_issues,
    )
    quality_score = score_result.score
    cleaned_result = clean_dataframe_with_report(df, formatting_issues)
    cleaned_df = cleaned_result.cleaned_df
    executive_brief = build_executive_brief(
        quality_score,
        missing_pct,
        missing_by_col,
        exact_duplicates,
        empty_columns,
        formatting_issues,
        fuzzy_pairs,
        validation_issues,
        suggested_fixes,
    )

    # --- Dashboard KPIs ---
    st.markdown('<div id="ss-overview" class="ss-section-anchor"></div>', unsafe_allow_html=True)
    render_section_header("Overview", f"Overview of analysis for {uploaded.name}")
    render_dashboard_metrics(
        quality_score,
        len(df),
        exact_duplicates,
        missing_count,
        missing_pct,
        len(fuzzy_pairs),
    )
    st.markdown("")
    render_quality_progress_bar(quality_score)
    render_quality_score_breakdown(score_result)
    render_sticky_nav()
    inject_navigation_script()

    render_section_divider()

    # --- Executive Summary ---
    st.markdown('<div id="ss-executive-summary"></div>', unsafe_allow_html=True)
    render_executive_summary(executive_brief)
    render_business_impact(
        df,
        exact_duplicates,
        missing_pct,
        fuzzy_pairs,
        cleaned_result.total_cell_changes,
        suggested_fixes,
        validation_issues,
    )

    render_section_divider()

    # --- Data Audit Report ---
    st.markdown('<div id="ss-audit-report" class="ss-section-anchor"></div>', unsafe_allow_html=True)
    render_section_header(
        "🔎 Data Audit Report",
        "Detailed breakdown of every issue detected in your dataset.",
    )

    missing_tab_count = int((missing_by_col > 0).sum()) + len(empty_columns)
    duplicates_tab_count = count_duplicate_tab_issues(df, exact_duplicates)
    formatting_tab_count = count_formatting_tab_issues(formatting_issues)
    similar_tab_count = len(fuzzy_pairs)
    validation_tab_count = len(validation_issues)

    tab_missing, tab_duplicates, tab_formatting, tab_fuzzy, tab_validation = st.tabs(
        [
            f"⚠️ Missing Values ({missing_tab_count})",
            f"🔁 Duplicates ({duplicates_tab_count})",
            f"✂️ Formatting ({formatting_tab_count})",
            f"🔍 Similar Records ({similar_tab_count})",
            f"✅ Data Validation ({validation_tab_count})",
        ]
    )

    with tab_missing:
        st.markdown('<div id="ss-missing-values"></div>', unsafe_allow_html=True)
        missing_df = pd.DataFrame(
            {
                "Column": missing_by_col.index,
                "Missing Count": missing_by_col.values,
                "Missing %": (
                    (missing_by_col.values / len(df) * 100).round(1)
                    if len(df) else 0
                ),
            }
        )
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

        if empty_columns:
            st.markdown("**Empty columns (no usable data):**")
            st.write(", ".join(empty_columns))
        else:
            st.success("No completely empty columns found.")

    with tab_duplicates:
        st.markdown('<div id="ss-duplicates"></div>', unsafe_allow_html=True)
        if exact_duplicates:
            st.warning(f"Found **{exact_duplicates}** exact duplicate row(s).")
            dup_mask = df.duplicated(keep=False)
            st.dataframe(
                df[dup_mask].head(50),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No exact duplicate rows found.")

    with tab_formatting:
        st.markdown(
            '<span style="display:inline-block;background:#eff6ff;color:#2563eb;'
            'font-weight:700;padding:0.2rem 0.55rem;border-radius:999px;font-size:0.75rem;">'
            "Information</span> "
            "Formatting inconsistencies are flagged for review and are **not** automatically changed.",
            unsafe_allow_html=True,
        )
        space_issues = formatting_issues["leading_trailing_spaces"]
        if space_issues:
            st.markdown("**Leading / trailing spaces**")
            st.table(
                pd.DataFrame(
                    {"Column": list(space_issues.keys()), "Affected Cells": list(space_issues.values())}
                )
            )
        else:
            st.success("No leading or trailing space issues found.")

        cap_issues = formatting_issues["mixed_capitalisation"]
        if cap_issues:
            st.markdown("**Mixed capitalisation**")
            cap_rows = []
            for col, styles in cap_issues.items():
                cap_rows.append({"Column": col, "Style Breakdown": str(styles)})
            st.table(pd.DataFrame(cap_rows))
        else:
            st.success("No mixed capitalisation issues found.")

        inconsistent = formatting_issues["inconsistent_formatting"]
        if inconsistent:
            st.markdown("**Inconsistent text formatting**")
            for col, notes in inconsistent.items():
                st.markdown(f"- **{col}**: {'; '.join(notes)}")
        else:
            st.success("No inconsistent formatting patterns detected.")

    with tab_fuzzy:
        st.markdown('<div id="ss-similar-records"></div>', unsafe_allow_html=True)
        st.markdown(
            '<span style="display:inline-block;background:#eff6ff;color:#2563eb;'
            'font-weight:700;padding:0.2rem 0.55rem;border-radius:999px;font-size:0.75rem;">'
            "Information</span> "
            "Potential duplicates are recommendations for manual review only.",
            unsafe_allow_html=True,
        )
        if fuzzy_pairs:
            st.info(
                f"Found **{len(fuzzy_pairs)}** similar record pair(s). "
                "These rows are flagged for manual review — they are not merged or renamed automatically."
            )
            st.dataframe(
                pd.DataFrame(fuzzy_pairs),
                use_container_width=True,
                hide_index=True,
            )
            if len(df) > 500:
                st.caption(
                    "Fuzzy matching was run on the first 500 rows for performance. "
                    "Split very large files before upload for full coverage."
                )
        else:
            st.success("No similar (fuzzy) duplicate records found.")

    with tab_validation:
        validation_df = validation_issues_to_dataframe(validation_issues)
        if validation_issues:
            st.warning(f"Found **{len(validation_issues)}** validation issue(s) requiring review.")
            st.dataframe(
                style_validation_dataframe(validation_df),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("No data validation issues found.")

    render_section_divider()

    # --- Suggested Fixes ---
    st.markdown('<div id="ss-suggested-fixes" class="ss-section-anchor"></div>', unsafe_allow_html=True)
    render_section_header(
        f"💡 Suggested Fixes ({len(suggested_fixes)})",
        "Review-only recommendations — these are never applied automatically.",
    )
    st.markdown(
        '<span style="display:inline-block;background:#eff6ff;color:#2563eb;'
        'font-weight:700;padding:0.2rem 0.55rem;border-radius:999px;font-size:0.75rem;">'
        "Information</span> "
        "Suggested spelling corrections are recommendations only.",
        unsafe_allow_html=True,
    )
    if suggested_fixes:
        st.info(
            "Suggested fixes are recommendations only and are **NOT** automatically applied."
        )
        st.dataframe(
            pd.DataFrame(suggested_fixes),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No suggested naming or spelling fixes found.")

    render_section_divider()

    # --- Cleaning Summary ---
    st.markdown('<div id="ss-cleaning" class="ss-section-anchor"></div>', unsafe_allow_html=True)
    render_section_header(
        "🧹 Cleaning Summary",
        "Safe automatic fixes applied to your dataset.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Automatic Fixes Applied", f"{cleaned_result.total_cell_changes:,}")
    c2.metric("Duplicate Rows Removed", cleaned_result.duplicate_rows_removed)
    c3.metric("Columns Affected", len(cleaned_result.changes_by_column))
    c4.metric("Output Rows", f"{len(cleaned_df):,}")

    summary_df = build_cleaning_summary_df(cleaned_result)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if cleaned_result.removed_duplicate_rows:
        row_list = ", ".join(str(n) for n in cleaned_result.removed_duplicate_rows[:10])
        suffix = (
            f" (and {len(cleaned_result.removed_duplicate_rows) - 10} more)"
            if len(cleaned_result.removed_duplicate_rows) > 10
            else ""
        )
        st.caption(f"Removed duplicate rows (original row numbers): {row_list}{suffix}")

    st.markdown(
        "**Safe automatic fixes applied:** whitespace trimmed, repeated spaces removed, "
        "emails lowercased, exact duplicate rows removed."
    )
    st.markdown(
        "_Potential duplicate records and brand name standardisation are flagged for review, "
        "not automatically changed._"
    )

    if cleaned_result.change_log:
        st.markdown(
            '<p class="ss-subsection-title">Before → After Changes</p>',
            unsafe_allow_html=True,
        )
        st.caption("Only values that were safely changed automatically are shown below.")
        change_log_df = format_change_log_for_display(cleaned_result.change_log)
        st.dataframe(
            style_change_log_dataframe(change_log_df),
            use_container_width=True,
            hide_index=True,
        )

    render_section_divider()

    # --- Cleaned Dataset Preview ---
    render_section_header(
        "📊 Cleaned Dataset Preview",
        "Preview of the cleaned data as it will appear in the exported CSV.",
    )

    if cleaned_result.total_cell_changes or cleaned_result.duplicate_rows_removed:
        preview_rows = min(len(cleaned_df), 100)
        preview_mask = cleaned_result.change_mask.head(preview_rows)
        preview_df = cleaned_df.head(preview_rows)
        preview_row_nums = cleaned_result.original_row_numbers[:preview_rows]

        tab_highlight, tab_changes, tab_clean = st.tabs(
            ["Highlighted Preview", "All Changes", "Cleaned Values"]
        )

        with tab_highlight:
            st.markdown(
                "Only genuinely changed cells are highlighted. Whitespace-only edits show quoted values."
            )
            highlight_display = build_highlight_display_df(
                preview_df,
                preview_mask,
                cleaned_result.change_log,
                preview_row_nums,
            )
            styled_preview = style_changed_cells(highlight_display, preview_mask)
            st.dataframe(styled_preview, use_container_width=True, hide_index=True)

        with tab_changes:
            st.markdown("Each changed value with quoted before and after values:")
            highlight_preview = build_highlight_preview(
                preview_df,
                preview_mask,
                cleaned_result.change_log,
                preview_row_nums,
            )
            styled_changes = style_changed_cells(highlight_preview, preview_mask)
            st.dataframe(styled_changes, use_container_width=True, hide_index=True)

        with tab_clean:
            st.markdown("Final cleaned values as they will appear in the exported CSV:")
            st.dataframe(preview_df, use_container_width=True, hide_index=True)

        if len(cleaned_df) > preview_rows:
            st.caption(f"Showing first {preview_rows} of {len(cleaned_df):,} cleaned rows.")

        with st.expander(f"Full change log ({len(cleaned_result.change_log)} safe automatic changes)"):
            full_change_log_df = format_change_log_for_display(cleaned_result.change_log)
            st.dataframe(
                style_change_log_dataframe(full_change_log_df),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.success("No changes were needed — your data is already clean.")
        st.dataframe(cleaned_df.head(100), use_container_width=True, hide_index=True)

    render_section_divider()

    # --- Export ---
    st.markdown('<div id="ss-export" class="ss-section-anchor"></div>', unsafe_allow_html=True)
    render_section_header(
        "📥 Export",
        "Download your cleaned dataset and full audit report.",
    )

    audit_report_df = build_audit_report_dataframe(
        quality_score,
        score_result.breakdown,
        validation_issues,
        suggested_fixes,
        fuzzy_pairs,
        cleaned_result.change_log,
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Clean CSV",
            data=dataframe_to_csv(cleaned_df),
            file_name=f"cleaned_{uploaded.name}",
            mime="text/csv",
            type="primary",
        )
    with dl_col2:
        st.download_button(
            label="Download Audit Report",
            data=dataframe_to_csv(audit_report_df),
            file_name=f"audit_report_{uploaded.name}",
            mime="text/csv",
        )

    with st.expander("Original Dataset Preview"):
        st.caption(f"Uploaded file: {uploaded.name} · {len(df):,} rows · {len(df.columns)} columns")
        st.dataframe(df.head(100), use_container_width=True, hide_index=True)
        if len(df) > 100:
            st.caption(f"Showing first 100 of {len(df):,} rows.")

    inject_navigation_script()


if __name__ == "__main__":
    main()

