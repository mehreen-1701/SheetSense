# SheetSense

🌐 **Live Demo:** https://sheetsense-5bwfxladfmtqy59mqfss7u.streamlit.app

SheetSense is a lightweight internal operations tool for small and medium-sized businesses. Upload a CSV spreadsheet and instantly analyze data quality issues in inventory, supplier, customer, employee, or other business records.

## Screenshots

### Homepage
Upload a CSV dataset and preview the file before analysis.
<img width="1654" height="790" alt="image" src="https://github.com/user-attachments/assets/6a0ccffc-4bd2-4d6e-b05c-e4f615bb29a5" />

### Overview
Displays the overall data quality score, key metrics, and quality breakdown.
<img width="1712" height="826" alt="image" src="https://github.com/user-attachments/assets/69257404-5eba-4233-b1de-6b2775238f87" />

### Audit Report
Shows missing values, duplicates, formatting issues, validation results, and similar records.
<img width="1553" height="722" alt="image" src="https://github.com/user-attachments/assets/030156e2-ec0f-42fa-9ac9-23e7c9c32989" />

### Cleaning
Summarises the automatic cleaning process and previews the cleaned dataset before export.
<img width="1464" height="907" alt="image" src="https://github.com/user-attachments/assets/b6d0aa9c-c667-498e-bfbd-2d9ba894d9a9" />

### Export
Download the cleaned dataset and detailed change report.
<img width="1479" height="344" alt="image" src="https://github.com/user-attachments/assets/fa386d71-7b0b-4861-beef-6bc95b2cc199" />


## Features

- **CSV upload and preview** — Inspect your data before taking action.
- **Quality metrics** — Row/column counts, missing values, duplicates, empty columns, and an overall score out of 100.
- **Formatting checks** — Detects leading/trailing spaces, mixed capitalization, and inconsistent text formatting.
- **Fuzzy duplicate detection** — Uses RapidFuzz to find records that are similar but not identical.
- **Plain-English summary** — Highlights the biggest issues in your spreadsheet.
- **Cleaned export** — Download a CSV with duplicates removed and text standardized.

## Requirements

- Python 3.9+

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Open the URL shown in your terminal (typically `http://localhost:8501`).

## Try it with sample data

A demo CSV is included at `sample_data/suppliers.csv`. Upload it in the app to see every feature in action:

| Issue type | Example in sample file |
|---|---|
| Missing values | Blank emails and phone numbers |
| Exact duplicates | Rows SUP001 and SUP006 |
| Leading/trailing spaces | `"  Acme Corporation  "` |
| Mixed capitalisation | `Office Supplies` vs `office supplies` |
| Inconsistent formatting | Mixed delimiters and extra spaces in `notes` |
| Similar records | `GLOBAL SUPPLIES LTD` vs `global supplies limited` |
| Empty column | `legacy_code` (no data) |

## How the quality score works

SheetSense starts at 100 and deducts points for:

- Missing data (up to 30 points)
- Exact duplicate rows (up to 20 points)
- Empty columns (up to 10 points)
- Formatting issues (up to 20 points)
- Similar (fuzzy) duplicate records (up to 20 points)

## Cleaned export

The downloaded CSV:

- Removes exact duplicate rows
- Strips leading and trailing whitespace on all text columns
- Collapses multiple spaces into one
- Applies title case to company names, categories, notes, and similar fields
- Keeps email addresses in lowercase
- Preserves IDs, codes, and phone numbers (whitespace normalisation only)

The app also shows a **Cleaning Summary** with values modified per column (broken down by whitespace, spacing, case, and email changes), highlights every changed cell in the preview, and provides a downloadable before/after change report.

## Project structure

```
SheetSense/
├── app.py                  # Streamlit application
├── requirements.txt        # Python dependencies
├── sample_data/
│   └── suppliers.csv       # Demo file with intentional data issues
└── README.md               # This file
```
