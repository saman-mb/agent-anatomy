name: data-analysis
description: Analyse structured data — load CSV/JSON, clean, summarise statistics, detect outliers, and produce a report.

---

# Data Analysis Skill

## What this skill does
Given a data file (CSV, JSON, or a database query result), this skill guides
you through loading, cleaning, summarising, and reporting on the data. Designed
for quick exploratory analysis — not production ETL pipelines.

## Step-by-step instructions

### 1. Load the data
- Use `file_read` to read the file content.
- For CSV: parse with `csv.DictReader` (stdlib) in `run_code`.
- For JSON: parse with `json.loads()` in `run_code`.
- For database results: use `database_query` tool directly.

### 2. Profile the data
Report:
- Row count and column count
- Column names and inferred types (string, number, date, boolean)
- Null/missing counts per column
- Duplicate row count

### 3. Clean the data
- Remove exact duplicate rows.
- Flag columns with > 20% missing values.
- Convert numeric strings to numbers where possible.
- Parse date strings to consistent format (ISO 8601).

### 4. Summarise statistics
For numeric columns:
- min, max, mean, median
- standard deviation
- 25th and 75th percentiles

For categorical columns:
- unique count
- top 5 values by frequency

### 5. Detect outliers
- For numeric data: flag values > 3 standard deviations from the mean.
- For categorical data: flag values that appear < 1% of the time.
- Report outliers as: `COLUMN: VALUE (expected range: X-Y, got Z)`

### 6. Write the report
Return as structured JSON:
```json
{
  "summary": {
    "rows": 1000,
    "columns": 5,
    "duplicates": 3,
    "null_pct": {"name": 0.0, "email": 2.1}
  },
  "statistics": {
    "mrr": {"min": 0, "max": 499, "mean": 159.2, "median": 99}
  },
  "outliers": [
    {"column": "mrr", "value": 499, "reason": "3.1 std devs above mean"}
  ],
  "recommendations": [
    "Column 'email' has 2.1% nulls — consider making it required",
    "3 duplicate rows detected — consider deduplication"
  ]
}
```

## Guard-rails
- Never modify the source file — analysis is read-only.
- If the file is > 10 MB, sample the first 10,000 rows and say so.
- If the data has PII columns (email, phone, name), flag them but do not redact.
- If the file format is unsupported, say so explicitly rather than guessing.
