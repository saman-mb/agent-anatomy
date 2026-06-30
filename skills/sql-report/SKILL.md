name: sql-report
description: Translate a plain-English data question into a safe SELECT query, run it, and render a clean tabular report with a one-line insight.

---

# SQL Report Skill

## What this skill does
The user gives you a question in plain English (e.g. "how many orders per region
last month?"). This skill walks you through (1) mapping the question to the right
tables, (2) writing a read-only SELECT query, (3) running it safely, and
(4) formatting the result as a tidy table plus a one-line insight sentence.

## Step-by-step instructions

1. **Understand the question**: Identify the core measure (count, sum, average,
   top-N) and the dimension/filter (time range, category, geography).

2. **Discover available tables**: Use `run_code` to list tables:
   ```python
   import sqlite3
   con = sqlite3.connect("agent.db")
   tables = con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
   print(tables)
   ```

3. **Inspect relevant schemas**: For each table that sounds relevant, run:
   ```python
   cols = con.execute("PRAGMA table_info(<table_name>)").fetchall()
   print(cols)
   ```

4. **Write a safe SELECT query**: Strict rules —
   - SELECT only; never INSERT, UPDATE, DELETE, DROP, or PRAGMA write ops.
   - Use a LIMIT (default 1000 rows) unless the user explicitly asks for all rows.
   - Use explicit column names, not `SELECT *`.
   - Parameterise any user-supplied filter values to prevent injection.

5. **Run the query** via `run_code` and capture the results into a list of dicts.

6. **Format the report**:
   - Render as a text table with column headers aligned.
   - Add a one-line insight at the top: "Insight: <observation>."
   - If zero rows returned, say so clearly — do NOT fabricate rows.

7. **Return** the formatted report as a plain string.

## Guard-rails
- Refuse any question that would require a write operation — offer a read-only
  equivalent if one exists.
- If the query takes more than 5 seconds, cancel it and report the timeout.
- Mask any column whose name contains "password", "secret", "token", or "key".
