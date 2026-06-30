name: code-review
description: Review code for correctness, security, performance, and readability — returns structured findings with severity levels.

---

# Code Review Skill

## What this skill does
Given a code snippet or file path, this skill guides you through a structured
code review. It checks for common security vulnerabilities, performance issues,
readability problems, and correctness bugs. Returns findings as a structured list.

## Review checklist

### Security (critical)
- SQL injection: unsanitised user input in SQL strings
- XSS: unescaped user input in HTML/templates
- Hardcoded secrets: API keys, passwords, tokens in source code
- Path traversal: user-controlled file paths without sanitisation
- Command injection: user input in shell commands or os.system()
- Insecure deserialisation: pickle.loads() on untrusted data

### Correctness (high)
- Off-by-one errors in loops and indexing
- Missing error handling (bare except, no try/catch on I/O)
- Race conditions in concurrent code
- Null/None dereference without guards
- Logic errors in conditionals

### Performance (medium)
- N+1 queries (database calls inside loops)
- Unbounded loops or recursion without depth limits
- Missing pagination on large result sets
- Inefficient data structures (list lookup vs set)
- Repeated computation that could be cached

### Readability (low)
- Functions longer than 50 lines
- Magic numbers without named constants
- Missing docstrings on public functions
- Inconsistent naming conventions
- Dead code (unreachable branches, unused imports)

## Output format

Return findings as a list, ordered by severity:

```
SEVERITY | FILE:LINE | ISSUE | SUGGESTION
---------|-----------|-------|------------
CRITICAL | main.py:42 | SQL injection via f-string | Use parameterised queries
HIGH     | auth.py:15 | Missing error handling on token refresh | Add try/except with retry
MEDIUM   | api.py:88  | N+1 query in user loop | Batch-load with IN clause
LOW      | utils.py:3 | Magic number 86400 | Define SECONDS_PER_DAY = 86400
```

If no issues found, say "No issues found" — do NOT invent problems.

## Guard-rails
- Never suggest "fixes" that change the business logic — only structural improvements.
- If the code is too short to review (< 5 lines), say so and skip.
- Flag but do not auto-fix: security issues require human judgment.
