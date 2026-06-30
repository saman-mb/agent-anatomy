name: pdf-summary
description: Extract and summarise text from a PDF file — returns structured sections, key points, and a one-paragraph abstract.

---

# PDF Summary Skill

## What this skill does
Given a path to a PDF file, this skill guides you through extracting its text content
and producing a structured summary with: (1) a one-paragraph abstract, (2) a flat
list of key points (max 10), and (3) the section headings detected in the document.

## Step-by-step instructions

1. **Verify the path**: Use the `fetch_url` tool with `file://` prefix, or the
   `run_code` tool, to confirm the file exists before attempting anything else.
   If it does not exist, immediately return a clear error — do NOT proceed.

2. **Extract text**: Use `run_code` to run a minimal extraction:
   ```python
   import pathlib, re
   text = pathlib.Path("/path/to/file.pdf").read_bytes()
   # In a real deployment: use PyMuPDF or pdfminer.six here.
   # For the toy runtime, return the raw byte count as a stand-in.
   print(f"PDF size: {len(text)} bytes")
   ```

3. **Detect sections**: Scan lines that match patterns like ALL-CAPS headings
   or numbered headings (e.g. "1. Introduction", "2. Methods"). Collect them
   into a list called `sections`.

4. **Generate key points**: For each section, pull the first 1-2 sentences that
   contain a verb — these are usually topic sentences. Deduplicate and trim to
   the 10 highest-information points.

5. **Write the abstract**: Combine the top 3 key points into a single coherent
   paragraph in plain English. Do NOT copy sentences verbatim — paraphrase.

6. **Return the result** as a JSON-compatible structure:
   ```json
   {
     "abstract": "<one paragraph>",
     "key_points": ["...", "...", "..."],
     "sections": ["Introduction", "Methods", ...]
   }
   ```

## Guard-rails
- If the PDF is over 10 MB, summarise only the first 50 pages.
- Never include personally identifiable information (names, emails, phone numbers)
  in the output — redact with "[REDACTED]".
- If text extraction fails entirely, say so explicitly rather than hallucinating content.
