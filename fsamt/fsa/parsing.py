"""Parsing of statements disclosed through the KSE Disclosure Center.

Amounts are typed by issuers in free form, e.g. "1 524 606 444,58",
"16517121,44", "-25 556 148,00" or "1524606.58". The parser turns them
into floats in som; empty or textual cells become None.
"""
import re

# Line items of the KSE form (annex 2-1) used by the system.
# key: (statement block, line code)
ITEMS = {
    "CA":   ("financial_statements", "010"),    # current assets
    "NCA":  ("financial_statements", "020"),    # non-current assets
    "LTR":  ("financial_statements", "030"),    # long-term receivables
    "STR":  ("financial_statements", "040"),    # short-term receivables
    "TA":   ("financial_statements", "050"),    # total assets
    "CL":   ("financial_statements", "060"),    # current liabilities
    "LTL":  ("financial_statements", "070"),    # long-term liabilities
    "TL":   ("financial_statements", "080"),    # total liabilities
    "EQ":   ("financial_statements", "090"),    # equity
    "GP":   ("financial_statements_2", "010"),  # gross profit
    "OP":   ("financial_statements_2", "040"),  # operating profit (EBIT proxy)
    "EBT":  ("financial_statements_2", "060"),  # profit before tax
    "NI":   ("financial_statements_2", "100"),  # net profit
}

_SPACES = re.compile(r"[\s\u00a0\u202f']")


def parse_amount(text):
    """Return the amount as float, or None if the cell holds no number."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = _SPACES.sub("", str(text))
    if s in ("", "-", "—", "–"):
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]
    if s.startswith("-"):
        negative = not negative
        s = s[1:]
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return None
    value = float(s)
    return -value if negative else value


def extract_items(content, fieldmap):
    """Map a report's content to the line items in ITEMS (end of period)."""
    out = {}
    for name, (block, code) in ITEMS.items():
        label, start_field, end_field = fieldmap[f"{block}:{code}"]
        out[name] = parse_amount(content.get(end_field))
    return out
