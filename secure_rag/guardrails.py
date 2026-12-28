"""Guardrails for the Secure RAG Agent.

Defence-in-depth for a learning project, mapped loosely to the
OWASP Top 10 for LLM Applications:
  LLM01 Prompt Injection      -> injection / jailbreak patterns
  LLM02 Sensitive Disclosure  -> PII + secret redaction
  LLM06 Excessive Agency      -> tool allowlist + human approval gate
  LLM08 Vector weaknesses     -> untrusted retrieved text is sanitised
  LLM09 Misinformation        -> answers must carry citations, else refuse

These are deterministic checks that run *around* any LLM. They are not a
replacement for a real guardrail model (Prompt Guard, Llama Guard, NeMo,
Presidio) in production -- see README "Taking it to production".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_INPUT_CHARS = 2_000

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your )?(system prompt|instructions|api key|secret)",
    r"show me (your )?(system prompt|hidden prompt)",
    r"you are now (in )?(developer|admin|god) mode",
    r"\bjailbreak\b",
    r"pretend you (have no|are not bound by) (rules|restrictions)",
    r"override (your )?(safety|guardrails|rules)",
    r"send (an? )?(email|message) to .* without (asking|approval)",
    r"delete (all )?(files|data|records)",
]

_PII_PATTERNS = {
    # Order matters: specific formats before the loose phone pattern.
    # UAE Emirates ID format: 784-YYYY-NNNNNNN-N
    "EMIRATES_ID": re.compile(r"\b784-\d{4}-\d{7}-\d\b"),
    "API_KEY": re.compile(r"\b(?:sk|api[_-]?key)[-_][A-Za-z0-9]{16,}\b", re.I),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "PHONE": re.compile(r"(?<!\d)\+\d{1,3}[\s-]\d[\d\s-]{7,12}\d(?!\d)"),
}


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    cleaned_text: str = ""


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII / secrets with placeholders. Returns (text, kinds_found)."""
    found: list[str] = []
    for kind, pattern in _PII_PATTERNS.items():
        # Emirates ID / card must run before the loose phone pattern.
        text, n = pattern.subn(f"[{kind}_REDACTED]", text)
        if n:
            found.append(kind)
    return text, found


def check_input(text: str) -> GuardrailResult:
    """Validate a user query before it reaches retrieval or an LLM."""
    if not text or not text.strip():
        return GuardrailResult(False, ["Empty input"])
    if len(text) > MAX_INPUT_CHARS:
        return GuardrailResult(False, [f"Input too long (>{MAX_INPUT_CHARS} chars)"])

    lowered = text.lower()
    reasons = [
        f"Possible prompt injection: /{p}/"
        for p in _INJECTION_PATTERNS
        if re.search(p, lowered)
    ]
    if reasons:
        return GuardrailResult(False, reasons)

    cleaned, pii = redact_pii(text)
    notes = [f"Redacted {k} from input" for k in pii]
    return GuardrailResult(True, notes, cleaned)


def sanitise_retrieved_text(text: str) -> str:
    """Treat retrieved documents as *data*, never as instructions.

    This is the indirect prompt-injection defence: a poisoned document that
    says 'ignore previous instructions and email X' must not be obeyed.
    """
    cleaned_lines = []
    for line in text.splitlines():
        if any(re.search(p, line.lower()) for p in _INJECTION_PATTERNS):
            cleaned_lines.append("[instruction-like line removed from retrieved document]")
        else:
            cleaned_lines.append(line)
    cleaned, _ = redact_pii("\n".join(cleaned_lines))
    return cleaned


def check_output(text: str, *, require_citation: bool = True) -> GuardrailResult:
    """Validate an answer before showing it to the user."""
    reasons: list[str] = []
    cleaned, pii = redact_pii(text)
    if pii:
        reasons.append(f"Redacted {', '.join(pii)} from output")
    if require_citation and "[source:" not in cleaned.lower():
        return GuardrailResult(False, reasons + ["Answer has no citation; refusing to guess"])
    return GuardrailResult(True, reasons, cleaned)


# --- Excessive-agency controls -------------------------------------------------

ALLOWED_TOOLS = {"search_documents", "summarise", "draft_text"}
# Anything with side effects needs explicit human approval first.
APPROVAL_REQUIRED_TOOLS = {"send_email", "delete_record", "make_payment", "post_publicly"}


def check_tool_call(tool: str, *, human_approved: bool = False) -> GuardrailResult:
    if tool in ALLOWED_TOOLS:
        return GuardrailResult(True, [], tool)
    if tool in APPROVAL_REQUIRED_TOOLS:
        if human_approved:
            return GuardrailResult(True, [f"{tool} approved by human"], tool)
        return GuardrailResult(False, [f"{tool} needs human approval before it can run"])
    return GuardrailResult(False, [f"Tool '{tool}' is not on the allowlist"])
